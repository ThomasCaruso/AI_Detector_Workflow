"""GPU-side runner: preflight, checkpointed generation, judge validation, selection judging.

Run on the GPU host, after authorization, from a committed clean checkout::

    python -m authorship_shift.guarded.runner preflight SPEC.json
    python -m authorship_shift.guarded.runner estimate  SPEC.json
    python -m authorship_shift.guarded.runner run       SPEC.json

The runner writes REPLAY files. Selection, aggregation and comparison happen afterwards on any
machine with ``authorship_shift.guarded.harness`` reading those files, so the expensive GPU
session does only what needs a GPU and can be stopped and resumed at any point.

Guarantees
----------
* **Pinned identity.** Every generator is a ``BackendIdentity`` (model revision, serializer,
  decoding, load, adapter weights + config digests, adapter scale). Every output row carries
  that identity's digest, the prompt digest, the input-token digest and its seed. Seeds use the
  harness's own rule (common random numbers), so the harness can verify every row.
* **Restartable.** Each output is appended and fsynced as one JSON line. On restart, complete
  rows are verified and skipped; one torn final line (power loss mid-write) is cut off and
  reported; a damaged line anywhere else stops the run, because silently dropping it could hide
  a mixed run. The run directory is bound to the spec digest: a different spec is refused.
* **Fail-closed judge.** Selection judging runs only if the judge first PASSES validation
  under the pre-declared thresholds (``selection_judge``). Judge answers are cached by blind
  item id, so a restart never re-asks (and never gets a second, different answer).
* **Cost.** Wall-clock per stage is accumulated in ``cost_ledger.json`` across sessions. With
  an hourly rate and a budget, the runner stops cleanly - resumable - before the next step
  would exceed the budget.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

from ..provenance import canonical_json_sha256, sha256_file, sha256_text
from .backends import (BackendError, BackendIdentity, GenerationRequest, HFLocalBackend, ReplayBackend,
                       derive_seed, generate_candidates)
from .constraints import ConstraintSet
from .harness import ensure_private_dir, load_units
from .prompting import SERIALIZERS, render_prompt
from .runlog import ENV_PACKAGES, code_identity, is_safe_identifier
from .selection_judge import (HFJudgeClient, build_validation_set, run_validation, scorer_record, scorer_sha256,
                              validation_set_sha256)
from .verify import judge_item_id, judge_view

SPEC_SCHEMA = "guarded-gpu-run-v1"
PARTITIONS = ("synthetic", "development", "fresh_holdout")  # never exposed_holdout: no new results there
_SPEC_KEYS = {"schema", "run_name", "partition", "root_seed", "units", "intake_manifest", "model", "adapters",
              "decoding", "load", "generators", "judge", "out_dir", "requirements", "cost"}


class RunnerError(RuntimeError):
    pass


class BudgetExhausted(RunnerError):
    pass


# ---------------------------------------------------------------------------
# Spec
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GeneratorSpec:
    name: str
    serializer: str
    adapter: str | None
    scale: float | None
    samples: int


@dataclass
class RunSpec:
    raw: dict[str, Any]
    base: Path
    generators: list[GeneratorSpec] = field(default_factory=list)

    def path(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else (self.base / p)

    @property
    def sha256(self) -> str:
        return canonical_json_sha256(self.raw)

    @property
    def out_dir(self) -> Path:
        return self.path(self.raw["out_dir"])

    def identity(self, gen: GeneratorSpec) -> BackendIdentity:
        m = self.raw["model"]
        adapter = self.raw["adapters"][gen.adapter] if gen.adapter else None
        return BackendIdentity(
            name=gen.name, kind="hf_local", model=m["repo"], model_revision=m["revision"],
            serializer=gen.serializer, decoding=dict(self.raw["decoding"]), load=dict(self.raw["load"]),
            adapter_sha256=adapter["weights_sha256"] if adapter else None,
            adapter_scale=float(gen.scale) if adapter else None,
            adapter_config_sha256=adapter["config_sha256"] if adapter else None,
        )


def _need(d: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in d:
        raise RunnerError(f"{where}: missing {key!r}")
    return d[key]


def load_spec(path: str | Path) -> RunSpec:
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    unknown = set(raw) - _SPEC_KEYS
    if unknown:
        raise RunnerError(f"unknown spec keys {sorted(unknown)}")
    if raw.get("schema") != SPEC_SCHEMA:
        raise RunnerError(f"spec schema must be {SPEC_SCHEMA}")
    if _need(raw, "partition", "spec") not in PARTITIONS:
        raise RunnerError(f"partition must be one of {PARTITIONS}")
    seed = _need(raw, "root_seed", "spec")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise RunnerError("root_seed must be an integer")
    if raw["partition"] == "fresh_holdout" and not raw.get("intake_manifest"):
        raise RunnerError("a fresh_holdout run needs the frozen intake manifest (fresh_intake.py)")
    for key in ("units", "model", "decoding", "load", "out_dir", "requirements", "cost"):
        _need(raw, key, "spec")
    spec = RunSpec(raw, path.parent)
    adapters = raw.get("adapters") or {}
    for name, a in adapters.items():
        for k in ("dir", "weights_sha256", "config_sha256"):
            _need(a, k, f"adapter {name}")
    seen = set()
    for g in _need(raw, "generators", "spec"):
        gen = GeneratorSpec(_need(g, "name", "generator"), _need(g, "serializer", "generator"),
                            g.get("adapter"), g.get("scale"), _need(g, "samples", "generator"))
        if not is_safe_identifier(gen.name) or not gen.name or gen.name in seen:
            raise RunnerError(f"generator name {gen.name!r} must be a unique short identifier")
        seen.add(gen.name)
        if gen.serializer not in SERIALIZERS:
            raise RunnerError(f"generator {gen.name}: serializer must be one of {SERIALIZERS}")
        if gen.adapter is not None and gen.adapter not in adapters:
            raise RunnerError(f"generator {gen.name}: unknown adapter {gen.adapter!r}")
        if (gen.adapter is None) != (gen.scale is None):
            raise RunnerError(f"generator {gen.name}: adapter and scale go together")
        if isinstance(gen.samples, bool) or not isinstance(gen.samples, int) or gen.samples < 1:
            raise RunnerError(f"generator {gen.name}: samples must be an integer >= 1")
        spec.generators.append(gen)
        try:
            spec.identity(gen).validate()
        except BackendError as exc:
            raise RunnerError(f"generator {gen.name}: {exc}") from exc
    if not spec.generators:
        raise RunnerError("spec has no generators")
    judge = raw.get("judge")
    if judge:
        for k in ("name", "model", "revision", "snapshot_dir", "judge_generators", "validation_pairs"):
            _need(judge, k, "judge")
        missing = set(judge["judge_generators"]) - seen
        if missing:
            raise RunnerError(f"judge: unknown generators {sorted(missing)}")
    cost = raw["cost"]
    if cost.get("budget_usd") is not None and cost.get("hourly_rate_usd") is None:
        raise RunnerError("a budget needs an hourly rate")
    return spec


def load_spec_units(spec: RunSpec) -> list[ConstraintSet]:
    u = spec.raw["units"]
    path = spec.path(_need(u, "path", "units"))
    actual = sha256_file(path)
    if actual != _need(u, "sha256", "units"):
        raise RunnerError(f"units file digest {actual[:12]} != pinned {u['sha256'][:12]}")
    units = load_units(path)
    for unit in units:
        if unit.reference_text:
            raise RunnerError("units sent to the GPU host must not carry reference_text")
        if not is_safe_identifier(unit.unit_id) or not is_safe_identifier(unit.document):
            raise RunnerError("unit and document ids must be short identifiers")
    return units


# ---------------------------------------------------------------------------
# Estimate
# ---------------------------------------------------------------------------

def estimate(spec: RunSpec, n_units: int, *, validation_pairs: int = 0) -> dict[str, Any]:
    """Planning arithmetic. Every rate here is an ASSUMPTION from the spec until measured."""

    c = spec.raw["cost"]
    tok_s = float(c.get("assumed_decode_tokens_per_s", 15))
    mean_new = float(c.get("assumed_mean_new_tokens", 234))
    judge_tok_s = float(c.get("assumed_judge_tokens_per_s", 10))
    judge_new = float(c.get("assumed_judge_new_tokens", 350))
    load_h = float(c.get("assumed_model_load_hours", 0.03))
    gens = n_units * sum(g.samples for g in spec.generators)
    gen_h = gens * mean_new / tok_s / 3600
    judge = spec.raw.get("judge")
    judged = n_units * sum(g.samples for g in spec.generators if judge and g.name in judge["judge_generators"])
    validation_items = validation_pairs * 6 if judge else 0
    judge_h = (judged + validation_items) * judge_new / judge_tok_s / 3600
    loads = len(spec.generators) + (1 if judge else 0)
    hours = gen_h + judge_h + loads * load_h
    setup_h = float(c.get("assumed_setup_hours", 0.5))
    buffer = float(c.get("buffer_fraction", 0.25))
    billed = (hours + setup_h) * (1 + buffer)
    rate = c.get("hourly_rate_usd")
    return {
        "label": "ESTIMATE - replace with measured rates after the throughput check",
        "units": n_units, "generations": gens, "judge_calls": judged, "validation_items_approx": validation_items,
        "generation_hours": round(gen_h, 3), "judge_hours": round(judge_h, 3), "model_loads": loads,
        "compute_hours": round(hours, 3), "billed_hours_with_setup_and_buffer": round(billed, 3),
        "hourly_rate_usd": rate, "estimated_cost_usd": round(billed * rate, 2) if rate is not None else None,
        "assumptions": {"decode_tokens_per_s": tok_s, "mean_new_tokens": mean_new, "judge_tokens_per_s": judge_tok_s,
                        "judge_new_tokens": judge_new, "model_load_hours": load_h, "setup_hours": setup_h,
                        "buffer_fraction": buffer},
    }


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------

class SystemProbe:
    """The real environment. Tests inject a fake with the same three methods."""

    def gpus(self) -> list[dict[str, Any]]:
        try:
            import torch
        except ImportError:
            return []
        if not torch.cuda.is_available():  # pragma: no cover - GPU host only
            return []
        out = []  # pragma: no cover - GPU host only
        for i in range(torch.cuda.device_count()):  # pragma: no cover
            free, total = torch.cuda.mem_get_info(i)
            out.append({"name": torch.cuda.get_device_name(i), "total_mib": total // 2**20,
                        "free_mib": free // 2**20, "cuda": torch.version.cuda})
        return out  # pragma: no cover

    def packages(self) -> dict[str, str | None]:
        out: dict[str, str | None] = {}
        for name in ENV_PACKAGES:
            try:
                out[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                out[name] = None
        return out

    def disk_free_gb(self, path: Path) -> float:
        probe = path
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        return shutil.disk_usage(probe).free / 2**30


def _check_snapshot(dirpath: Path, revision: str, what: str) -> list[str]:
    problems = []
    if not dirpath.is_dir():
        return [f"{what} snapshot directory does not exist"]
    if dirpath.name != revision:
        problems.append(f"{what} snapshot directory is not named by the pinned revision")
    if not (dirpath / "config.json").is_file():
        problems.append(f"{what} config.json missing")
    if not any(dirpath.glob("*.safetensors")):
        problems.append(f"{what} has no safetensors weights")
    if not any((dirpath / n).is_file() for n in ("tokenizer.json", "tokenizer_config.json")):
        problems.append(f"{what} tokenizer files missing")
    return problems


def preflight(spec: RunSpec, probe: Any | None = None, *, repo: Path | None = None) -> dict[str, Any]:
    """Every check runs; the report lists all failures at once. Nothing is loaded or generated."""

    probe = probe or SystemProbe()
    req = spec.raw["requirements"]
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    # dependencies
    have = probe.packages()
    lock = req.get("packages", {})
    missing = [p for p in ("torch", "transformers", "peft", "bitsandbytes", "accelerate") if not have.get(p)]
    check("dependencies_installed", not missing, f"missing {missing}" if missing else "")
    drift = {p: (v, have.get(p)) for p, v in lock.items() if have.get(p) != v}
    check("dependencies_match_lock", not drift or req.get("allow_package_drift", False),
          f"drift {drift}" if drift else "")
    # GPU
    gpus = probe.gpus()
    need = int(req.get("min_gpu_free_mib", 0))
    best = max((g["free_mib"] for g in gpus), default=0)
    check("gpu_available", bool(gpus), json.dumps([g.get("name") for g in gpus]))
    check("gpu_memory", best >= need, f"best free {best} MiB, need {need} MiB")
    # artifacts
    m = spec.raw["model"]
    problems = _check_snapshot(spec.path(m["snapshot_dir"]), m["revision"], "model")
    weights = m.get("weights_sha256")
    if weights and not problems and req.get("verify_weight_digests", True):
        for fname, digest in weights.items():
            f = spec.path(m["snapshot_dir"]) / fname
            if not f.is_file() or sha256_file(f) != digest:
                problems.append(f"model weight file {fname} missing or digest differs")
    check("model_snapshot", not problems, "; ".join(problems))
    for name, a in (spec.raw.get("adapters") or {}).items():
        d = spec.path(a["dir"])
        wf, cf = d / "adapter_model.safetensors", d / "adapter_config.json"
        ok = wf.is_file() and cf.is_file() and sha256_file(wf) == a["weights_sha256"] \
            and sha256_file(cf) == a["config_sha256"]
        check(f"adapter:{name}", ok, "" if ok else "adapter weights/config missing or digest differs")
    judge = spec.raw.get("judge")
    if judge:
        jp = _check_snapshot(spec.path(judge["snapshot_dir"]), judge["revision"], "judge")
        check("judge_snapshot", not jp, "; ".join(jp))
        vp = spec.path(judge["validation_pairs"])
        vok = vp.is_file() and (not judge.get("validation_pairs_sha256")
                                or sha256_file(vp) == judge["validation_pairs_sha256"])
        check("judge_validation_pairs", vok, "" if vok else "validation pairs missing or digest differs")
    # data
    try:
        units = load_spec_units(spec)
        check("units", True, f"{len(units)} units")
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        units = []
        check("units", False, f"{type(exc).__name__}: {exc}")
    if spec.raw["partition"] == "fresh_holdout":
        im = spec.raw["intake_manifest"]
        ip = spec.path(im["path"])
        ok = ip.is_file() and sha256_file(ip) == im.get("sha256")
        detail = "" if ok else "intake manifest missing or digest differs"
        if ok:
            manifest = json.loads(ip.read_text(encoding="utf-8"))
            test_docs = {d["document"] for d in manifest.get("documents", []) if d.get("split") == "test"}
            stray = sorted({u.document for u in units} - test_docs)
            if manifest.get("status") != "frozen" or stray:
                ok, detail = False, f"intake not frozen or {len(stray)} unit documents outside its test split"
        check("fresh_holdout_intake", ok, detail)
    # output destination
    out = spec.out_dir
    try:
        if spec.raw["partition"] != "synthetic":
            ensure_private_dir(out)
        check("output_private", True)
    except Exception as exc:  # noqa: BLE001
        check("output_private", False, str(exc))
    free = probe.disk_free_gb(out)
    check("disk_space", free >= float(req.get("min_disk_free_gb", 0)), f"{free:.1f} GB free")
    if (out / "runner_manifest.json").is_file():
        existing = json.loads((out / "runner_manifest.json").read_text(encoding="utf-8"))
        check("resume_compatible", existing.get("spec_sha256") == spec.sha256,
              "" if existing.get("spec_sha256") == spec.sha256 else "out_dir belongs to a different spec")
    # code
    if spec.raw["partition"] != "synthetic":
        code = code_identity(repo)
        check("code_clean", not code["tracked_tree_dirty"] and code["commit"] != "unknown", code["commit"])
    # cost
    vpairs = 0
    if judge and spec.path(judge["validation_pairs"]).is_file():
        vpairs = sum(1 for l in spec.path(judge["validation_pairs"]).read_text(encoding="utf-8").splitlines() if l.strip())
    est = estimate(spec, len(units), validation_pairs=vpairs)
    cost = spec.raw["cost"]
    if spec.raw["partition"] != "synthetic":
        check("hourly_rate_recorded", cost.get("hourly_rate_usd") is not None, "record the live rate before launch")
    if cost.get("budget_usd") is not None and est["estimated_cost_usd"] is not None:
        check("budget_covers_estimate", est["estimated_cost_usd"] <= float(cost["budget_usd"]),
              f"estimate {est['estimated_cost_usd']} vs budget {cost['budget_usd']}")
    return {"ok": all(c["ok"] for c in checks), "checks": checks, "estimate": est, "spec_sha256": spec.sha256}


# ---------------------------------------------------------------------------
# Checkpointed JSONL
# ---------------------------------------------------------------------------

class CheckpointLog:
    """Append-only JSON lines with crash recovery. ``key`` identifies a row."""

    def __init__(self, path: Path, key: Callable[[Mapping[str, Any]], tuple]):
        self.path = path
        self._key = key
        self.rows: dict[tuple, dict[str, Any]] = {}
        self.recovered_torn_line = False
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            return
        data = path.read_bytes()
        lines = data.split(b"\n")
        tail = lines.pop()  # b"" when the file ends with a newline
        if tail:
            # A torn final write: drop it and rewrite the file without it.
            self.recovered_torn_line = True
            tmp = path.with_name(path.name + ".recover")
            tmp.write_bytes(b"".join(line + b"\n" for line in lines))
            tmp.replace(path)
        for n, line in enumerate(lines, 1):
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise RunnerError(f"{path.name}: line {n} is damaged; refusing to guess what it held") from exc
            if not isinstance(row, dict):
                raise RunnerError(f"{path.name}: line {n} is not an object")
            k = self._key(row)
            if k in self.rows:
                raise RunnerError(f"{path.name}: duplicate row {k}")
            self.rows[k] = row

    def __contains__(self, k: tuple) -> bool:
        return k in self.rows

    def append(self, row: dict[str, Any]) -> None:
        k = self._key(row)
        if k in self.rows:
            raise RunnerError(f"{self.path.name}: row {k} already written")
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.rows[k] = row


class CachedJudge:
    """Judge answers persisted by blind item id: a restart never re-asks a judge."""

    def __init__(self, client: Any, log: CheckpointLog):
        self._client, self._log = client, log

    @property
    def scorer(self):
        return self._client.scorer

    @property
    def is_test_double(self) -> bool:
        return self._client.is_test_double

    def judge(self, view: Mapping[str, Any]) -> Mapping[str, Any]:
        k = (view["item_id"],)
        if k in self._log:
            return self._log.rows[k]["item"]
        item = dict(self._client.judge(view))
        self._log.append({"item_id": view["item_id"], "item": item})
        return item


# ---------------------------------------------------------------------------
# Cost ledger
# ---------------------------------------------------------------------------

class CostLedger:
    def __init__(self, path: Path, hourly_rate: float | None, budget: float | None, clock: Callable[[], float]):
        self.path, self.rate, self.budget, self.clock = path, hourly_rate, budget, clock
        self.data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"sessions": []}
        self.session = {"started": clock(), "wall_s": 0.0, "stage_s": {}, "generations": 0, "judge_calls": 0,
                        "new_tokens": 0, "stopped": None}
        self.data["sessions"].append(self.session)

    def prior_wall_s(self) -> float:
        return sum(s["wall_s"] for s in self.data["sessions"] if s is not self.session)

    def spent_usd(self) -> float | None:
        if self.rate is None:
            return None
        return (self.prior_wall_s() + self.clock() - self.session["started"]) / 3600 * self.rate

    def add(self, stage: str, seconds: float, **counts: int) -> None:
        self.session["stage_s"][stage] = self.session["stage_s"].get(stage, 0.0) + seconds
        for k, v in counts.items():
            self.session[k] += v

    def ensure_affordable(self, next_step_s: float) -> None:
        spent = self.spent_usd()
        if spent is None or self.budget is None:
            return
        if spent + next_step_s / 3600 * self.rate > self.budget:
            raise BudgetExhausted(f"next step would exceed the budget ({spent:.2f} of {self.budget} USD spent)")

    def save(self, stopped: str | None = None) -> None:
        self.session["wall_s"] = self.clock() - self.session["started"]
        self.session["stopped"] = stopped
        total_s = self.prior_wall_s() + self.session["wall_s"]
        self.data.update({"hourly_rate_usd": self.rate, "budget_usd": self.budget,
                          "runner_wall_hours": round(total_s / 3600, 4),
                          "runner_cost_usd": round(total_s / 3600 * self.rate, 2) if self.rate is not None else None,
                          "note": "runner wall-clock only; add host setup/idle time billed outside the runner"})
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
        tmp.replace(self.path)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

BackendFactory = Callable[[BackendIdentity, Path, "Path | None"], Any]
JudgeFactory = Callable[[Any, Path], Any]


def _default_backend(identity: BackendIdentity, model_dir: Path, adapter_dir: Path | None) -> Any:
    return HFLocalBackend(identity, model_dir=model_dir, adapter_dir=adapter_dir)


def _default_judge(scorer: Any, model_dir: Path) -> Any:
    return HFJudgeClient(scorer, model_dir=model_dir)


def _open_manifest(spec: RunSpec, out: Path, units: Sequence[ConstraintSet], repo: Path | None) -> dict[str, Any]:
    manifest = {
        "schema": "guarded-gpu-run-manifest-v1",
        "spec_sha256": spec.sha256,
        "units_sha256": canonical_json_sha256([u.sha256() for u in units]),
        "identities": {g.name: spec.identity(g).sha256() for g in spec.generators},
        "partition": spec.raw["partition"],
    }
    path = out / "runner_manifest.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if any(existing.get(k) != v for k, v in manifest.items()):
            raise RunnerError(f"{out} belongs to a different run spec; use a new out_dir")
        return existing
    manifest["code"] = code_identity(repo)
    manifest["environment"] = SystemProbe().packages()
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
    return manifest


def _release_gpu_memory() -> None:
    import gc

    gc.collect()
    torch = sys.modules.get("torch")  # never import torch just to free memory
    if torch is not None and torch.cuda.is_available():  # pragma: no cover - GPU host only
        torch.cuda.empty_cache()


def _gen_key(row: Mapping[str, Any]) -> tuple:
    return (row["unit_id"], int(row["sample_index"]))


def run(spec: RunSpec, *, backend_factory: BackendFactory = _default_backend,
        judge_factory: JudgeFactory = _default_judge, probe: Any | None = None,
        clock: Callable[[], float] = time.monotonic, repo: Path | None = None,
        skip_preflight: bool = False, session_id: str | None = None) -> dict[str, Any]:
    """Generate, validate the judge, judge. Returns the status record (also written to disk)."""

    if not skip_preflight:
        report = preflight(spec, probe, repo=repo)
        if not report["ok"]:
            failed = [c["check"] for c in report["checks"] if not c["ok"]]
            raise RunnerError(f"preflight failed: {failed}")
    units = load_spec_units(spec)
    out = spec.out_dir
    _open_manifest(spec, out, units, repo)
    cost = spec.raw["cost"]
    ledger = CostLedger(out / "cost_ledger.json", cost.get("hourly_rate_usd"), cost.get("budget_usd"), clock)
    per_gen_s = float(cost.get("assumed_mean_new_tokens", 234)) / float(cost.get("assumed_decode_tokens_per_s", 15))
    status: dict[str, Any] = {"phase": "generate", "stopped": None, "generators": {}, "judge": None}
    root_seed = spec.raw["root_seed"]
    try:
        for gen in spec.generators:
            ident = spec.identity(gen)
            log = CheckpointLog(out / "generations" / f"{gen.name}.jsonl", _gen_key)
            expected = {(u.unit_id, k) for u in units for k in range(gen.samples)}
            stray = set(log.rows) - expected
            if stray:
                raise RunnerError(f"{gen.name}: {len(stray)} rows do not belong to this spec")
            for row in log.rows.values():
                u = next(x for x in units if x.unit_id == row["unit_id"])
                if (row.get("backend_sha256") != ident.sha256()
                        or row.get("prompt_sha256") != sha256_text(render_prompt(u, gen.serializer))
                        or row.get("seed") != derive_seed(root_seed, u.unit_id, "sample", row["sample_index"])):
                    raise RunnerError(f"{gen.name}: stored row {_gen_key(row)} has different provenance")
            todo = [(u, k) for u in units for k in range(gen.samples) if (u.unit_id, k) not in log]
            status["generators"][gen.name] = {"expected": len(expected), "done": len(log.rows),
                                              "recovered_torn_line": log.recovered_torn_line}
            if not todo:
                continue
            adapter_dir = spec.path(spec.raw["adapters"][gen.adapter]["dir"]) if gen.adapter else None
            backend = backend_factory(ident, spec.path(spec.raw["model"]["snapshot_dir"]), adapter_dir)
            try:
                for unit, k in todo:
                    ledger.ensure_affordable(per_gen_s)
                    prompt = render_prompt(unit, gen.serializer)
                    seed = derive_seed(root_seed, unit.unit_id, "sample", k)
                    t0 = clock()
                    result = backend.generate(GenerationRequest(unit, prompt, seed, k))
                    elapsed = clock() - t0
                    if result.identity.sha256() != ident.sha256():
                        raise RunnerError(f"{gen.name}: backend returned a different identity")
                    if result.prompt_sha256 != sha256_text(prompt) or not isinstance(result.text, str):
                        raise RunnerError(f"{gen.name}: backend reported another prompt or non-text output")
                    log.append({"unit_id": unit.unit_id, "sample_index": k, "text": result.text,
                                "backend_sha256": ident.sha256(), "prompt_sha256": result.prompt_sha256,
                                "input_ids_sha256": result.input_ids_sha256, "seed": seed,
                                "new_tokens": result.new_tokens, "hit_token_limit": bool(result.hit_token_limit),
                                "elapsed_s": round(elapsed, 3)})
                    ledger.add("generate", elapsed, generations=1, new_tokens=int(result.new_tokens or 0))
                    status["generators"][gen.name]["done"] = len(log.rows)
            finally:
                close = getattr(backend, "close", None)
                if callable(close):
                    close()
                del backend
                _release_gpu_memory()  # one model resident at a time: fits a 24 GB card
        status["phase"] = "judge"
        if spec.raw.get("judge"):
            status["judge"] = _judge_phase(spec, units, out, ledger, judge_factory, session_id)
        status["phase"] = "complete"
    except BudgetExhausted as exc:
        status["stopped"] = f"budget: {exc}"
    except KeyboardInterrupt:
        status["stopped"] = "interrupted"
        raise
    finally:
        ledger.save(status["stopped"])
        _write_json(out / "status.json", status)
    if status["phase"] == "complete":
        _write_handoff(spec, out)
    return status


def _judge_phase(spec: RunSpec, units: Sequence[ConstraintSet], out: Path, ledger: CostLedger,
                 judge_factory: JudgeFactory, session_id: str | None) -> dict[str, Any]:
    j = spec.raw["judge"]
    scorer = scorer_record(model=j["model"], revision=j["revision"],
                           session_id=session_id or f"{spec.raw['run_name']}:{spec.sha256[:12]}")
    client = judge_factory(scorer, spec.path(j["snapshot_dir"]))
    pairs = []
    for line in spec.path(j["validation_pairs"]).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            pairs.append((ConstraintSet.from_dict(row["unit"]), row["text"]))
    items = build_validation_set(pairs)
    record_path = out / "judge_validation.json"
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else None
    if not (record and record.get("validation_set_sha256") == validation_set_sha256(items)
            and record.get("scorer_sha256") == scorer_sha256(scorer)):
        vlog = CheckpointLog(out / "judge" / "validation_items.jsonl", lambda r: (r["item_id"],))
        cached = CachedJudge(client, vlog)
        per_item = CheckpointLog(out / "judge" / "validation_outcomes.jsonl", lambda r: (r["item_id"],))
        t0 = ledger.clock()

        def keep(item, outcome):
            if (outcome["item_id"],) not in per_item:
                per_item.append(outcome)

        record = run_validation(cached, items, on_item=keep)
        ledger.add("judge_validation", ledger.clock() - t0, judge_calls=len(items))
        _write_json(record_path, record)
    result = {"validation": record["status"], "validation_failed_because": record.get("failed_because", []),
              "judged": 0}
    if record["status"] != "passed":
        return result  # fail closed: no selection judgments exist, so the guarded arm cannot run
    jlog = CheckpointLog(out / "judge" / f"{j['name']}.jsonl", lambda r: (r["item_id"],))
    cached = CachedJudge(client, jlog)
    gens = [g for g in spec.generators if g.name in j["judge_generators"]]
    replays = []
    for g in gens:
        rows = list(CheckpointLog(out / "generations" / f"{g.name}.jsonl", _gen_key).rows.values())
        replays.append((ReplayBackend(replace(spec.identity(g), kind="replay"), rows, require_provenance=True),
                        g.samples))
    per_call_s = float(spec.raw["cost"].get("assumed_judge_new_tokens", 350)) / float(
        spec.raw["cost"].get("assumed_judge_tokens_per_s", 10))
    unanswered = 0
    for unit in units:
        # Exactly the harness's candidates: same ids, same stripping, same seeds.
        for cand in generate_candidates(unit, replays, root_seed=spec.raw["root_seed"]):
            iid = judge_item_id(unit, cand)
            if (iid,) in jlog:
                continue
            ledger.ensure_affordable(per_call_s)
            t0 = ledger.clock()
            try:
                cached.judge(judge_view(unit, cand, iid))
            except Exception:  # noqa: BLE001 - an unanswered item stays missing: the harness
                unanswered += 1  # then sees judge_unavailable for it, which never approves.
            ledger.add("judge", ledger.clock() - t0, judge_calls=1)
    # The harness's ReplayJudge reads bare items; its config takes the scorer record below.
    _write_jsonl(out / "judge" / f"{j['name']}.items.jsonl", [r["item"] for r in jlog.rows.values()])
    _write_json(out / "judge" / f"{j['name']}.scorer.json", scorer.to_dict())
    result["judged"] = len(jlog.rows)
    result["unanswered"] = unanswered
    result["scorer"] = scorer.to_dict()
    return result


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def _write_handoff(spec: RunSpec, out: Path) -> None:
    """Digests of everything the CPU-side harness will read."""

    files = sorted(p for p in out.rglob("*") if p.is_file() and p.suffix in (".jsonl", ".json")
                   and p.name not in ("handoff.json", "cost_ledger.json", "status.json"))
    _write_json(out / "handoff.json", {
        "spec_sha256": spec.sha256,
        "identities": {g.name: spec.identity(g).to_dict() for g in spec.generators},
        "files": {str(p.relative_to(out)).replace("\\", "/"): sha256_file(p) for p in files},
    })


def harness_config(spec: RunSpec, template: Mapping[str, Any]) -> dict[str, Any]:
    """Fill a harness config template from a COMPLETED run: replay identities, paths relative to
    the run directory, the judge's scorer record and validation record, root seed, partition.
    The template supplies only arms, verifier sets, comparisons and the evaluator fields."""

    out = spec.out_dir
    status = json.loads((out / "status.json").read_text(encoding="utf-8"))
    if status.get("phase") != "complete":
        raise RunnerError("the run is not complete")
    cfg = json.loads(json.dumps(template))
    for key in ("backends", "judges", "root_seed", "data_partition", "units_path"):
        if key in cfg and cfg[key] not in (None, "<FILLED BY runner harness-config>"):
            raise RunnerError(f"template must leave {key!r} to the runner")
    cfg["root_seed"] = spec.raw["root_seed"]
    cfg["data_partition"] = spec.raw["partition"]
    cfg["units_path"] = str(spec.path(spec.raw["units"]["path"]))
    cfg["backends"] = {g.name: {"type": "replay", "identity": replace(spec.identity(g), kind="replay").to_dict(),
                                "path": str(out / "generations" / f"{g.name}.jsonl")} for g in spec.generators}
    cfg["judges"] = {}
    j = spec.raw.get("judge")
    if j and (out / "judge" / f"{j['name']}.items.jsonl").exists():
        cfg["judges"][j["name"]] = {
            "type": "replay", "path": str(out / "judge" / f"{j['name']}.items.jsonl"),
            "scorer": json.loads((out / "judge" / f"{j['name']}.scorer.json").read_text(encoding="utf-8")),
            "validation": str(out / "judge_validation.json")}
    return cfg


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - thin CLI
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("command", choices=("preflight", "estimate", "run", "harness-config"))
    p.add_argument("spec")
    p.add_argument("template", nargs="?", help="harness-config: harness template JSON")
    p.add_argument("output", nargs="?", help="harness-config: where to write the filled config")
    args = p.parse_args(argv)
    spec = load_spec(args.spec)
    if args.command == "harness-config":
        if not args.template or not args.output or Path(args.output).exists():
            p.error("harness-config needs TEMPLATE and a new OUTPUT path")
        cfg = harness_config(spec, json.loads(Path(args.template).read_text(encoding="utf-8")))
        Path(args.output).write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        print(args.output)
        return 0
    if args.command == "estimate":
        print(json.dumps(estimate(spec, len(load_spec_units(spec))), indent=1))
        return 0
    if args.command == "preflight":
        report = preflight(spec)
        print(json.dumps(report, indent=1))
        return 0 if report["ok"] else 2
    status = run(spec)
    print(json.dumps(status, indent=1))
    return 0 if status["phase"] == "complete" else 3


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
