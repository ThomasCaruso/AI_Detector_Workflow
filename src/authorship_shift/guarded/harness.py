"""Config-driven, restartable ablation harness with a document-level report.

Design choices that matter for validity
---------------------------------------
* Candidates are generated ONCE per (unit, backend, sample) and shared by every arm that uses
  that backend. Differences between arms that share backends are therefore differences in
  verification and selection only, not sampling luck.
* The report's unit of inference is the source document, not the output. Per-document usable
  rates are paired across arms; an exact sign test is reported as descriptive evidence.
* ``results_kind`` is derived, never declared: any test-double backend or judge makes the
  whole report SYNTHETIC. Synthetic reports describe the pipeline's logic, not model quality.
* The frozen evaluation instrument must not double as the selection verifier. The config
  names the evaluation scorer's prompt digest; a judge with the same digest is refused unless
  explicitly allowed, and then every report is labelled SELECTION_USES_EVALUATION_INSTRUMENT.
* ``data_partition = exposed_holdout`` suppresses arm-vs-arm comparisons AND per-arm usable
  rates: the exposed holdout may calibrate verifiers (rejection-reason histograms) but must
  not produce new model-comparison results, and side-by-side rates are comparisons.
* Replay files are bound to the run by content digest, so a resumed run cannot mix outputs
  from an edited replay file. Outside the synthetic partition every replayed row must carry
  its backend digest, prompt digest and seed.
* Unit records contain candidate text. Outside synthetic runs the output directory must be
  outside any git work tree or git-ignored, and tracked code must be committed.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import re
from pathlib import Path
import subprocess
from typing import Any, Mapping, Sequence

from .. import eval_contract_v2 as v2
from ..exact_stats import sign_test_exact
from .runlog import environment_versions, is_safe_identifier
from ..provenance import canonical_json_sha256
from .backends import (BackendIdentity, Candidate, GenerationBackend, ReplayBackend,
                       generate_candidates)
from .constraints import ConstraintSet
from .policy import ABSTAINED, ACCEPTED, DELIVERED, FALLBACK, AcceptancePolicy, Decision, decide
from .selection_judge import check_validation_record
from .runlog import RunStore, code_identity, is_safe_identifier
from .verify import (AnchorVerifier, ContractDeterministicVerifier, JudgeVerifier, ReplayJudge,
                     Status, TaskFormHeuristicVerifier, Verifier)

CONFIG_SCHEMA = "guarded-benchmark-v1"
PARTITIONS = ("synthetic", "development", "exposed_holdout", "fresh_holdout")


class ConfigError(ValueError):
    pass


def _require(mapping: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"{where}: missing {key!r}")
    return mapping[key]


def _check_keys(mapping: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = set(mapping) - allowed
    if unknown:
        raise ConfigError(f"{where}: unknown keys {sorted(unknown)}")


@dataclass
class Arm:
    name: str
    generate: list[tuple[str, int]]
    verifiers: list[Verifier]
    policy: AcceptancePolicy


@dataclass
class Benchmark:
    config: dict[str, Any]
    units: list[ConstraintSet]
    backends: dict[str, GenerationBackend]
    arms: list[Arm]
    labels: list[str]
    results_kind: str
    data_digests: dict[str, str]


def _identity(payload: Mapping[str, Any]) -> BackendIdentity:
    try:
        ident = BackendIdentity(**{**payload, "decoding": dict(payload.get("decoding", {}))})
    except TypeError as exc:
        raise ConfigError(f"bad backend identity: {exc}") from exc
    ident.validate()
    return ident


def _build_verifier(spec: Mapping[str, Any], judges: Mapping[str, Any], where: str) -> Verifier:
    kind = _require(spec, "type", where)
    if kind == "contract_deterministic":
        _check_keys(spec, {"type", "added_number", "added_name", "narration"}, where)
        return ContractDeterministicVerifier(**{k: Status(v) for k, v in spec.items() if k != "type"})
    if kind == "anchors":
        _check_keys(spec, {"type", "unreviewed_missing"}, where)
        return AnchorVerifier(**{k: Status(v) for k, v in spec.items() if k != "type"})
    if kind == "task_form_heuristics":
        _check_keys(spec, {"type", "echo_run"}, where)
        return TaskFormHeuristicVerifier(**{k: v for k, v in spec.items() if k != "type"})
    if kind == "judge":
        _check_keys(spec, {"type", "judge"}, where)
        ref = _require(spec, "judge", where)
        if ref not in judges:
            raise ConfigError(f"{where}: unknown judge {ref!r}")
        return JudgeVerifier(judges[ref])
    raise ConfigError(f"{where}: unknown verifier type {kind!r}")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_name(name: Any, where: str) -> str:
    if not isinstance(name, str) or not name or not is_safe_identifier(name):
        raise ConfigError(f"{where}: name {name!r} must be a short identifier ([A-Za-z0-9_.:#|/=+-])")
    return name


def load_units(path: str | Path) -> list[ConstraintSet]:
    units = [ConstraintSet.from_dict(json.loads(line))
             for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [u.unit_id for u in units]
    if len(ids) != len(set(ids)):
        raise ConfigError("duplicate unit ids")
    return units


def build(config: Mapping[str, Any], *, units: Sequence[ConstraintSet] | None = None,
          injected: Mapping[str, Any] | None = None, base_dir: str | Path = ".") -> Benchmark:
    """Validate a config and construct every component. ``injected`` supplies objects that
    cannot be expressed in JSON (test doubles, live clients) under ``{"type": "injected"}``."""

    config = dict(config)
    injected = dict(injected or {})
    base = Path(base_dir)
    _check_keys(config, {"schema", "run_name", "root_seed", "units_path", "data_partition",
                         "evaluation_scorer_prompt_sha256", "evaluation_scorer_model",
                         "allow_evaluation_scorer_as_verifier", "human_validity_gate",
                         "backends", "judges", "verifier_sets", "arms", "comparisons"}, "config")
    if _require(config, "schema", "config") != CONFIG_SCHEMA:
        raise ConfigError(f"config schema must be {CONFIG_SCHEMA}")
    partition = _require(config, "data_partition", "config")
    if partition not in PARTITIONS:
        raise ConfigError(f"data_partition must be one of {PARTITIONS}")
    eval_sha = _require(config, "evaluation_scorer_prompt_sha256", "config")
    if not isinstance(eval_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", eval_sha):
        raise ConfigError("evaluation_scorer_prompt_sha256 must be a lowercase sha256 hex digest")
    eval_model = config.get("evaluation_scorer_model")
    gate = config.get("human_validity_gate", "pending")
    if gate not in ("pending", "passed", "not_applicable"):
        raise ConfigError("human_validity_gate must be pending, passed or not_applicable")
    if not isinstance(root_seed := _require(config, "root_seed", "config"), int):
        raise ConfigError("root_seed must be an integer")

    strict = partition != "synthetic"
    digests: dict[str, str] = {}
    if units is None:
        units_file = base / _require(config, "units_path", "config")
        digests["units"] = _file_sha256(units_file)
        units = load_units(units_file)
    units = list(units)
    for u in units:
        u.validate()
        # Unit ids reach the event log and file names; an unsafe id would make the error
        # handler itself raise LogLeak and mask the original failure (review B9).
        if not is_safe_identifier(u.unit_id) or not is_safe_identifier(u.document) or not u.unit_id:
            raise ConfigError("unit ids and document ids must be short identifiers ([A-Za-z0-9_.:#|/=+-])")
    if len({u.unit_id for u in units}) != len(units):
        raise ConfigError("duplicate unit ids")

    backends: dict[str, GenerationBackend] = {}
    for name, spec in _require(config, "backends", "config").items():
        _check_name(name, "backend")
        kind = _require(spec, "type", f"backend {name}")
        if kind == "replay":
            _check_keys(spec, {"type", "identity", "path"}, f"backend {name}")
            path = base / _require(spec, "path", f"backend {name}")
            digests[f"backend:{name}"] = _file_sha256(path)
            ident = _identity(_require(spec, "identity", f"backend {name}"))
            backend: GenerationBackend = ReplayBackend.from_jsonl(ident, path, require_provenance=strict)
        elif kind == "injected":
            _check_keys(spec, {"type"}, f"backend {name}")
            if name not in injected:
                raise ConfigError(f"backend {name} is injected but nothing was supplied")
            backend = injected[name]
        else:
            raise ConfigError(f"backend {name}: unknown type {kind!r} (hf_local is constructed on the GPU host)")
        if backend.identity.name != name:
            raise ConfigError(f"backend key {name!r} != identity name {backend.identity.name!r}")
        backends[name] = backend

    judges: dict[str, Any] = {}
    for name, spec in config.get("judges", {}).items():
        _check_name(name, "judge")
        kind = _require(spec, "type", f"judge {name}")
        if kind == "replay":
            _check_keys(spec, {"type", "scorer", "path", "validation"}, f"judge {name}")
            try:
                scorer = v2.ScorerRecord(**_require(spec, "scorer", f"judge {name}"))
            except TypeError as exc:
                raise ConfigError(f"judge {name}: bad scorer record: {exc}") from exc
            path = base / _require(spec, "path", f"judge {name}")
            digests[f"judge:{name}"] = _file_sha256(path)
            rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
            judges[name] = ReplayJudge(scorer, rows)
        elif kind == "injected":
            _check_keys(spec, {"type", "validation"}, f"judge {name}")
            if name not in injected:
                raise ConfigError(f"judge {name} is injected but nothing was supplied")
            judges[name] = injected[name]
        else:
            raise ConfigError(f"judge {name}: unknown type {kind!r}")
        # A real judge may select in a non-synthetic run only with a PASSED validation record
        # for exactly its identity; an unvalidated judge must not approve anything.
        if strict and not judges[name].is_test_double:
            if "validation" not in spec:
                raise ConfigError(f"judge {name}: a non-synthetic run needs a passed validation record")
            vpath = base / spec["validation"]
            digests[f"judge_validation:{name}"] = _file_sha256(vpath)
            try:
                check_validation_record(json.loads(vpath.read_text(encoding="utf-8")), judges[name].scorer)
            except (ValueError, OSError) as exc:
                raise ConfigError(f"judge {name}: {exc}") from exc

    labels: list[str] = []
    for name, judge in judges.items():
        if strict and not judge.scorer.metadata_complete:
            raise ConfigError(f"judge {name}: scorer metadata is incomplete; a non-synthetic run must "
                              "record who judged and under which prompt")
        same_model = eval_model is not None and judge.scorer.model_version == eval_model
        if judge.scorer.prompt_sha256 == eval_sha or same_model:
            if not config.get("allow_evaluation_scorer_as_verifier", False):
                raise ConfigError(
                    f"judge {name} uses the frozen evaluation scorer prompt or model; selecting with "
                    "the instrument that will evaluate the result invalidates the evaluation"
                )
            labels.append("SELECTION_USES_EVALUATION_INSTRUMENT")

    sets = {_check_name(name, "verifier_set"): [_build_verifier(s, judges, f"verifier_set {name}") for s in specs]
            for name, specs in _require(config, "verifier_sets", "config").items()}

    arms: list[Arm] = []
    for spec in _require(config, "arms", "config"):
        _check_keys(spec, {"name", "generate", "verifiers", "policy"}, "arm")
        name = _check_name(_require(spec, "name", "arm"), "arm")
        try:
            gen = [(b, n) for b, n in _require(spec, "generate", f"arm {name}")]
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"arm {name}: generate must be a list of [backend, count] pairs") from exc
        if not gen:
            raise ConfigError(f"arm {name}: generates no candidates")
        if len({b for b, _ in gen}) != len(gen):
            raise ConfigError(f"arm {name}: a backend is listed twice")
        for b, n in gen:
            if b not in backends:
                raise ConfigError(f"arm {name}: unknown backend {b!r}")
            if isinstance(n, bool) or not isinstance(n, int) or n < 1:
                raise ConfigError(f"arm {name}: sample count for {b!r} must be an integer >= 1")
        vs = _require(spec, "verifiers", f"arm {name}")
        if vs not in sets:
            raise ConfigError(f"arm {name}: unknown verifier set {vs!r}")
        pol = dict(spec.get("policy", {}))
        for key in ("preference_order", "fallback_backends"):
            if key in pol:
                pol[key] = tuple(pol[key])
        try:
            policy = AcceptancePolicy(**pol)
        except TypeError as exc:
            raise ConfigError(f"arm {name}: bad policy: {exc}") from exc
        policy.validate()
        if policy.max_revisions:
            raise ConfigError(f"arm {name}: revision requires a reviser, which the harness does not inject yet")
        for b in policy.fallback_backends:
            if b not in dict(gen):
                raise ConfigError(f"arm {name}: fallback backend {b!r} generates no candidates in this arm")
        arms.append(Arm(name, gen, sets[vs], policy))
    if len({a.name for a in arms}) != len(arms):
        raise ConfigError("duplicate arm names")
    arm_names = {a.name for a in arms}
    comparisons = []
    for pair in config.get("comparisons", []):
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or pair[0] == pair[1]
                or not set(pair) <= arm_names):
            raise ConfigError(f"comparison {pair!r} must name two different arms [treatment, control]")
        comparisons.append((pair[0], pair[1]))
    if len(set(comparisons)) != len(comparisons):
        raise ConfigError("a comparison is declared twice")
    config["comparisons"] = [list(c) for c in comparisons]
    lexical_arms = sorted(a.name for a in arms if a.policy.selection == "guarded" and not any(
        v.identity.kind in ("judge", "test_double") and v.identity.name == "judge" for v in a.verifiers))
    if lexical_arms:
        # Lexical checks can only fail or escalate; an arm without a judge "accepts" on
        # absence of detected problems, which is not a meaning check (review B3/C7).
        labels.append("LEXICAL_ONLY_ACCEPTANCE:" + ",".join(lexical_arms))

    doubles = any(b.identity.is_test_double for b in backends.values()) or any(
        j.is_test_double for j in judges.values())
    kind = "SYNTHETIC_TEST_DOUBLE" if doubles or partition == "synthetic" else "REPLAYED_MODEL_OUTPUTS"
    if kind == "SYNTHETIC_TEST_DOUBLE":
        labels.insert(0, "SYNTHETIC - NOT MODEL PERFORMANCE")
    if partition == "exposed_holdout":
        labels.append("EXPOSED HOLDOUT - NO MODEL-COMPARISON RESULTS")
    if gate == "pending" and kind != "SYNTHETIC_TEST_DOUBLE":
        labels.append("HUMAN_VALIDITY_GATE_PENDING")
    return Benchmark(config, units, backends, arms, labels, kind, digests)


def _decision_record(d: Decision) -> dict[str, Any]:
    return {
        "status": d.status,
        "chosen": d.chosen.candidate.candidate_id if d.chosen else None,
        "note": d.note,
        "revisions": d.revisions,
        "outcomes": [{
            "candidate": o.candidate.to_record(include_text=True),
            "eligible": o.eligible, "reasons": o.reasons,
            "soft_scores": dict(o.report.soft_scores),
            "findings": [f.to_dict(include_evidence=True) for f in o.report.findings],
        } for o in d.outcomes],
    }


class _CachedVerifier:
    """One verdict per (verifier identity, plan, candidate) per run.

    Arms share candidates. Without a cache a stochastic judge rules on the same candidate
    once per arm, so two arms can disagree about identical text and the arm difference
    absorbs judge noise (review B5/C3). The cache makes every arm see the same verdict."""

    def __init__(self, inner: Any, cache: dict[tuple[str, str, str, str], list[Any]]):
        self._inner = inner
        self._cache = cache

    @property
    def identity(self):
        return self._inner.identity

    def verify(self, constraints: ConstraintSet, candidate: Candidate) -> list[Any]:
        key = (self._inner.identity.sha256(), constraints.sha256(), candidate.candidate_id, candidate.text_sha256)
        if key not in self._cache:
            self._cache[key] = list(self._inner.verify(constraints, candidate))
        return list(self._cache[key])


def ensure_private_dir(out_dir: str | Path) -> None:
    """Refuse an output directory that git would track: unit records hold candidate text."""

    path = Path(out_dir).resolve()
    probe = path
    while not probe.exists():
        if probe.parent == probe:  # e.g. a drive that does not exist (review B10)
            raise ConfigError(f"{out_dir}: no existing parent directory")
        probe = probe.parent
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=probe, capture_output=True, text=True)
    except OSError:
        return  # no git available: nothing can be committed from here by git
    if top.returncode != 0:
        return  # not inside a work tree
    probe_file = path / "units" / "probe.json"
    ignored = subprocess.run(["git", "check-ignore", "-q", "--no-index", str(probe_file)],
                             cwd=probe, capture_output=True, text=True)
    if ignored.returncode != 0:
        raise ConfigError(f"{out_dir} is inside a git work tree and not git-ignored; unit records contain "
                          "candidate text - use an ignored private directory")


def run(bench: Benchmark, out_dir: str | Path, *, repo: str | Path | None = None) -> dict[str, Any]:
    real = bench.results_kind != "SYNTHETIC_TEST_DOUBLE"
    if real:
        ensure_private_dir(out_dir)
    manifest = {
        "config_sha256": canonical_json_sha256(bench.config),
        "data_digests": dict(sorted(bench.data_digests.items())),
        "code": code_identity(repo),
        "backends": {n: b.identity.sha256() for n, b in sorted(bench.backends.items())},
        "verifiers": {a.name: [v.identity.sha256() for v in a.verifiers] for a in bench.arms},
        "units_sha256": canonical_json_sha256([u.sha256() for u in bench.units]),
        "units_source": "file" if "units" in bench.data_digests else "in_memory",
        "results_kind": bench.results_kind,
        "labels": bench.labels,
        "environment": environment_versions(),
    }
    manifest["code"].pop("platform", None)
    if real and manifest["code"]["tracked_tree_dirty"]:
        raise ConfigError("tracked code has uncommitted changes; commit before a non-synthetic run so the "
                          "manifest's commit identifies the code that produced the results")
    store = RunStore.open(out_dir, manifest)
    _atomic_json(Path(out_dir) / "run_config.json", bench.config)  # review E3: the run is re-buildable
    exposed = bench.config["data_partition"] == "exposed_holdout"
    store.log("run_open", units=len(bench.units), arms=[a.name for a in bench.arms], results_kind=bench.results_kind)
    root_seed = bench.config["root_seed"]
    needed: dict[str, int] = defaultdict(int)
    for arm in bench.arms:
        for b, n in arm.generate:
            needed[b] = max(needed[b], n)

    for unit in bench.units:
        input_sha = canonical_json_sha256([unit.sha256(), manifest["config_sha256"], manifest["data_digests"]])
        if store.completed(unit.unit_id, input_sha):
            store.log("unit_skip", unit=unit.unit_id)
            continue
        pool: dict[str, list[Candidate]] = {}
        decisions = {}
        verdicts: dict[tuple[str, str, str, str], list[Any]] = {}
        stage = "generate"
        try:
            for b, n in sorted(needed.items()):
                pool[b] = generate_candidates(unit, [(bench.backends[b], n)], root_seed=root_seed)
            stage = "decide"
            for arm in bench.arms:
                cands = [c for b, n in arm.generate for c in pool[b][:n]]
                d = decide(unit, cands, [_CachedVerifier(v, verdicts) for v in arm.verifiers], arm.policy)
                decisions[arm.name] = _decision_record(d)
                if exposed:  # per-arm status in the log would rebuild the suppressed rates (B17)
                    store.log("decision", unit=unit.unit_id, arm=arm.name)
                else:
                    store.log("decision", unit=unit.unit_id, arm=arm.name, status=d.status,
                              chosen=d.chosen.candidate.candidate_id if d.chosen else None,
                              failures=sorted({f.failure for o in d.outcomes for f in o.report.hard_failures
                                               if f.failure}))
        except Exception as exc:
            # Nothing is written for this unit, so a restart regenerates it. Only the error type
            # is logged: exception messages can quote inputs.
            store.log("unit_error", unit=unit.unit_id, stage=stage, error=type(exc).__name__)
            raise
        store.write_unit(unit.unit_id, input_sha, {"document": unit.document, "decisions": decisions})

    report = summarize(bench, store)
    report["manifest_sha256"] = canonical_json_sha256(manifest)
    _atomic_json(Path(out_dir) / "report.json", report)
    store.log("run_complete", results_kind=bench.results_kind)
    return report


def _atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def export_delivered(bench: Benchmark, out_dir: str | Path, arm: str, dest: str | Path) -> int:
    """Write what an arm actually DELIVERS, one JSON line per unit, for the frozen evaluator.

    ``policy_accept_rate`` is the selector grading its own choice (review C1); the claim that
    matters is the frozen evaluator's score of the delivered output. An abstention delivers an
    empty text, which the evaluator must score as a failure - never drop it. The file holds
    candidate text, so ``dest`` must be a git-ignored private path."""

    if arm not in {a.name for a in bench.arms}:
        raise ConfigError(f"unknown arm {arm!r}")
    ensure_private_dir(Path(dest).parent)
    store = RunStore(Path(out_dir), json.loads((Path(out_dir) / "manifest.json").read_text(encoding="utf-8")))
    lines = []
    for unit in bench.units:
        d = store.read_unit(unit.unit_id)["decisions"][arm]
        text, hit = "", False
        for o in d["outcomes"]:
            if o["candidate"]["candidate_id"] == d["chosen"]:
                text, hit = o["candidate"]["text"], bool(o["candidate"].get("hit_token_limit", False))
        lines.append(json.dumps({"unit_id": unit.unit_id, "document": unit.document, "arm": arm,
                                 "status": d["status"], "text": text, "hit_token_limit": hit},
                                ensure_ascii=False, sort_keys=True))
    tmp = Path(dest).with_name(Path(dest).name + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return len(lines)


def _reason_key(reason: str) -> str:
    """'FAIL anchor_present:A1 (x)' -> 'FAIL anchor_present'; free-text reasons keep two words."""

    words = reason.split()
    return " ".join([words[0], words[1].split(":")[0]] if len(words) > 1 else words[:1])


def summarize(bench: Benchmark, store: RunStore) -> dict[str, Any]:
    exposed = bench.config["data_partition"] == "exposed_holdout"
    per_arm: dict[str, Any] = {}
    doc_rates: dict[str, dict[str, float]] = {}
    for arm in bench.arms:
        status = Counter()
        reasons = Counter()
        by_doc: dict[str, list[bool]] = defaultdict(list)
        chosen_backend = Counter()
        candidates = 0
        for unit in bench.units:
            rec = store.read_unit(unit.unit_id)
            d = rec["decisions"][arm.name]
            candidates += len(d["outcomes"])
            status[d["status"]] += 1
            by_doc[unit.document].append(d["status"] in (ACCEPTED, DELIVERED))
            if d["chosen"]:
                chosen_backend[d["chosen"].rsplit("-s", 1)[0]] += 1
            for o in d["outcomes"]:
                for r in o["reasons"]:
                    reasons[_reason_key(r)] += 1
        rates = {doc: sum(v) / len(v) for doc, v in sorted(by_doc.items())}
        doc_rates[arm.name] = rates
        per_arm[arm.name] = {
            "units": len(bench.units), "documents": len(rates),
            # Compute is part of the comparison: best-of-3 must beat best-of-3 (review C4).
            "candidates_per_unit": round(candidates / len(bench.units), 3) if bench.units else 0,
            "rejection_reasons": dict(sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0]))),
        }
        if not exposed:
            per_arm[arm.name].update({
                ACCEPTED: status[ACCEPTED], DELIVERED: status[DELIVERED], FALLBACK: status[FALLBACK],
                ABSTAINED: status[ABSTAINED],
                # The selector's own verdict, not an evaluation result (review C1).
                "policy_accept_rate_document_mean": round(sum(rates.values()) / len(rates), 4) if rates else None,
                "per_document_policy_accept_rate": rates,
                "chosen_backend": dict(sorted(chosen_backend.items())),
            })
    comparisons = []
    if not exposed:
        # Only comparisons declared in the config, two-sided (review C6): an undeclared pair
        # chosen after seeing the table is a forking path, and "greater" presumes the answer.
        for b, a in bench.config.get("comparisons", []):
            diffs = [doc_rates[b][d] - doc_rates[a][d] for d in doc_rates[a]]
            test = sign_test_exact(diffs, alternative="two-sided")
            comparisons.append({
                "comparison": f"{b} - {a}", "documents": len(diffs),
                "wins": sum(x > 0 for x in diffs), "losses": sum(x < 0 for x in diffs),
                "ties": sum(x == 0 for x in diffs),
                "mean_document_difference": round(sum(diffs) / len(diffs), 4) if diffs else None,
                "sign_test_two_sided_p": round(test.p_value, 4), "n_nonzero": test.n_used,
                "metric": "policy_accept_rate (selector verdict, not the frozen evaluator)",
                "note": "declared in config; document is the unit; uncorrected for multiplicity",
            })
    return {"schema": "guarded-report-v1", "results_kind": bench.results_kind, "labels": bench.labels,
            "data_partition": bench.config["data_partition"], "arms": per_arm, "paired_comparisons": comparisons}


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - thin CLI
    import argparse

    p = argparse.ArgumentParser(description="Run a guarded-generation benchmark from a JSON config.")
    p.add_argument("config")
    p.add_argument("--out", required=True, help="run directory; put it under a git-ignored private path")
    args = p.parse_args(argv)
    cfg_path = Path(args.config)
    bench = build(json.loads(cfg_path.read_text(encoding="utf-8")), base_dir=cfg_path.parent)
    report = run(bench, args.out)
    print(json.dumps({"results_kind": report["results_kind"], "labels": report["labels"]}, indent=1))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
