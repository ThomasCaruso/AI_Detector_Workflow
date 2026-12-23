"""Primary outcome: frozen-evaluator scoring of DELIVERED outputs, blinded, then the
pre-registered paired analysis (docs/research/EXPERIMENT_DESIGN.md sections 4-6, 9).

    packet   -> prompts/<item>.prompt.md (one scorer call per item), sealed/key.json, packet.json
    ingest   -> responses/<item>.attempt<k>.raw.txt + .ingest.json   (strict: frozen item schema)
    analyze  -> per-document usable rate per arm, declared paired comparisons, Holm, decisions

Blinding: an item is one distinct (unit, text) pair; identical texts delivered by several arms
are scored once, so the scorer cannot tell arms apart and the arms cannot disagree about the
same text. Item ids are salted digests; the salt and the arm map live only in ``sealed/``.
Order is shuffled with a recorded seed. An abstention is not sent to the scorer: it is
delivered as nothing and counts as not usable. A text without a valid judgment counts as
``undetermined`` (not usable in the point estimate; the bounded rate is reported beside it).

The selection judge never appears here. The evaluator is a different model family, a
different prompt (``docs/EVAL_SCORER_PROMPT_V2.md``), sees the reference text for style
only, and is run by the operator, one fresh context per item.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import secrets
from typing import Any, Mapping, Sequence

from .. import eval_contract_v2 as v2
from ..exact_stats import sign_test_exact
from ..provenance import canonical_json_sha256, sha256_file, sha256_text
from .constraints import ConstraintSet
from .harness import ensure_private_dir

PACKET_SCHEMA = "guarded-scoring-packet-v1"
ANALYSIS_SCHEMA = "guarded-primary-analysis-v1"
PROMPT_PATH = Path(__file__).resolve().parents[3] / "docs" / "EVAL_SCORER_PROMPT_V2.md"
DELTA = 0.20  # minimum worthwhile effect, pre-declared
BOOTSTRAP_REPS = 10_000


class ScoringError(ValueError):
    pass


def evaluator_view(unit: ConstraintSet, text: str, item_id: str, reference_text: str, *,
                   hit_token_limit: bool = False) -> dict[str, Any]:
    det = v2.deterministic_checks(unit.to_task_spec(), text, hit_token_limit=hit_token_limit)
    signals = {k: list(v) for k, v in sorted(det.signals.items())}
    if det.task_form_failures:
        signals["deterministic_task_form_failures"] = sorted(det.task_form_failures)
    by = lambda kind: [c.text for c in unit.claims if c.kind == kind]  # noqa: E731
    return {"item_id": item_id, "communicative_function": unit.task.communicative_function,
            "instruction": unit.task.instruction, "content_atoms": by("content"),
            "immutable_details": by("detail"), "required_qualifications": by("qualification"),
            "reference_text": reference_text, "candidate_text": text, "deterministic_signals": signals}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_packet(units: Sequence[ConstraintSet], delivered: Mapping[str, str | Path],
                 references: Mapping[str, str], out_dir: str | Path, *, seed: int,
                 prompt_path: Path = PROMPT_PATH) -> dict[str, Any]:
    out = Path(out_dir)
    if (out / "packet.json").exists():
        raise ScoringError("packet exists; a re-scoring needs a new directory")
    ensure_private_dir(out)
    by_unit = {u.unit_id: u for u in units}
    items: dict[tuple[str, str], dict[str, Any]] = {}
    abstained: dict[str, list[str]] = defaultdict(list)
    salt = secrets.token_hex(16)
    for arm, path in sorted(delivered.items()):
        rows = _read_jsonl(Path(path))
        if sorted(r["unit_id"] for r in rows) != sorted(by_unit):
            raise ScoringError(f"arm {arm}: delivered units differ from the unit set")
        for r in rows:
            if r.get("arm") not in (None, arm):
                raise ScoringError(f"{path}: rows belong to arm {r['arm']}, not {arm}")
            if not r["text"].strip():
                abstained[arm].append(r["unit_id"])
                continue
            key = (r["unit_id"], sha256_text(r["text"]))
            entry = items.setdefault(key, {"unit_id": r["unit_id"], "text": r["text"], "arms": [],
                                           "hit_token_limit": bool(r.get("hit_token_limit", False))})
            entry["arms"].append(arm)
    order = sorted(items)
    random.Random(seed).shuffle(order)
    prompt = prompt_path.read_text(encoding="utf-8")
    sealed = {}
    (out / "prompts").mkdir(parents=True, exist_ok=True)
    for unit_id, tsha in order:
        e = items[(unit_id, tsha)]
        iid = "E-" + sha256_text(f"{salt}|{unit_id}|{tsha}")[:16]
        if unit_id not in references:
            raise ScoringError(f"{unit_id}: no reference text for the evaluator")
        view = evaluator_view(by_unit[unit_id], e["text"], iid, references[unit_id],
                              hit_token_limit=e["hit_token_limit"])
        (out / "prompts" / f"{iid}.prompt.md").write_text(
            prompt + "\n\n# ITEMS\n\n" + json.dumps([view], ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        sealed[iid] = {"unit_id": unit_id, "text_sha256": tsha, "arms": sorted(e["arms"]),
                       "hit_token_limit": e["hit_token_limit"]}
    (out / "sealed").mkdir(exist_ok=True)
    (out / "sealed" / "key.json").write_text(json.dumps({"salt": salt, "items": sealed,
                                                         "abstained": dict(abstained)}, indent=1), encoding="utf-8")
    packet = {"schema": PACKET_SCHEMA, "items": len(sealed), "order": [i for i in sealed],
              "seed": seed, "prompt_sha256": sha256_file(prompt_path), "contract_sha256": v2.contract_sha256(),
              "delivered_sha256": {a: sha256_file(Path(p)) for a, p in sorted(delivered.items())},
              "units_sha256": canonical_json_sha256([u.sha256() for u in units]),
              "instructions": "Score each prompts/<item>.prompt.md in its own fresh scorer context, in the "
                              "listed order. Do not open sealed/ until every item is ingested."}
    (out / "packet.json").write_text(json.dumps(packet, indent=1), encoding="utf-8")
    return {"items": len(sealed), "abstentions": {a: len(v) for a, v in abstained.items()},
            "texts_shared_by_arms": sum(1 for s in sealed.values() if len(s["arms"]) > 1)}


def ingest(packet_dir: str | Path, item_id: str, response_text: str, scorer: v2.ScorerRecord) -> dict[str, Any]:
    out = Path(packet_dir)
    packet = json.loads((out / "packet.json").read_text(encoding="utf-8"))
    if item_id not in packet["order"]:
        raise ScoringError(f"unknown item {item_id}")
    if scorer.prompt_sha256 != packet["prompt_sha256"]:
        raise ScoringError("scorer record names another prompt than the packet's")
    resp = out / "responses"
    resp.mkdir(exist_ok=True)
    attempt = 1 + len(list(resp.glob(f"{item_id}.attempt*.raw.txt")))
    raw = resp / f"{item_id}.attempt{attempt}.raw.txt"
    raw.write_text(response_text, encoding="utf-8")
    record = {"item_id": item_id, "attempt": attempt, "raw_sha256": sha256_file(raw), "scorer": scorer.to_dict(),
              "valid": False, "error": None}
    try:
        payload = json.loads(response_text.strip())
        reported = payload.get("scorer_model_id")
        record["reported_model_id"] = reported
        if reported != scorer.model:
            raise ScoringError(f"scorer reports model {reported!r}, record says {scorer.model!r}")
        items = payload.get("items", [])
        if len(items) != 1 or items[0].get("item_id") != item_id:
            raise ScoringError("response must hold exactly this one item")
        v2.judgment_from_scorer_item(items[0], scorer)
        record["valid"] = True
        record["item"] = items[0]
    except (json.JSONDecodeError, AttributeError, ScoringError, v2.ContractViolation) as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    (resp / f"{item_id}.attempt{attempt}.ingest.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    return {k: record[k] for k in ("item_id", "attempt", "valid", "error")}


# ---------------------------------------------------------------------------
# statistics (stdlib only)
# ---------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-14:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1 - math.exp(lbt) * _betacf(b, a, 1 - x) / b


def t_cdf(t: float, df: int) -> float:
    x = df / (df + t * t)
    tail = 0.5 * _betainc(df / 2, 0.5, x)
    return 1 - tail if t > 0 else tail


def t_quantile(p: float, df: int) -> float:
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def wilcoxon_two_sided_exact(diffs: Sequence[float]) -> dict[str, Any]:
    """Exact signed-rank test by dynamic programming over doubled (integer) ranks; exact for any
    n this experiment can reach (enumeration in exact_stats stops at 24)."""

    kept = [d for d in diffs if d != 0]
    n = len(kept)
    if not n:
        return {"p_value": 1.0, "n_used": 0, "w_plus": 0.0}
    order = sorted(range(n), key=lambda i: abs(kept[i]))
    ranks2 = [0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(kept[order[j + 1]]) == abs(kept[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks2[order[k]] = i + j + 2  # 2 x average rank
        i = j + 1
    total = sum(ranks2)
    dist = [0] * (total + 1)
    dist[0] = 1
    for r in ranks2:
        for s in range(total, r - 1, -1):
            dist[s] += dist[s - r]
    w2 = sum(r for r, d in zip(ranks2, kept) if d > 0)
    count = 2 ** n
    upper = sum(dist[w2:]) / count
    lower = sum(dist[:w2 + 1]) / count
    return {"p_value": min(1.0, 2 * min(upper, lower)), "n_used": n, "w_plus": w2 / 2}


def holm(pvalues: Mapping[str, float]) -> dict[str, float]:
    order = sorted(pvalues, key=lambda k: pvalues[k])
    m, running, out = len(order), 0.0, {}
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[k]))
        out[k] = running
    return out


def paired_summary(diffs: Sequence[float], *, seed: int, reps: int = BOOTSTRAP_REPS) -> dict[str, Any]:
    n = len(diffs)
    mean = sum(diffs) / n
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n else float("nan")
    if n > 1 and sd > 0:
        tq = t_quantile(0.975, n - 1)
        t_ci = [mean - tq * se, mean + tq * se]
        t_p = 2 * (1 - t_cdf(abs(mean / se), n - 1))
    else:
        t_ci, t_p = [mean, mean], (1.0 if mean == 0 else 0.0)
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(reps))
    sign = sign_test_exact(diffs, alternative="two-sided")
    return {"documents": n, "mean_difference": round(mean, 4), "sd": round(sd, 4),
            "t_ci95": [round(x, 4) for x in t_ci], "t_p_two_sided": round(t_p, 6),
            "bootstrap_ci95": [round(boots[int(0.025 * reps)], 4), round(boots[int(0.975 * reps) - 1], 4)],
            "sign_test_p_two_sided": round(sign.p_value, 6),
            "wilcoxon_exact_p_two_sided": round(wilcoxon_two_sided_exact(diffs)["p_value"], 6),
            "wins": sum(d > 0 for d in diffs), "losses": sum(d < 0 for d in diffs), "ties": sum(d == 0 for d in diffs)}


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------

def _latest_valid(packet_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for f in sorted((packet_dir / "responses").glob("*.ingest.json"),
                    key=lambda p: (p.name.split(".attempt")[0], int(p.name.split(".attempt")[1].split(".")[0]))):
        rec = json.loads(f.read_text(encoding="utf-8"))
        if rec["valid"]:
            out[rec["item_id"]] = rec
    return out


def analyze(packet_dir: str | Path, units: Sequence[ConstraintSet], *, arms: Sequence[str],
            confirmatory: Sequence[tuple[str, str]], descriptive: Sequence[tuple[str, str]] = (),
            partition: str, alpha: float, human_validity_gate: str = "pending", seed: int = 0) -> dict[str, Any]:
    out = Path(packet_dir)
    key = json.loads((out / "sealed" / "key.json").read_text(encoding="utf-8"))
    judged = _latest_valid(out)
    by_unit = {u.unit_id: u for u in units}
    status: dict[str, dict[str, str]] = {a: {} for a in arms}
    evals: dict[str, list[v2.OutputEvaluation]] = defaultdict(list)
    missing = 0
    for iid, meta in key["items"].items():
        rec = judged.get(iid)
        unit = by_unit[meta["unit_id"]]
        text = None
        if rec:
            text = json.loads((out / "prompts" / f"{iid}.prompt.md").read_text(encoding="utf-8")
                              .split("# ITEMS\n\n", 1)[1])[0]["candidate_text"]
            ev = v2.evaluate_output(unit.to_task_spec(), text,
                                    v2.judgment_from_scorer_item(rec["item"], v2.ScorerRecord(**rec["scorer"])),
                                    condition=iid, hit_token_limit=meta["hit_token_limit"])
            st = ev.usable_status
        else:
            missing += 1
            ev, st = None, "undetermined"
        for arm in meta["arms"]:
            if arm in status:
                status[arm][meta["unit_id"]] = st
                if ev is not None:
                    evals[arm].append(ev)
    for arm, unit_ids in key["abstained"].items():
        for u in unit_ids:
            if arm in status:
                status[arm][u] = "abstained"
    docs = sorted({u.document for u in units})
    per_doc: dict[str, dict[str, float]] = {a: {} for a in arms}
    per_doc_upper: dict[str, dict[str, float]] = {a: {} for a in arms}
    arms_out = {}
    for arm in arms:
        if set(status[arm]) != set(by_unit):
            raise ScoringError(f"arm {arm}: not every unit has a delivered output")
        for d in docs:
            us = [u.unit_id for u in units if u.document == d]
            per_doc[arm][d] = sum(status[arm][u] == "usable" for u in us) / len(us)
            per_doc_upper[arm][d] = sum(status[arm][u] in ("usable", "undetermined") for u in us) / len(us)
        c = Counter(status[arm].values())
        ev = evals[arm]
        arms_out[arm] = {
            "usable_rate_document_mean": round(sum(per_doc[arm].values()) / len(docs), 4),
            "usable_rate_upper_bound_document_mean": round(sum(per_doc_upper[arm].values()) / len(docs), 4),
            "status_counts": dict(sorted(c.items())),
            "task_form_failure_outputs": sum(e.has_task_form_failure for e in ev),
            "semantic_failure_outputs": sum(e.has_semantic_failure for e in ev),
            "abstention_rate": round(c["abstained"] / len(by_unit), 4),
            "style_composite_among_usable": (round(sum(e.style_composite for e in ev if e.usable and e.style_composite
                                                       is not None) / max(1, sum(e.usable for e in ev)), 4)
                                             if any(e.usable for e in ev) else None),
        }
    comps = {}
    for b, a in (*confirmatory, *descriptive):
        comps[f"{b} - {a}"] = paired_summary([per_doc[b][d] - per_doc[a][d] for d in docs],
                                             seed=seed + len(comps))
    raw_p = {f"{b} - {a}": comps[f"{b} - {a}"]["wilcoxon_exact_p_two_sided"] for b, a in confirmatory}
    adj = holm(raw_p) if raw_p else {}
    confirm_ok = partition == "fresh_holdout" and human_validity_gate == "passed" and missing == 0
    for name, c in comps.items():
        c["role"] = "confirmatory" if name in raw_p else "descriptive"
        if name in raw_p:
            c["holm_p"] = round(adj[name], 6)
            positive = adj[name] < alpha and c["t_ci95"][0] > 0
            c["decision"] = ("adopt" if positive and c["mean_difference"] >= DELTA else
                             "positive_below_delta" if positive else "not_shown")
            if not confirm_ok:
                c["decision"] = "exploratory_only:" + c["decision"]
    labels = []
    if partition != "fresh_holdout":
        labels.append("EXPLORATORY - NOT A FRESH HOLDOUT")
    if human_validity_gate != "passed":
        labels.append("HUMAN_VALIDITY_GATE_PENDING")
    if missing:
        labels.append(f"INCOMPLETE SCORING - {missing} ITEMS WITHOUT A VALID JUDGMENT")
    return {"schema": ANALYSIS_SCHEMA, "labels": labels, "partition": partition, "alpha": alpha,
            "delta": DELTA, "documents": len(docs), "units": len(by_unit), "items_scored": len(judged),
            "items_missing": missing, "arms": arms_out, "comparisons": comps,
            "test_for_holm": "exact Wilcoxon signed-rank, two-sided, on per-document usable-rate differences",
            "packet_sha256": sha256_file(out / "packet.json")}


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - thin CLI
    import argparse

    from .harness import load_units

    p = argparse.ArgumentParser(description="Frozen-evaluator scoring of delivered outputs")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("packet")
    b.add_argument("--units", required=True)
    b.add_argument("--references", required=True, help="JSONL with unit_id and reference_text")
    b.add_argument("--delivered", nargs="+", required=True, help="ARM=path/to/export.jsonl")
    b.add_argument("--out", required=True)
    b.add_argument("--seed", type=int, required=True)
    i = sub.add_parser("ingest")
    i.add_argument("--packet", required=True)
    i.add_argument("--item", required=True)
    i.add_argument("--response", required=True, help="file holding the scorer's final message")
    i.add_argument("--scorer", required=True, help="JSON scorer record (eval_contract_v2.ScorerRecord)")
    a = sub.add_parser("analyze")
    a.add_argument("--packet", required=True)
    a.add_argument("--units", required=True)
    a.add_argument("--analysis", required=True, help="pre-declared analysis config (configs/experiment_f)")
    a.add_argument("--stage", choices=("stage1", "final"), required=True)
    a.add_argument("--partition", required=True)
    a.add_argument("--human-validity-gate", default="pending")
    args = p.parse_args(argv)
    if args.cmd == "packet":
        refs = {r["unit_id"]: r["reference_text"] for r in _read_jsonl(Path(args.references))}
        delivered = dict(x.split("=", 1) for x in args.delivered)
        print(json.dumps(build_packet(load_units(args.units), delivered, refs, args.out, seed=args.seed), indent=1))
    elif args.cmd == "ingest":
        scorer = v2.ScorerRecord(**json.loads(Path(args.scorer).read_text(encoding="utf-8")))
        print(json.dumps(ingest(args.packet, args.item, Path(args.response).read_text(encoding="utf-8"), scorer)))
    else:
        cfg = json.loads(Path(args.analysis).read_text(encoding="utf-8"))
        r = analyze(args.packet, load_units(args.units), arms=cfg["arms"],
                    confirmatory=[tuple(c) for c in cfg["confirmatory"]],
                    descriptive=[tuple(c) for c in cfg["descriptive"]], partition=args.partition,
                    alpha=cfg["alpha"][args.stage], human_validity_gate=args.human_validity_gate, seed=cfg["seed"])
        print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
