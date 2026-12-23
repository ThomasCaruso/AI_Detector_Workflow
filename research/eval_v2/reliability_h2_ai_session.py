"""AI-scored session C on the H2 items (PROTOCOL DEVIATION; NOT A HUMAN GATE).

On 2026-11-04 the operator directed that the 20 replacement items (R-01..R-20)
be scored by Claude (claude-opus-5-5, the operator's interactive Claude Code
session) instead of by a human. Session H2 therefore cannot become an
independent human session either. This script records that exposure first,
then ingests Claude's scoring as a separate, AI-labelled session C and compares
it with session A on the same items.

Session A was scored by the same model, so C vs A is AI-vs-AI agreement. It
does not satisfy task_compliance_human_vs_scorer_kappa_min; the human
comparison is reported as not estimable
(docs/research/EVAL_V2_HUMAN_SESSION_CORRECTION.md).

Subcommands (run from the repo root):

  record-exposure  Write corrections/H2_exposure_record.json (once, before the packet is read).
  ingest           Parse Claude's session-C response (strict schema; keeps attempts).
  analyze          C vs A on the H2 items, session_vs_session criteria, descriptive only.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import reliability_h2_amendment as amend  # noqa: E402
import reliability_study as rs  # noqa: E402
from reliability_study import v2, write_json  # noqa: E402

from authorship_shift.eval_agreement import compare_sessions  # noqa: E402
from authorship_shift.provenance import sha256_file  # noqa: E402

SESSION = "C"
MODEL = "claude-opus-5-5"
OUT = amend.AMEND / "ai_session_C"
EXPOSURE = amend.CORRECTIONS / "H2_exposure_record.json"
LABELS = [*amend.LABELS, "AI-SCORED SESSION C (claude-opus-5-5) - NOT HUMAN JUDGMENT", "NOT THE HUMAN VALIDITY GATE"]


def cmd_record_exposure(_args) -> None:
    if EXPOSURE.exists():
        raise SystemExit(f"refusing to overwrite {EXPOSURE}")
    if (OUT / "responses").exists():
        raise SystemExit("session C responses already exist: exposure must be recorded first")
    manifest = json.loads((amend.AMEND / "amendment_manifest.json").read_text(encoding="utf-8"))
    record = {
        "artifact": "eval_v2_reliability_H2_exposure_record", "LABELS": LABELS,
        "recorded_on": "2026-11-04",
        "session": amend.SESSION, "items": sorted(amend._h2_key()),
        "exposure": "The operator directed that the H2 packet be scored by Claude (claude-opus-5-5, the operator's "
                    "interactive Claude Code session) instead of by a human. Recorded before Claude read the packet.",
        "consequence": "No independent human session can be drawn: H2 was the only feasible replacement. The human "
                       "comparison (task_compliance_human_vs_scorer_kappa_min) is not estimable. Claude's scoring is "
                       "ingested as AI session C, never as human judgment.",
        "packet_sha256": manifest["packet_sha256"], "sealed_key_sha256": manifest["sealed_key_sha256"],
        "packet_verified_unchanged": sha256_file(amend.AMEND / "human_packet_H2.md") == manifest["packet_sha256"],
    }
    print(json.dumps({"sha256": write_json(EXPOSURE, record)}, indent=1))


def _scorer() -> v2.ScorerRecord:
    m = amend._manifest()
    return v2.ScorerRecord(scorer_id="claude-code-interactive-operator-session", scorer_kind="llm", model=MODEL,
                           model_version=rs.SCORER["model_version"], prompt_sha256=m["scorer_prompt"]["sha256"],
                           rubric_sha256=m["rubric"]["sha256"], settings={"temperature": "n/a (interactive session)"},
                           session_id=SESSION)


def cmd_ingest(args) -> None:
    if not EXPOSURE.exists():
        raise SystemExit("record the H2 exposure first")
    raw = Path(args.response).read_text(encoding="utf-8").strip()
    raw_path = OUT / "responses" / f"session_{SESSION}.attempt{args.attempt}.raw.txt"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_path.exists():
        raise SystemExit(f"refusing to overwrite {raw_path}")
    raw_path.write_text(raw, encoding="utf-8")
    expected = set(amend._h2_key())
    result = {"session": SESSION, "attempt": args.attempt, "raw_sha256": sha256_file(raw_path), "errors": {}, "judged": []}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        result["errors"]["<response>"] = f"not JSON: {exc}"
        payload = {"items": []}
    result["reported_model_id"] = payload.get("scorer_model_id")
    if payload.get("scorer_model_id") != MODEL:
        result["errors"]["<response>"] = f"scorer_model_id must be {MODEL!r}"
        payload = {"items": []}
    seen = Counter(i.get("item_id") for i in payload.get("items", []))
    for item in payload.get("items", []):
        iid = item.get("item_id")
        if iid not in expected:
            result["errors"][str(iid)] = "unexpected item_id"
        elif seen[iid] > 1:
            result["errors"][iid] = "duplicate item_id"
        else:
            try:
                v2.judgment_from_scorer_item(item, _scorer())
                result["judged"].append(iid)
            except v2.ContractViolation as exc:
                result["errors"][iid] = str(exc)
    result["missing"] = sorted(expected - set(result["judged"]))
    write_json(raw_path.with_name(raw_path.name.replace(".raw.txt", ".ingest.json")), result)
    print(json.dumps({k: result[k] for k in ("reported_model_id", "missing", "errors")}, indent=1))


def _c_evaluations() -> list[v2.OutputEvaluation]:
    """Latest valid judgment per item across attempts."""

    by_key = {i["key"]: i for i in rs.load_items()}
    key = amend._h2_key()
    evals: dict[str, v2.OutputEvaluation] = {}
    for ingest in sorted((OUT / "responses").glob(f"session_{SESSION}.attempt*.ingest.json"),
                         key=lambda p: int(p.name.split("attempt")[1].split(".")[0])):
        info = json.loads(ingest.read_text(encoding="utf-8"))
        raw = json.loads(ingest.with_name(ingest.name.replace(".ingest.json", ".raw.txt")).read_text(encoding="utf-8"))
        for item in raw.get("items", []):
            iid = item.get("item_id")
            if iid in info["judged"]:
                src = by_key[key[iid]["key"]]
                evals[iid] = v2.evaluate_output(src["spec"], src["text"], v2.judgment_from_scorer_item(item, _scorer()),
                                                condition=src["key"], hit_token_limit=src["hit_token_limit"])
    return list(evals.values())


def cmd_analyze(_args) -> None:
    v2.assert_contract_frozen()
    amend.verify_frozen_study()
    keys = [s["key"] for s in amend._h2_key().values()]
    c = _c_evaluations()
    a, _ = rs._evaluations("A")
    a_sub = [e for e in a if e.condition in set(keys)]
    agreement = compare_sessions(a_sub, c, role="session_vs_session", expected_keys=rs._expected_keys(keys))
    result = {
        "artifact": "eval_v2_reliability_result_C_vs_A_on_H2_items", "LABELS": LABELS,
        "comparison": "AI-VS-AI agreement (session A scorer vs Claude session C) on the 20 H2 outputs. Descriptive; "
                      "the human validity gate is not estimable.",
        "human_gate": {"criterion": "task_compliance_human_vs_scorer_kappa_min", "status": "not_estimable",
                       "reason": "no independent human session exists (H and H2 both exposed)"},
        "agreement": agreement,
    }
    sha = write_json(OUT / "results" / "reliability_C_vs_A.json", result)
    print(json.dumps({"sha256": sha, "verdict": agreement["verdict"], "checks": agreement["checks"]}, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("record-exposure").set_defaults(fn=cmd_record_exposure)
    ing = sub.add_parser("ingest")
    ing.add_argument("--response", required=True)
    ing.add_argument("--attempt", type=int, default=1)
    ing.set_defaults(fn=cmd_ingest)
    sub.add_parser("analyze").set_defaults(fn=cmd_analyze)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
