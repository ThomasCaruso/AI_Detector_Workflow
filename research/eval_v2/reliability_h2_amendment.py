"""Replacement human session H2 for the eval-contract-v2 reliability study (PROTOCOL DEVIATION).

The original human packet (session H, items H-01..H-20) was exposed to an
AI-generated per-item assessment that the operator read and agreed with before
any independent human scoring. Its human judgments can no longer be independent
of an AI scorer. This script leaves every original study artifact untouched,
records that exposure, and draws a replacement 20-item packet from the outputs
whose individual v2 evaluations have not been shown to the operator.

The frozen protocol (docs/EVAL_CONTRACT_V2.md section 3) defines no replacement
procedure. This is a recorded deviation, not a sanctioned step: see
docs/research/EVAL_V2_HUMAN_SESSION_CORRECTION.md. The selection procedure,
rubric, scorer prompt, thresholds and A/B results are unchanged.

Subcommands (run from the repo root):

  build    Verify the frozen study is unchanged, write the H1 exposure record,
           and build the H2 packet, template and sealed key. Refuses to rebuild.
  ingest   Parse the operator's filled H2 response (strict schema; keeps attempts).
  analyze  H2 vs session A on H2's 20 items (compliance kappa is the only gate).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import reliability_study as rs  # noqa: E402
from reliability_study import STUDY, v2, write_json  # noqa: E402

from authorship_shift.eval_agreement import compare_sessions, select_review_subset  # noqa: E402
from authorship_shift.provenance import sha256_file  # noqa: E402

AMEND = STUDY / "human_replacement_H2"
CORRECTIONS = STUDY / "corrections"
EXPOSED_SESSION = "H"
SESSION = "H2"
SEED = "20261104-H2"  # fixed in the commit that adds this script, before the subset exists
N = rs.HUMAN_N
LABELS = [*rs.LABELS, "PROTOCOL DEVIATION: REPLACEMENT HUMAN SESSION H2 (original H exposed to an AI assessment)"]


def _manifest() -> dict:
    return json.loads((STUDY / "freeze_manifest.json").read_text(encoding="utf-8"))


def verify_frozen_study() -> dict:
    """Refuse unless every original artifact still matches the freeze manifest."""

    m = _manifest()
    checks = {
        "sealed/item_key.json": (STUDY / "sealed/item_key.json", m["sealed_key_sha256"]),
        "human/human_packet.md": (STUDY / "human/human_packet.md", m["human"]["packet_sha256"]),
        "human/human_response_template.json": (STUDY / "human/human_response_template.json", m["human"]["template_sha256"]),
        **{rel: (rs.ROOT / rel, sha) for rel, sha in m["code_sha256"].items()},
        **{rel: (rs.ROOT / rel, sha) for rel, sha in m["inputs_read_only"].items()},
        m["rubric"]["path"]: (rs.ROOT / m["rubric"]["path"], m["rubric"]["sha256"]),
        m["scorer_prompt"]["path"]: (rs.ROOT / m["scorer_prompt"]["path"], m["scorer_prompt"]["sha256"]),
    }
    bad = [name for name, (path, sha) in checks.items() if sha256_file(path) != sha]
    if bad:
        raise SystemExit(f"frozen study artifacts changed: {bad}")
    return {name: sha for name, (_, sha) in checks.items()}


def _sealed() -> dict:
    return json.loads((STUDY / "sealed/item_key.json").read_text(encoding="utf-8"))


def _packet_markdown(views: list[dict]) -> str:
    md = ["# Human review packet H2 (blinded, replacement) - eval-contract-v2 reliability study", "",
          "RETROSPECTIVE, EXPLORATORY, PROTOCOL DEVIATION (replacement for an exposed packet).",
          "Score each item on your own with docs/EVAL_CONTRACT_V2.md. Do not use any AI assistant, and do not "
          "consult other files, scores or assessments about these outputs while scoring.",
          "Fill human_response_template.json (same schema as the scorer prompt).", ""]
    for view in views:
        md += [f"## {view['item_id']}", "", f"**Function:** {view['communicative_function']}  ", f"**Instruction:** {view['instruction']}", "",
               "**Content atoms:**", *[f"- {a}" for a in view["content_atoms"]], "",
               "**Immutable details:**", *[f"- {a}" for a in view["immutable_details"]], "",
               "**Required qualifications:**", *[f"- {a}" for a in view["required_qualifications"]], "",
               "**Reference text (style only):**", "", *["> " + line for line in view["reference_text"].splitlines()], "",
               "**Candidate:**", "", *["> " + line for line in view["candidate_text"].splitlines()], "",
               f"**Deterministic signals to confirm or dismiss:** `{json.dumps(view['deterministic_signals'], ensure_ascii=False)}`", "", "---", ""]
    return "\n".join(md)


def cmd_build(_args) -> None:
    v2.assert_contract_frozen()
    if rs.git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("tracked working tree is dirty: commit this amendment (and its seed) first")
    if AMEND.exists():
        raise SystemExit(f"{AMEND} already exists: refusing to rebuild")
    frozen = verify_frozen_study()

    items = rs.load_items()
    by_key = {i["key"]: i for i in items}
    sealed = _sealed()
    exposed = sorted(s["key"] for s in sealed.values() if s["session"] == EXPOSED_SESSION)
    assert len(exposed) == N
    exposed_units = {by_key[k]["unit"]["unit_id"] for k in exposed}
    pool = [i for i in items if i["key"] not in set(exposed)]

    exposure = {
        "artifact": "eval_v2_reliability_H1_exposure_record", "LABELS": LABELS,
        "recorded_on": "2026-11-04",
        "session": EXPOSED_SESSION, "items": [hid for hid, s in sorted(sealed.items()) if s["session"] == EXPOSED_SESSION],
        "exposure": "An AI-generated per-item assessment of all 20 items (produced by a Claude model outside this study, "
                    "not under the frozen scorer setup) was read and agreed with by the operator before any independent "
                    "human scoring of the packet.",
        "consequence": "Session H cannot be scored as an independent human session. It is preserved unchanged and is not "
                       "ingested. The AI assessment is not human judgment and is not ingested anywhere.",
        "replacement": f"session {SESSION}, see {AMEND.relative_to(STUDY)}",
        "original_artifacts_sha256": {k: frozen[k] for k in ("human/human_packet.md", "human/human_response_template.json", "sealed/item_key.json")},
    }
    exposure_sha = write_json(CORRECTIONS / "H1_exposure_record.json", exposure)

    strata_items = [{"key": i["key"], "document": i["spec"].document, "condition": i["condition_private"], "stratum": i["stratum"]} for i in pool]
    subset = select_review_subset(strata_items, N, SEED)
    assert len(subset) == N and not set(subset) & set(exposed)
    order = list(subset)
    random.Random(f"{SEED}-order").shuffle(order)
    ids = [f"R-{n:02d}" for n in range(1, len(order) + 1)]
    views = [rs.scorer_view(by_key[k], rid) for k, rid in zip(order, ids)]

    packet = AMEND / "human_packet_H2.md"
    packet.parent.mkdir(parents=True, exist_ok=True)
    packet.write_text(_packet_markdown(views), encoding="utf-8")
    template = {"scorer_model_id": "human", "items": [
        {"item_id": rid, "artifact_produced": None, "function_performed": None, "task_form_failures": [], "semantic_failures": [],
         "fidelity": {k: None for k in v2.FIDELITY_COMPONENTS}, "style": {k: None for k in v2.STYLE_DIMENSIONS},
         "quality": {k: None for k in v2.QUALITY_DIMENSIONS}, "dismissed_signals": {}, "rationale": ""} for rid in ids]}
    template_sha = write_json(AMEND / "human_response_template_H2.json", template)
    key_sha = write_json(AMEND / "sealed" / "item_key_H2.json", {rid: {"key": k, "session": SESSION, "batch": 0} for rid, k in zip(ids, order)})

    manifest = {
        "artifact": "eval_v2_reliability_H2_amendment_manifest", "LABELS": LABELS,
        "code_commit": rs.git("rev-parse", "HEAD"),
        "amendment_code_sha256": sha256_file(Path(__file__).resolve()),
        "frozen_study_verified_sha256": frozen,
        "exposure_record_sha256": exposure_sha,
        "selection": "select_review_subset (unchanged frozen procedure: stratum = v1 flag group, documents round-robin) "
                     "over the 75 outputs minus the 20 exposed session-H outputs",
        "seed": SEED, "order_seed": f"{SEED}-order", "n": N,
        "pool": {"eligible": len(pool), "excluded_exposed": len(exposed),
                 "per_stratum": dict(Counter(i["stratum"] for i in pool))},
        "selected": {
            "documents_covered": len({by_key[k]["spec"].document for k in subset}),
            "per_stratum": dict(Counter(by_key[k]["stratum"] for k in subset)),
            "units_covered": len({by_key[k]["unit"]["unit_id"] for k in subset}),
            "items_whose_unit_has_an_exposed_sibling": sum(by_key[k]["unit"]["unit_id"] in exposed_units for k in subset),
        },
        "limitations": [
            "All 75 outputs and their v1 scores were already known to the operator (protocol section 3); this applies to H2 exactly as to H.",
            "Units share one plan across five adapter scales; an H2 item may share its plan with an exposed H item.",
            "The pool excludes the exposed items, so H2's stratum and document mix differs from H's.",
        ],
        "packet_sha256": sha256_file(packet), "template_sha256": template_sha, "sealed_key_sha256": key_sha,
    }
    write_json(AMEND / "amendment_manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("code_commit", "seed", "n", "pool", "selected", "packet_sha256")}, indent=1))


def _scorer() -> v2.ScorerRecord:
    m = _manifest()
    return v2.ScorerRecord(scorer_id="operator", scorer_kind="human", model="human", model_version="n/a",
                           prompt_sha256=m["scorer_prompt"]["sha256"], rubric_sha256=m["rubric"]["sha256"],
                           settings={}, session_id=SESSION)


def _h2_key() -> dict:
    return json.loads((AMEND / "sealed" / "item_key_H2.json").read_text(encoding="utf-8"))


def cmd_ingest(args) -> None:
    raw = Path(args.response).read_text(encoding="utf-8").strip()
    raw_path = AMEND / "responses" / f"session_{SESSION}.attempt{args.attempt}.raw.txt"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_path.exists():
        raise SystemExit(f"refusing to overwrite {raw_path}")
    raw_path.write_text(raw, encoding="utf-8")
    expected = set(_h2_key())
    result = {"session": SESSION, "attempt": args.attempt, "raw_sha256": sha256_file(raw_path), "errors": {}, "judged": []}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        result["errors"]["<response>"] = f"not JSON: {exc}"
        payload = {"items": []}
    result["reported_model_id"] = payload.get("scorer_model_id")
    if payload.get("scorer_model_id") != "human":
        result["errors"]["<response>"] = "scorer_model_id must be 'human'"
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


def _h2_evaluations() -> list[v2.OutputEvaluation]:
    """Latest valid judgment per item across attempts."""

    by_key = {i["key"]: i for i in rs.load_items()}
    key = _h2_key()
    evals: dict[str, v2.OutputEvaluation] = {}
    for ingest in sorted((AMEND / "responses").glob(f"session_{SESSION}.attempt*.ingest.json"),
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
    verify_frozen_study()
    keys = [s["key"] for s in _h2_key().values()]
    h2 = _h2_evaluations()
    a, _ = rs._evaluations("A")
    a_sub = [e for e in a if e.condition in set(keys)]
    result = {
        "artifact": "eval_v2_reliability_result_H2_vs_A", "LABELS": LABELS,
        "comparison": "AGREEMENT WITH AN INDEPENDENT HUMAN on 20 replacement outputs; only task-compliance kappa is gated.",
        "agreement": compare_sessions(a_sub, h2, role="human_vs_scorer", expected_keys=rs._expected_keys(keys)),
    }
    sha = write_json(AMEND / "results" / "reliability_H2_vs_A.json", result)
    print(json.dumps({"sha256": sha, "verdict": result["agreement"]["verdict"], "checks": result["agreement"]["checks"]}, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").set_defaults(fn=cmd_build)
    ing = sub.add_parser("ingest")
    ing.add_argument("--response", required=True)
    ing.add_argument("--attempt", type=int, default=1)
    ing.set_defaults(fn=cmd_ingest)
    sub.add_parser("analyze").set_defaults(fn=cmd_analyze)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
