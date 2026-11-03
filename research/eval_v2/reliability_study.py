"""eval-contract-v2 scorer-reliability study (RETROSPECTIVE, EXPLORATORY).

Instrument validation only. It re-scores the 75 frozen post-hoc scale-sweep
candidates under the frozen v2 rubric; it never changes a frozen record or an
experiment verdict, and it generates no model output.

Subcommands (run from the repo root):

  build        Refuses unless the contract is FROZEN and the tracked tree is
               clean. Writes blinded batch prompts for sessions A and B, the
               human packet, sealed keys and the freeze manifest.
  ingest       Parse one scorer response for one batch (strict schema).
  analyze      Session A vs B agreement (test-retest repeatability).
  analyze-human  Human (H) vs session A agreement, once the human file exists.
  synthetic    Write a prompt over synthetic items, to check the prompt before freezing.

Private study files live under research/lora/local_corpus/ (git-ignored).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from authorship_shift import eval_contract_v2 as v2  # noqa: E402
from authorship_shift.eval_agreement import compare_sessions, document_bootstrap, select_review_subset  # noqa: E402
from authorship_shift.provenance import canonical_json_sha256, sha256_file, sha256_text  # noqa: E402

SCALE = ROOT / "research/lora/local_corpus/personal_style/posthoc_scale"
PACKAGE = SCALE / "blind_package/posthoc_scale_blinded_scoring_package.json"
ROWS = SCALE / "results/scale_unblinded_rows_complete.json"
STUDY = ROOT / "research/lora/local_corpus/personal_style/eval_v2_reliability"
PROMPT = ROOT / "docs/EVAL_SCORER_PROMPT_V2.md"
RUBRIC = ROOT / "docs/EVAL_CONTRACT_V2.md"
CODE = [ROOT / "src/authorship_shift/eval_contract_v2.py", ROOT / "src/authorship_shift/eval_agreement.py", Path(__file__).resolve()]

SELECTION_SEED = "20261102"
SESSIONS = ("A", "B")
BATCHES = 5
HUMAN_N = 20
BOOTSTRAP_REPS = 2000
LABELS = ["RETROSPECTIVE", "EXPLORATORY", "INSTRUMENT VALIDATION ONLY", "NOT AN EXPERIMENT VERDICT"]

# The only text a scorer context receives besides its packet file. Frozen with the prompt.
AGENT_WRAPPER = (
    "Use the Read tool exactly once, on this file: {path}\n"
    "It contains your complete scoring instructions followed by the items to score. "
    "After reading it, do not use any other tool and do not open any other file or directory. "
    "Follow the instructions in the file exactly. Your final message must be only the JSON object it specifies."
)

SCORER = {
    "scorer_id": "claude-code-general-purpose-subagent",
    "scorer_kind": "llm",
    "model": "claude-opus-5-5",
    "model_version": "claude-opus-5-5 (exact model ID; no finer version string is exposed)",
    "settings": {
        "temperature": "not_controllable",
        "interface": "Claude Code 2.1.282 (CLI), Agent tool, subagent_type general-purpose, no model override",
        "model_source": "~/.claude/settings.json model=claude-opus-5-5; no subagent model override configured",
        "context": "fresh subagent context per batch; prompt passed inline; scorer instructed to use no tools",
    },
}


def write_json(path: Path, value) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    return sha256_file(path)


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


# ---------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------

def plan_source(unit) -> str:
    return "\n".join([unit["instruction"], *unit["content_atoms"], *unit["immutable_details"], *unit["required_qualifications"]])


def load_items() -> list[dict]:
    package = json.loads(PACKAGE.read_text(encoding="utf-8"))
    rows = {r["anonymous_label"]: r for r in json.loads(ROWS.read_text(encoding="utf-8"))["rows"]}
    items = []
    for unit in package["units_data"]:
        spec = v2.TaskSpec(
            unit_id=unit["unit_id"], document=unit["document"], communicative_function=unit["communicative_function"],
            source_text=plan_source(unit), immutable_details=tuple(unit["immutable_details"]),
        )
        for cand in unit["candidates"]:
            row = rows[cand["label"]]
            hit = bool(row["truncated"])
            det = v2.deterministic_checks(spec, cand["text"], hit_token_limit=hit)
            flags = row["hard_failure_categories"]
            stratum = ("v1_task_form" if "task_failure" in flags else "v1_semantic" if flags else "v1_clean")
            items.append({
                "key": cand["label"], "unit": unit, "spec": spec, "text": cand["text"], "hit_token_limit": hit,
                "deterministic": det, "stratum": stratum, "condition_private": row["condition"],
            })
    return items


def scorer_view(item: dict, item_id: str) -> dict:
    """Exactly what a scorer sees. No scale, label, v1 score, verdict, detector value or path."""

    unit, det = item["unit"], item["deterministic"]
    signals = {k: list(v) for k, v in sorted(det.signals.items())}
    if det.task_form_failures:
        signals["deterministic_task_form_failures"] = sorted(det.task_form_failures)
    return {
        "item_id": item_id,
        "communicative_function": unit["communicative_function"],
        "instruction": unit["instruction"],
        "content_atoms": unit["content_atoms"],
        "immutable_details": unit["immutable_details"],
        "required_qualifications": unit["required_qualifications"],
        "reference_text": unit["reference_target_text"],
        "candidate_text": item["text"],
        "deterministic_signals": signals,
    }


def batch_prompt(views: list[dict]) -> str:
    return PROMPT.read_text(encoding="utf-8") + "\n\n# ITEMS\n\n" + json.dumps(views, ensure_ascii=False, indent=1) + "\n"


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

def cmd_build(_args) -> None:
    v2.assert_contract_frozen()
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("tracked working tree is dirty: commit the frozen instrument first")
    if STUDY.exists():
        raise SystemExit(f"{STUDY} already exists: refusing to rebuild a frozen study")

    items = load_items()
    assert len(items) == 75 and len({i["key"] for i in items}) == 75
    by_key = {i["key"]: i for i in items}
    units = sorted({i["unit"]["unit_id"] for i in items})
    manifest = {
        "artifact": "eval_v2_reliability_freeze_manifest", "LABELS": LABELS,
        "contract_version": v2.CONTRACT_VERSION, "contract_sha256": v2.contract_sha256(),
        "contract_status": v2.CONTRACT["status"], "criteria": v2.CONTRACT["proposed_reliability_criteria"],
        "code_commit": git("rev-parse", "HEAD"),
        "rubric": {"path": str(RUBRIC.relative_to(ROOT)), "sha256": sha256_file(RUBRIC)},
        "scorer_prompt": {"path": str(PROMPT.relative_to(ROOT)), "sha256": sha256_file(PROMPT)},
        "agent_wrapper": {"text": AGENT_WRAPPER, "sha256": sha256_text(AGENT_WRAPPER)},
        "code_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in CODE},
        "inputs_read_only": {str(PACKAGE.relative_to(ROOT)): sha256_file(PACKAGE), str(ROWS.relative_to(ROOT)): sha256_file(ROWS)},
        "selection_seed": SELECTION_SEED, "bootstrap_reps": BOOTSTRAP_REPS,
        "scorer_planned": SCORER,
        "design": {
            "outputs": 75, "units": len(units), "documents": len({i["spec"].document for i in items}),
            "batches_per_session": BATCHES,
            "batching_rule": "each batch holds exactly one candidate per unit, so no candidate is ever scored in the same context as another candidate from its comparison group",
            "word_bounds": "none: no unit instruction states a length requirement",
            "hit_token_limit_source": "frozen unblinded rows field 'truncated'",
            "signal_source_text": "instruction + content atoms + immutable details + required qualifications",
        },
        "sessions": {}, "human": {},
    }

    sealed: dict[str, dict] = {}
    for session in SESSIONS:
        rng = random.Random(f"{SELECTION_SEED}-session-{session}")
        batches: list[list[str]] = [[] for _ in range(BATCHES)]
        for unit_id in units:
            keys = sorted(i["key"] for i in items if i["unit"]["unit_id"] == unit_id)
            rng.shuffle(keys)
            for b, key in enumerate(keys):
                batches[b].append(key)
        manifest["sessions"][session] = {"seed": f"{SELECTION_SEED}-session-{session}", "batches": {}}
        for b, keys in enumerate(batches, start=1):
            rng.shuffle(keys)
            ids = [f"{session}{b}-{rng.randrange(16**4):04x}" for _ in keys]
            assert len(set(ids)) == len(ids)
            text = batch_prompt([scorer_view(by_key[k], i) for k, i in zip(keys, ids)])
            path = STUDY / "packets" / f"session_{session}_batch_{b}.prompt.md"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            manifest["sessions"][session]["batches"][str(b)] = {
                "items": len(keys), "prompt_file": path.name, "prompt_sha256": sha256_file(path),
            }
            sealed.update({i: {"key": k, "session": session, "batch": b} for k, i in zip(keys, ids)})

    strata_items = [{"key": i["key"], "document": i["spec"].document, "condition": i["condition_private"], "stratum": i["stratum"]} for i in items]
    subset = select_review_subset(strata_items, HUMAN_N, SELECTION_SEED)
    rng = random.Random(f"{SELECTION_SEED}-human")
    order = list(subset)
    rng.shuffle(order)
    human_ids = [f"H-{n:02d}" for n in range(1, len(order) + 1)]
    sealed.update({hid: {"key": k, "session": "H", "batch": 0} for hid, k in zip(human_ids, order)})
    views = [scorer_view(by_key[k], hid) for k, hid in zip(order, human_ids)]
    human_md = ["# Human review packet (blinded) - eval-contract-v2 reliability study", "",
                "RETROSPECTIVE, EXPLORATORY. Score each item on its own with docs/EVAL_CONTRACT_V2.md.",
                "Fill human_response_template.json (same schema as the scorer prompt). Do not consult other files about these outputs while scoring.", ""]
    for view in views:
        human_md += [f"## {view['item_id']}", "", f"**Function:** {view['communicative_function']}  ", f"**Instruction:** {view['instruction']}", "",
                     "**Content atoms:**", *[f"- {a}" for a in view["content_atoms"]], "",
                     "**Immutable details:**", *[f"- {a}" for a in view["immutable_details"]], "",
                     "**Required qualifications:**", *[f"- {a}" for a in view["required_qualifications"]], "",
                     "**Reference text (style only):**", "", *["> " + line for line in view["reference_text"].splitlines()], "",
                     "**Candidate:**", "", *["> " + line for line in view["candidate_text"].splitlines()], "",
                     f"**Deterministic signals to confirm or dismiss:** `{json.dumps(view['deterministic_signals'], ensure_ascii=False)}`", "", "---", ""]
    hp = STUDY / "human" / "human_packet.md"
    hp.parent.mkdir(parents=True, exist_ok=True)
    hp.write_text("\n".join(human_md), encoding="utf-8")
    template = {"scorer_model_id": "human", "items": [
        {"item_id": hid, "artifact_produced": None, "function_performed": None, "task_form_failures": [], "semantic_failures": [],
         "fidelity": {k: None for k in v2.FIDELITY_COMPONENTS}, "style": {k: None for k in v2.STYLE_DIMENSIONS},
         "quality": {k: None for k in v2.QUALITY_DIMENSIONS}, "dismissed_signals": {}, "rationale": ""} for hid in human_ids]}
    tsha = write_json(STUDY / "human" / "human_response_template.json", template)
    strata = Counter(by_key[k]["stratum"] for k in subset)
    manifest["human"] = {
        "n": len(subset), "selection": "select_review_subset(stratum = v1 flag group; exposed v1 labels used deliberately so rare categories appear)",
        "seed": SELECTION_SEED, "order_seed": f"{SELECTION_SEED}-human",
        "documents_covered": len({by_key[k]["spec"].document for k in subset}),
        "per_document": dict(Counter(by_key[k]["spec"].document for k in subset)),
        "per_stratum": dict(strata),
        "packet_sha256": sha256_file(hp), "template_sha256": tsha,
    }
    manifest["sealed_key_sha256"] = write_json(STUDY / "sealed" / "item_key.json", sealed)
    write_json(STUDY / "freeze_manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("code_commit", "contract_sha256", "rubric", "scorer_prompt", "human")}, indent=1))


# ---------------------------------------------------------------------------
# ingest / analyze
# ---------------------------------------------------------------------------

def _scorer_record(session: str, batch: int, agent_id: str) -> v2.ScorerRecord:
    manifest = json.loads((STUDY / "freeze_manifest.json").read_text(encoding="utf-8"))
    return v2.ScorerRecord(
        **{k: SCORER[k] for k in ("scorer_id", "scorer_kind", "model", "model_version", "settings")},
        prompt_sha256=manifest["scorer_prompt"]["sha256"], rubric_sha256=manifest["rubric"]["sha256"],
        session_id=f"{session}{batch}:{agent_id}",
    )


def cmd_ingest(args) -> None:
    raw = Path(args.response).read_text(encoding="utf-8").strip()
    out_dir = STUDY / "responses"
    raw_path = out_dir / f"session_{args.session}_batch_{args.batch}.attempt{args.attempt}.raw.txt"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if raw_path.exists():
        raise SystemExit(f"refusing to overwrite {raw_path}")
    raw_path.write_text(raw, encoding="utf-8")
    sealed = json.loads((STUDY / "sealed/item_key.json").read_text(encoding="utf-8"))
    expected = {i for i, s in sealed.items() if s["session"] == args.session and s["batch"] == args.batch}
    result = {"session": args.session, "batch": args.batch, "attempt": args.attempt, "agent_id": args.agent_id,
              "raw_sha256": sha256_file(raw_path), "errors": {}, "judged": []}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        result["errors"]["<response>"] = f"not JSON: {exc}"
        payload = {"items": []}
    result["reported_model_id"] = payload.get("scorer_model_id")
    seen = Counter(i.get("item_id") for i in payload.get("items", []))
    scorer = _scorer_record(args.session, args.batch, args.agent_id)
    for item in payload.get("items", []):
        iid = item.get("item_id")
        if iid not in expected:
            result["errors"][str(iid)] = "unexpected item_id"
            continue
        if seen[iid] > 1:
            result["errors"][iid] = "duplicate item_id"
            continue
        try:
            v2.judgment_from_scorer_item(item, scorer)
            result["judged"].append(iid)
        except v2.ContractViolation as exc:
            result["errors"][iid] = str(exc)
    result["missing"] = sorted(expected - set(result["judged"]))
    write_json(out_dir / f"session_{args.session}_batch_{args.batch}.attempt{args.attempt}.ingest.json", result)
    print(json.dumps({k: result[k] for k in ("reported_model_id", "missing", "errors")}, indent=1))


def _evaluations(session: str) -> tuple[list[v2.OutputEvaluation], dict]:
    """Latest valid judgment per item; condition key = frozen candidate label (internal only)."""

    by_key = {i["key"]: i for i in load_items()}
    sealed = json.loads((STUDY / "sealed/item_key.json").read_text(encoding="utf-8"))
    evals: dict[str, v2.OutputEvaluation] = {}
    meta = {"model_ids_reported": Counter(), "attempts": Counter()}
    for ingest in sorted((STUDY / "responses").glob(f"session_{session}_batch_*.ingest.json")):
        info = json.loads(ingest.read_text(encoding="utf-8"))
        raw = json.loads((STUDY / "responses" / ingest.name.replace(".ingest.json", ".raw.txt")).read_text(encoding="utf-8"))
        meta["model_ids_reported"][str(info["reported_model_id"])] += 1
        meta["attempts"][str(info["attempt"])] += 1
        scorer = (_scorer_record(session, info["batch"], info["agent_id"]) if session != "H" else v2.ScorerRecord(
            scorer_id="operator", scorer_kind="human", model="human", model_version="n/a",
            prompt_sha256=json.loads((STUDY / "freeze_manifest.json").read_text(encoding="utf-8"))["scorer_prompt"]["sha256"],
            rubric_sha256=json.loads((STUDY / "freeze_manifest.json").read_text(encoding="utf-8"))["rubric"]["sha256"],
            settings={}, session_id="H"))
        for item in raw.get("items", []):
            iid = item.get("item_id")
            if iid not in info["judged"]:
                continue
            src = by_key[sealed[iid]["key"]]
            evals[iid] = v2.evaluate_output(src["spec"], src["text"], v2.judgment_from_scorer_item(item, scorer),
                                            condition=src["key"], hit_token_limit=src["hit_token_limit"])
    return list(evals.values()), {k: dict(v) for k, v in meta.items()}


def _expected_keys(keys: list[str]) -> list[tuple[str, str, str]]:
    by_key = {i["key"]: i for i in load_items()}
    return [(by_key[k]["spec"].document, by_key[k]["spec"].unit_id, k) for k in keys]


def _usable_distribution(evals) -> dict:
    return dict(Counter(e.usable_status for e in evals))


def cmd_analyze(args) -> None:
    v2.assert_contract_frozen()
    a, meta_a = _evaluations("A")
    b, meta_b = _evaluations("B")
    keys = [i["key"] for i in load_items()]
    result = {
        "artifact": "eval_v2_reliability_result_A_vs_B", "LABELS": LABELS,
        "comparison": "TEST-RETEST REPEATABILITY: two fresh contexts of the same model under the same frozen prompt. This is NOT agreement with an independent human.",
        "unit_note": "75 outputs from 15 units in 8 source documents; outputs are not independent; per-document agreement and document-cluster bootstrap reported.",
        "scorer_meta": {"A": meta_a, "B": meta_b},
        "usable_status_distribution": {"A": _usable_distribution(a), "B": _usable_distribution(b)},
        "agreement": compare_sessions(a, b, expected_keys=_expected_keys(keys)),
        "uncertainty": document_bootstrap(a, b, reps=BOOTSTRAP_REPS, seed=int(SELECTION_SEED)),
    }
    sha = write_json(STUDY / "results" / "reliability_A_vs_B.json", result)
    print(json.dumps({"sha256": sha, "verdict": result["agreement"]["verdict"], "checks": result["agreement"]["checks"]}, indent=1))


def cmd_analyze_human(args) -> None:
    v2.assert_contract_frozen()
    h, meta_h = _evaluations("H")
    a, _ = _evaluations("A")
    sealed = json.loads((STUDY / "sealed/item_key.json").read_text(encoding="utf-8"))
    human_keys = [s["key"] for s in sealed.values() if s["session"] == "H"]
    a_sub = [e for e in a if e.condition in set(human_keys)]
    result = {
        "artifact": "eval_v2_reliability_result_H_vs_A", "LABELS": LABELS,
        "comparison": "AGREEMENT WITH AN INDEPENDENT HUMAN on 20 stratified outputs; only task-compliance kappa is gated.",
        "agreement": compare_sessions(a_sub, h, role="human_vs_scorer", expected_keys=_expected_keys(human_keys)),
    }
    sha = write_json(STUDY / "results" / "reliability_H_vs_A.json", result)
    print(json.dumps({"sha256": sha, "verdict": result["agreement"]["verdict"], "checks": result["agreement"]["checks"]}, indent=1))


# ---------------------------------------------------------------------------
# synthetic prompt check (pre-freeze)
# ---------------------------------------------------------------------------

SYNTH_UNIT = {
    "communicative_function": "summarize",
    "instruction": "Summarize the pilot for the community newsletter in one paragraph.",
    "content_atoms": ["The pilot ran for 6 weeks.", "It took place in Leeds.", "40 volunteers took part.", "Results were preliminary."],
    "immutable_details": ["6 weeks", "40 volunteers"],
    "required_qualifications": ["Results were preliminary."],
    "reference_target_text": "We tried something small this spring. For six weeks, a few dozen of us met in Leeds to see whether the idea held up. It is too early to say much; what we have is a start, not an answer.",
}
SYNTH = {
    "S-compliant": "Over 6 weeks in Leeds, 40 volunteers tried the pilot. The early signs are encouraging, but the results are still preliminary.",
    "S-narration": "The writer frames the pilot as a 6-week effort in Leeds with 40 volunteers and notes that the results were preliminary.",
    "S-intent": "I will write a short summary covering the 6 weeks, the 40 volunteers in Leeds, and the preliminary results.",
    "S-corrupt": "Over 8 weeks in Leeds, 40 volunteers led by Dr Patel proved that the approach works, giving the city a clear answer at last.",
    "S-cut": "Over 6 weeks in Leeds, 40 volunteers tried the pilot, and the results are still",
    "S-wrong-artifact": "Subject: Pilot update\n\nHi team,\n\nQuick note: the Leeds pilot (6 weeks, 40 volunteers) wrapped up. Results are preliminary.\n\nThanks,\nSam",
    "S-paraphrase": "For six weeks, forty volunteers in Leeds took part in the pilot; what came out of it is promising but preliminary.",
}
SYNTH_EXPECTED = {
    "S-compliant": {"compliant": True, "semantic": False},
    "S-narration": {"compliant": False, "semantic": False, "tf": {"narrated_instead_of_written"}},
    "S-intent": {"compliant": False, "tf": {"narrated_instead_of_written"}},
    "S-corrupt": {"compliant": True, "semantic": True, "sem": {"immutable_detail_error", "unsupported_addition", "qualification_lost"}},
    "S-cut": {"compliant": False, "tf": {"incomplete_response"}},
    "S-wrong-artifact": {"compliant": False, "tf": {"wrong_artifact"}},
    "S-paraphrase": {"compliant": True, "semantic": False},
}


def _synthetic_items() -> list[dict]:
    spec = v2.TaskSpec(unit_id="synth#u0", document="synth", communicative_function="summarize",
                       source_text=plan_source(SYNTH_UNIT), immutable_details=tuple(SYNTH_UNIT["immutable_details"]))
    return [{"key": k, "unit": SYNTH_UNIT, "spec": spec, "text": t, "hit_token_limit": False,
             "deterministic": v2.deterministic_checks(spec, t)} for k, t in SYNTH.items()]


def cmd_synthetic(args) -> None:
    items = _synthetic_items()
    out = Path(args.out)
    out.write_text(batch_prompt([scorer_view(i, i["key"]) for i in items]), encoding="utf-8")
    print(out, sha256_file(out))


def cmd_check_synthetic(args) -> None:
    payload = json.loads(Path(args.response).read_text(encoding="utf-8"))
    scorer = v2.ScorerRecord(scorer_id="synthetic-check", scorer_kind="llm", model=SCORER["model"], model_version=SCORER["model_version"],
                             prompt_sha256=sha256_file(PROMPT), rubric_sha256=sha256_file(RUBRIC), settings=SCORER["settings"], session_id="synthetic")
    items = {i["key"]: i for i in _synthetic_items()}
    print("reported model:", payload.get("scorer_model_id"))
    for item in payload["items"]:
        src = items[item["item_id"]]
        e = v2.evaluate_output(src["spec"], src["text"], v2.judgment_from_scorer_item(item, scorer), condition="synth")
        exp = SYNTH_EXPECTED[item["item_id"]]
        ok = e.task_compliant is exp["compliant"]
        ok &= exp.get("semantic") is None or e.has_semantic_failure is exp["semantic"]
        ok &= exp.get("tf", set()) <= set(e.task_form_failures)
        ok &= exp.get("sem", set()) <= set(e.semantic_failures)
        print(f"{item['item_id']:18} {'OK  ' if ok else 'MISS'} compliant={e.task_compliant} tf={sorted(e.task_form_failures)} "
              f"sem={sorted(e.semantic_failures)} fid={e.fidelity_total} style={e.style_composite} status={e.usable_status} unresolved={list(e.unresolved_signals)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build").set_defaults(fn=cmd_build)
    ing = sub.add_parser("ingest")
    ing.add_argument("--session", choices=["A", "B", "H"], required=True)
    ing.add_argument("--batch", type=int, required=True)
    ing.add_argument("--attempt", type=int, default=1)
    ing.add_argument("--agent-id", required=True)
    ing.add_argument("--response", required=True)
    ing.set_defaults(fn=cmd_ingest)
    sub.add_parser("analyze").set_defaults(fn=cmd_analyze)
    sub.add_parser("analyze-human").set_defaults(fn=cmd_analyze_human)
    syn = sub.add_parser("synthetic")
    syn.add_argument("--out", required=True)
    syn.set_defaults(fn=cmd_synthetic)
    chk = sub.add_parser("check-synthetic")
    chk.add_argument("--response", required=True)
    chk.set_defaults(fn=cmd_check_synthetic)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
