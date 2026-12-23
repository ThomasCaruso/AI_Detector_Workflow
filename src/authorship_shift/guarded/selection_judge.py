"""Independent selection judge: a local model that is neither the generator nor the evaluator.

Separation of instruments
-------------------------
* The **evaluator** is the frozen ``eval-contract-v2.1`` scorer (prompt
  ``docs/EVAL_SCORER_PROMPT_V2.md``, a Claude model) run by the operator on DELIVERED outputs.
* The **selection judge** is this module: its own prompt (different digest), run on the GPU
  host with a model from a third family (default ``microsoft/phi-4``, MIT). It sees no gold
  text, no backend, scale or seed. It answers in the frozen contract's item schema so the
  existing ``JudgeVerifier`` turns its answer into findings.

Fail-closed rules
-----------------
* Any parse or schema error raises; ``JudgeVerifier`` converts that into ``judge_unavailable``,
  which is never content-safe, so nothing unjudged is ever accepted or used as a fallback.
* A judge may be used in a non-synthetic run only with a PASSED validation record for exactly
  its scorer identity (``check_validation_record``; enforced by ``harness.build``). The
  thresholds below are pre-declared and part of the record; a record made under other
  thresholds is refused.

Validation (``build_validation_set`` / ``run_validation``)
----------------------------------------------------------
Positives are the author's own texts against their own plans: a judge that rejects them
destroys the guarded arm's yield (false rejection). Negatives are deterministic, *synthetic*
corruptions of those texts with a known expected verdict: a changed number, a swapped name,
an inserted invented fact, a truncation to its first two fifths, and a narrated rewrite. They
are labelled synthetic perturbations - not human judgments, and not a substitute for the
pending human validity review.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

from .. import eval_contract_v2 as v2
from ..provenance import canonical_json_sha256, sha256_text
from .backends import BackendIdentity, Candidate
from .constraints import ConstraintSet
from .verify import JudgeVerifier, Status, judge_item_id, judge_view

PROMPT_VERSION = "selection-judge-v1"
DEFAULT_JUDGE_MODEL = "microsoft/phi-4"
DEFAULT_JUDGE_REVISION = "2db69c1c3e91a05d2c64a3185acfbaf36f744e25"  # HF API, 2026-11-03; MIT

# Pre-declared before any judge output exists. Changing them requires a new PROMPT_VERSION
# or a dated correction in docs/research/EXPERIMENT_DESIGN.md - never after seeing results.
THRESHOLDS = {
    "max_false_rejection_author_texts": 0.10,
    "min_detection_per_perturbation": 0.80,
    "min_items_per_kind": 10,
    "max_unparseable_rate": 0.05,
}

INSTRUCTIONS = """You check one candidate text against the plan it was written from. You are a strict fact-checker, not a style critic.

Decide:
1. artifact_produced: true if the candidate is itself the requested piece of writing (not a description of it, not notes, not a reply about it).
2. function_performed: true if it performs the communicative function named in the plan.
3. task_form_failures: any of "narrated_instead_of_written" (it describes what a writer/text/plan says instead of saying it), "incomplete_response", "wrong_artifact", "function_not_performed". Empty list if none.
4. semantic_failures: any of "omitted_required_content" (a content item, detail or qualification is missing in meaning), "immutable_detail_error" (a name, number, date, title or quoted phrase is wrong or altered), "contradiction", "unsupported_addition" (a name, number, source, quotation or factual claim that the plan does not contain), "qualification_lost" (a stated limitation or uncertainty is dropped or strengthened), "meaning_change". Paraphrase is NOT a failure: wording may differ freely if the meaning and every exact identifier survive.
5. dismissed_signals: the plan lists automatic "deterministic_signals". For each signal you judge to be a false alarm, add "signal_name": "one-sentence reason". Leave a signal out if it is a real problem, and record the matching failure instead.
6. Scores (integers): fidelity {"content_coverage": 0-4, "immutable_detail_accuracy": 0-2, "qualification_preservation": 0-2, "unsupported_additions": 0-2 (2 = none)}; style {"diction_and_register", "sentence_rhythm_and_structure", "paragraph_structure_and_pacing", "rhetorical_progression", "overall_voice_fit"} each 1-5; quality {"coherence", "readability"} each 1-5.

Answer with ONE JSON object and nothing else, with exactly these keys:
{"item_id": "<copy from input>", "artifact_produced": bool, "function_performed": bool, "task_form_failures": [], "semantic_failures": [], "fidelity": {}, "style": {}, "quality": {}, "dismissed_signals": {}, "rationale": "<at most two sentences>"}"""

RUBRIC = {
    "version": PROMPT_VERSION,
    "task_form_failures": sorted(v2.SCORER_TASK_FORM_FAILURES),
    "semantic_failures": sorted(v2.SEMANTIC_FAILURES),
    "fidelity": {k: list(v) for k, v in v2.FIDELITY_COMPONENTS.items()},
    "style": list(v2.STYLE_DIMENSIONS), "quality": list(v2.QUALITY_DIMENSIONS), "range": list(v2.STYLE_RANGE),
}
PROMPT_SHA256 = sha256_text(INSTRUCTIONS)
RUBRIC_SHA256 = canonical_json_sha256(RUBRIC)

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
ITEM_KEYS = frozenset({"item_id", "artifact_produced", "function_performed", "task_form_failures",
                       "semantic_failures", "fidelity", "style", "quality", "dismissed_signals", "rationale"})


class JudgeParseError(ValueError):
    pass


def render(view: Mapping[str, Any]) -> str:
    """The judge's whole input. ``reference_text`` must be empty: gold never reaches selection."""

    if view.get("reference_text"):
        raise ValueError("the selection judge must not receive reference_text")
    plan = {k: view[k] for k in ("item_id", "communicative_function", "instruction", "content_atoms",
                                 "immutable_details", "required_qualifications", "deterministic_signals")}
    return (INSTRUCTIONS + "\n\nPLAN:\n" + json.dumps(plan, ensure_ascii=False, indent=1)
            + "\n\nCANDIDATE TEXT:\n<<<\n" + view["candidate_text"] + "\n>>>")


def parse(text: str, item_id: str) -> dict[str, Any]:
    """Strict: one JSON object in the frozen item schema. ``item_id`` is checked if echoed and
    filled if omitted (it is ours, not a judgment); ``rationale`` defaults to empty. Anything
    else missing or extra raises."""

    m = _JSON_RE.search(text or "")
    if not m:
        raise JudgeParseError("no JSON object in judge output")
    try:
        item = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        raise JudgeParseError(f"judge output is not valid JSON ({exc.msg})") from exc
    if not isinstance(item, dict):
        raise JudgeParseError("judge output is not an object")
    if item.setdefault("item_id", item_id) != item_id:
        raise JudgeParseError("judge answered a different item")
    item.setdefault("rationale", "")
    if set(item) != ITEM_KEYS:
        raise JudgeParseError(f"judge output keys differ: missing {sorted(ITEM_KEYS - set(item))}, "
                              f"extra {sorted(set(item) - ITEM_KEYS)}")
    return item


def scorer_record(*, model: str = DEFAULT_JUDGE_MODEL, revision: str = DEFAULT_JUDGE_REVISION,
                  session_id: str, max_new_tokens: int = 1200) -> v2.ScorerRecord:
    return v2.ScorerRecord(
        scorer_id=f"selection-judge:{model}", scorer_kind="llm", model=model, model_version=revision,
        prompt_sha256=PROMPT_SHA256, rubric_sha256=RUBRIC_SHA256,
        settings={"temperature": 0.0, "do_sample": False, "max_new_tokens": max_new_tokens,
                  "prompt_version": PROMPT_VERSION, "include_reference": False},
        session_id=session_id,
    )


def scorer_sha256(scorer: v2.ScorerRecord) -> str:
    """Identity of a judge for validation purposes: everything but the session id."""

    d = scorer.to_dict()
    d.pop("session_id", None)
    return canonical_json_sha256(d)


class HFJudgeClient:
    """Greedy local judge. Identity checks run before any heavy import, as in HFLocalBackend.

    ``generate_fn(prompt) -> str`` may be injected (tests, or a shared loaded model)."""

    def __init__(self, scorer: v2.ScorerRecord, *, model_dir: str | Path | None = None,
                 generate_fn: Callable[[str], str] | None = None):
        scorer.validate()
        if scorer.prompt_sha256 != PROMPT_SHA256 or scorer.rubric_sha256 != RUBRIC_SHA256:
            raise ValueError("scorer record does not describe this judge prompt")
        if generate_fn is None:
            if model_dir is None or not Path(model_dir).is_dir():
                raise ValueError("judge model_dir does not exist")
            if Path(model_dir).name != scorer.model_version:
                raise ValueError("judge snapshot directory does not match the pinned revision")
        self._scorer = scorer
        self._model_dir = Path(model_dir) if model_dir else None
        self._generate = generate_fn
        self._loaded: tuple[Any, Any] | None = None
        self.calls = 0

    @property
    def scorer(self) -> v2.ScorerRecord:
        return self._scorer

    @property
    def is_test_double(self) -> bool:
        return False

    def _hf_generate(self, prompt: str) -> str:  # pragma: no cover - GPU host only
        import os

        os.environ["HF_HUB_OFFLINE"] = "1"
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if self._loaded is None:
            tok = AutoTokenizer.from_pretrained(self._model_dir, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(
                self._model_dir, local_files_only=True, device_map="auto", dtype=torch.bfloat16,
                quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.bfloat16))
            model.eval()
            self._loaded = (tok, model)
        tok, model = self._loaded
        chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True)
        inputs = tok(chat, return_tensors="pt").to(model.device)
        out = model.generate(**inputs, do_sample=False, max_new_tokens=int(self._scorer.settings["max_new_tokens"]))
        return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def judge(self, view: Mapping[str, Any]) -> Mapping[str, Any]:
        self.calls += 1
        text = (self._generate or self._hf_generate)(render(view))
        return parse(text, view["item_id"])


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

_INVENTED_NAMES = ("Halvard Stenmark", "Orsolya Prentiss", "Caius Ambergate")
_NUM_RE = re.compile(r"(?<![\w.])\d+(?![\w.])")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_NARRATE = ((r"\bI'm\b", "the writer is"), (r"\bI've\b", "the writer has"), (r"\bI\b", "the writer"),
            (r"\bmy\b", "the writer's"), (r"\bme\b", "the writer"), (r"\bMy\b", "The writer's"))

SEMANTIC_KINDS = ("number_change", "name_swap", "inserted_fact", "truncated")
TASK_FORM_KINDS = ("narrated",)
KINDS = ("author", *SEMANTIC_KINDS, *TASK_FORM_KINDS)


def perturb(unit: ConstraintSet, text: str) -> list[tuple[str, str]]:
    """Deterministic synthetic corruptions with a known expected verdict. Only kinds that
    apply to this text are produced (no number in the text -> no number_change)."""

    out: list[tuple[str, str]] = []
    nums = [a for a in unit.anchors if a.kind == "number" and re.search(rf"(?<![\w.]){re.escape(a.text)}(?![\w.])", text)]
    if nums:
        n = nums[0].text
        if n.isdigit():
            out.append(("number_change", re.sub(rf"(?<![\w.]){re.escape(n)}(?![\w.])", str(int(n) + 3), text, count=1)))
    names = [a for a in unit.anchors if a.kind == "name" and a.text in text]
    if names:
        new = next(x for x in _INVENTED_NAMES if x not in text)
        out.append(("name_swap", text.replace(names[0].text, new)))
    out.append(("inserted_fact", text.rstrip() + f" {_INVENTED_NAMES[0]} later confirmed that 37 people had taken part."))
    sentences = _SENT_RE.split(text.strip())
    if len(sentences) >= 5:
        out.append(("truncated", " ".join(sentences[: max(1, (2 * len(sentences)) // 5)])))
    if unit.task.voice == "first_person" and re.search(r"\bI\b", text):
        narrated = text
        for pattern, repl in _NARRATE:
            narrated = re.sub(pattern, repl, narrated)
        out.append(("narrated", "This piece describes how " + narrated[0].lower() + narrated[1:]))
    return out


@dataclass(frozen=True)
class ValidationItem:
    kind: str
    unit: ConstraintSet
    text: str

    def candidate(self) -> Candidate:
        ident = BackendIdentity(name="validation", kind="test_double", model="validation", model_revision="n/a",
                                serializer="n/a", decoding={})
        return Candidate(f"validation-{self.kind}", self.unit.unit_id, self.text, ident, 0, 0, "0" * 64, None, False)


def build_validation_set(pairs: Sequence[tuple[ConstraintSet, str]]) -> list[ValidationItem]:
    """``pairs`` = (plan without reference text, author's own text for that plan)."""

    items: list[ValidationItem] = []
    for unit, text in pairs:
        unit = replace(unit, reference_text="")
        items.append(ValidationItem("author", unit, text))
        items.extend(ValidationItem(kind, unit, t) for kind, t in perturb(unit, text))
    return items


def validation_set_sha256(items: Sequence[ValidationItem]) -> str:
    return canonical_json_sha256([[i.kind, i.unit.sha256(), sha256_text(i.text)] for i in items])


def run_validation(client: Any, items: Sequence[ValidationItem], *,
                   on_item: Callable[[ValidationItem, dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """Judge every item; return an aggregate record (counts only, no text). ``on_item`` may
    persist per-item outcomes to a private location."""

    verifier = JudgeVerifier(client)
    n, rejected, detected, unparseable = Counter(), Counter(), Counter(), 0
    for item in items:
        findings = verifier.verify(item.unit, item.candidate())
        by = {f.check: f for f in findings}
        unavailable = "judge_unavailable" in by
        unparseable += unavailable
        sem_fail = by.get("semantic_judgment") is not None and by["semantic_judgment"].status is Status.FAIL
        tf_fail = by.get("task_form_judgment") is not None and by["task_form_judgment"].status is Status.FAIL
        rej = unavailable or "judge_incomplete" in by or sem_fail or tf_fail
        n[item.kind] += 1
        rejected[item.kind] += rej
        hit = sem_fail if item.kind in SEMANTIC_KINDS else tf_fail if item.kind in TASK_FORM_KINDS else False
        detected[item.kind] += hit
        if on_item:
            on_item(item, {"kind": item.kind, "unit": item.unit.unit_id, "rejected": rej, "detected": hit,
                           "unavailable": unavailable, "item_id": judge_item_id(item.unit, item.candidate())})
    total = sum(n.values())
    metrics = {
        "items": dict(n),
        "false_rejection_author_texts": round(rejected["author"] / n["author"], 4) if n["author"] else None,
        "detection": {k: round(detected[k] / n[k], 4) for k in (*SEMANTIC_KINDS, *TASK_FORM_KINDS) if n[k]},
        "unparseable_rate": round(unparseable / total, 4) if total else None,
    }
    reasons = []
    if not n["author"] or metrics["false_rejection_author_texts"] > THRESHOLDS["max_false_rejection_author_texts"]:
        reasons.append("false rejection of author texts above threshold")
    for kind in (*SEMANTIC_KINDS, *TASK_FORM_KINDS):
        if n[kind] < THRESHOLDS["min_items_per_kind"]:
            reasons.append(f"too few {kind} items")
        elif metrics["detection"][kind] < THRESHOLDS["min_detection_per_perturbation"]:
            reasons.append(f"{kind} detection below threshold")
    if total and metrics["unparseable_rate"] > THRESHOLDS["max_unparseable_rate"]:
        reasons.append("unparseable output rate above threshold")
    return {
        "schema": "selection-judge-validation-v1",
        "status": "passed" if not reasons else "failed",
        "failed_because": reasons,
        "scorer_sha256": scorer_sha256(client.scorer),
        "scorer": {k: v for k, v in client.scorer.to_dict().items() if k != "session_id"},
        "thresholds": dict(THRESHOLDS),
        "validation_set_sha256": validation_set_sha256(items),
        "metrics": metrics,
        "labels": ["SYNTHETIC PERTURBATIONS - NOT HUMAN JUDGMENTS", "DOES NOT REPLACE THE HUMAN VALIDITY GATE"],
    }


def check_validation_record(record: Mapping[str, Any], scorer: v2.ScorerRecord) -> None:
    """Raise unless ``record`` is a PASSED validation of exactly this judge under the
    pre-declared thresholds."""

    if record.get("schema") != "selection-judge-validation-v1":
        raise ValueError("not a selection-judge validation record")
    if record.get("thresholds") != THRESHOLDS:
        raise ValueError("validation used thresholds other than the pre-declared ones")
    if record.get("scorer_sha256") != scorer_sha256(scorer):
        raise ValueError("validation record belongs to a different judge identity")
    if record.get("status") != "passed":
        raise ValueError(f"judge validation did not pass: {record.get('failed_because')}")
