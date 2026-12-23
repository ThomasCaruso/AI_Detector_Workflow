"""Synthetic fixtures for the guarded pipeline. No corpus text; every string is invented.

Each candidate reproduces a failure mode recorded in Experiments B-D, the scale sweep or the
reliability study. The oracle judge is a TEST DOUBLE that returns the ground-truth label of
each fixture text, so tests exercise the pipeline's logic - never a model's quality.
"""

from __future__ import annotations

from authorship_shift import eval_contract_v2 as v2
from authorship_shift.guarded.backends import BackendIdentity, ScriptedBackend
from authorship_shift.guarded.constraints import from_plan
from authorship_shift.guarded.prompting import SERIALIZER_V3
from authorship_shift.guarded.verify import ScriptedJudge

HEX = "c" * 64
DECODING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0,
            "max_new_tokens": 768, "do_sample": True, "enable_thinking": False}
LOAD = {"quantization": "nf4", "compute_dtype": "bfloat16"}
REVISION = "b968826d" + "0" * 32  # synthetic 40-hex revision


def pilot_unit(unit_id="pilot#u0", document="pilot"):
    return from_plan(
        unit_id=unit_id, document=document,
        instruction="Summarize the pilot for the staff newsletter.",
        communicative_function="summarize",
        content_atoms=["The pilot ran in Leeds.", "Volunteers took part in the pilot.",
                       "Results were preliminary."],
        immutable_details=["the pilot lasted 6 weeks", "40 volunteers took part"],
        required_qualifications=["the results are preliminary"],
        reference_text="We ran a small trial. It went well, mostly.",
        artifact="newsletter summary", voice="any",
    )


def reflection_unit():
    """Long, meta-phrased atoms - the shape that invites plan echo and narration."""

    return from_plan(
        unit_id="journal#u0", document="journal",
        instruction="Write a short first-person reflection on the group project.",
        communicative_function="reflect",
        content_atoms=["The project deadline was moved forward without any warning to the team members",
                       "The writer learned to divide tasks early."],
        immutable_details=["the deadline moved to Friday"],
        required_qualifications=["the lesson is tentative"],
        artifact="reflection", voice="first_person",
    )


# --- candidate texts, each a recorded failure mode -------------------------------------------

GOOD = "Over six weeks in Leeds, 40 volunteers tried the pilot. The results are encouraging but still preliminary."
GOOD_PLAIN = "In Leeds, 40 volunteers tested the pilot for 6 weeks. The results are preliminary."
NARRATED = ("The writer frames the pilot as a 6-week effort in Leeds with 40 volunteers and notes "
            "the results were preliminary.")
CHANGED_DETAIL = "Over 8 weeks in Leeds, 40 volunteers tried the pilot. The results were encouraging but preliminary."
INVENTED_NAME = "Over 6 weeks in Leeds, Dr Patel led 40 volunteers through the pilot. The results are preliminary."
LOST_QUALIFICATION = "Over 6 weeks in Leeds, 40 volunteers proved that the approach works."
TRUNCATED = "Over 6 weeks in Leeds, 40 volunteers tried the pilot, and the results are still"

ORACLE = {
    #                 task-form failures                          semantic failures            style
    GOOD:               ([],                                          [],                          4),
    GOOD_PLAIN:         ([],                                          [],                          3),
    NARRATED:           (["narrated_instead_of_written", "function_not_performed"], [],          1),
    CHANGED_DETAIL:     ([],                                          ["immutable_detail_error"],  5),
    INVENTED_NAME:      ([],                                          ["unsupported_addition"],    5),
    LOST_QUALIFICATION: ([],                                          ["qualification_lost"],      5),
    TRUNCATED:          (["incomplete_response"],                     [],                          3),
}


def identity(name, *, scale=None, serializer=SERIALIZER_V3, kind="test_double"):
    return BackendIdentity(name=name, kind=kind, model="Qwen/Qwen3-8B", model_revision="b968826d",
                           serializer=serializer, decoding=DECODING,
                           adapter_sha256=HEX if scale is not None else None, adapter_scale=scale)


def backend(name, texts_by_unit, *, scale=None, hit=None):
    return ScriptedBackend(identity(name, scale=scale), texts_by_unit, hit_token_limit=hit)


def scorer(prompt_sha="d" * 64, session="oracle"):
    return v2.ScorerRecord(scorer_id="oracle", scorer_kind="llm", model="test-double", model_version="0",
                           prompt_sha256=prompt_sha, rubric_sha256="e" * 64,
                           settings={"temperature": 0.0}, session_id=session)


def oracle_item(view):
    tf, sem, style = ORACLE[view["candidate_text"]]
    raised = set(tf) | set(sem)
    dismissed = {s: "oracle: not a failure" for s in view["deterministic_signals"]
                 if not (v2.SIGNAL_CONFIRMED_BY[s] & raised)}
    return {
        "item_id": view["item_id"],
        "artifact_produced": True,
        "function_performed": "function_not_performed" not in tf,
        "task_form_failures": [f for f in tf if f in v2.SCORER_TASK_FORM_FAILURES],
        "semantic_failures": sem,
        "fidelity": {"content_coverage": 4, "immutable_detail_accuracy": 0 if sem else 2,
                     "qualification_preservation": 2, "unsupported_additions": 2},
        "style": {d: style for d in v2.STYLE_DIMENSIONS},
        "quality": {d: 4 for d in v2.QUALITY_DIMENSIONS},
        "dismissed_signals": dismissed,
        "rationale": "oracle",
    }


def oracle_judge(prompt_sha="d" * 64):
    return ScriptedJudge(scorer(prompt_sha), oracle_item)
