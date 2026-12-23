"""Prompt rendering for constraint sets.

v1 and v2 are delegated to :mod:`authorship_shift.plan_serialization` unchanged, so a
guarded run under v1 sends byte-identical prompts to Experiments B-D and the scale sweep.

``guarded-v3-task-explicit`` is new. It targets two recorded causes of failure:

* The plans are written as shorthand *about* the piece ("First harm alleged: ...",
  "Three bases of labelling are named."). The base model mirrors that register and narrates
  ("The writer argues ..."), and scorers repeatedly flagged plan phrasing leaking into
  outputs. v3 names the artifact and the voice, says the notes are shorthand, and forbids
  describing the plan or "the writer".
* Exact identifiers were mixed into propositional "immutable details". v3 lists the
  extracted anchors separately as strings to reproduce exactly, and keeps the propositions
  as meaning to preserve in the writer's own words.

v3 is a hypothesis about prompt serialization (hypothesis E), not a validated fix. Whether
it helps is an empirical question for the experiment plan.
"""

from __future__ import annotations

from .. import plan_serialization as ps
from .constraints import ConstraintSet

SERIALIZER_V3 = "guarded-v3-task-explicit"
SERIALIZERS = (ps.SERIALIZER_V1, ps.SERIALIZER_V2, SERIALIZER_V3)

_VOICE_TEXT = {
    "first_person": "in the first person, as the writer",
    "second_person": "addressed directly to the reader",
    "third_person": "in the third person",
    "any": "in the writer's own voice",
}


def _fields(c: ConstraintSet) -> dict[str, list[str]]:
    return {
        "content_atoms": [x.text for x in c.claims if x.kind == "content"],
        "immutable_details": [x.text for x in c.claims if x.kind == "detail"],
        "required_qualifications": [x.text for x in c.claims if x.kind == "qualification"],
    }


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def render_v3(c: ConstraintSet) -> str:
    f = _fields(c)
    artifact = c.task.artifact or "piece"
    sections = [
        f"Write the {artifact} described below. Write the {artifact} itself, {_VOICE_TEXT[c.task.voice]}.",
        f"Task:\n{c.task.instruction}",
        f"Communicative function: {c.task.communicative_function}",
        "The notes below are shorthand descriptions of what the text must say. Express their "
        "meaning in natural prose; do not copy their phrasing, and never describe the notes, the "
        "plan, 'the writer' or 'the piece'.",
    ]
    if c.anchors:
        sections.append("EXACT IDENTIFIERS - reproduce each exactly as written:\n"
                        + _bullets([a.text for a in c.anchors]))
    if f["required_qualifications"]:
        sections.append("QUALIFICATIONS THAT MUST SURVIVE (in meaning):\n" + _bullets(f["required_qualifications"]))
    if f["immutable_details"]:
        sections.append("FACTS THAT MUST STAY ACCURATE:\n" + _bullets(f["immutable_details"]))
    sections.append("CONTENT TO EXPRESS:\n" + _bullets(f["content_atoms"]))
    bounds = []
    if c.task.min_words or c.task.max_words:
        bounds.append(f"Length: {c.task.min_words or 'any'}-{c.task.max_words or 'any'} words.")
    if not c.task.allow_lists:
        bounds.append("Use paragraphs, not lists.")
    if not c.task.allow_headings:
        bounds.append("Do not use headings.")
    sections.extend(bounds)
    sections.append(
        "Do not add names, numbers, dates, sources, quotations or examples that the notes do not "
        f"contain. Output only the {artifact}."
    )
    return "\n\n".join(sections)


def render_prompt(c: ConstraintSet, serializer: str) -> str:
    """Render by explicit version. Unknown versions raise rather than default."""

    if serializer == SERIALIZER_V3:
        return render_v3(c)
    if serializer in (ps.SERIALIZER_V1, ps.SERIALIZER_V2):
        return ps.render(serializer, instruction=c.task.instruction,
                         communicative_function=c.task.communicative_function, **_fields(c))
    raise ValueError(f"unknown serializer {serializer!r}; known: {SERIALIZERS}")
