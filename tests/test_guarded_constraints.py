import pytest

from authorship_shift import plan_serialization as ps
from authorship_shift.guarded.constraints import (Claim, ConstraintError, ConstraintSet, SurfaceAnchor,
                                                  extract_anchors, from_plan, number_words)
from authorship_shift.guarded.prompting import SERIALIZER_V3, render_prompt

from guarded_fixtures import pilot_unit, reflection_unit


def test_number_words():
    assert number_words(17) == ("seventeen",)
    assert number_words(46) == ("forty-six", "forty six")
    assert number_words(40) == ("forty",)
    assert number_words(100) == ()


def test_extraction_takes_numbers_quotes_and_names_but_not_grammatical_capitals():
    anchors = extract_anchors([
        "the study had 46 pairs in a 10-minute session",
        'the source phrase is "keeping the lamps lit"',
        "the author is Nunez",
        "The prior studies are Halloran & Voss",
        "First harm alleged: constrained growth",
    ])
    texts = {a.text: a for a in anchors}
    assert texts["46"].variants == ("forty-six", "forty six")
    assert "10" in texts
    assert texts["keeping the lamps lit"].kind == "quote"
    assert "Nunez" in texts
    assert "Halloran & Voss" in texts
    assert "First" not in texts and "The" not in texts
    assert all(a.origin == "extracted" for a in anchors)


def test_extraction_deduplicates_case_insensitively():
    anchors = extract_anchors(["Leeds pilot", "a pilot in Leeds"])
    assert [a.text for a in anchors] == ["Leeds"]


def test_from_plan_keeps_every_plan_item_as_a_required_claim():
    u = pilot_unit()
    kinds = [c.kind for c in u.claims]
    assert kinds.count("content") == 3 and kinds.count("detail") == 2 and kinds.count("qualification") == 1
    assert all(c.required for c in u.claims)
    assert {a.text for a in u.anchors} == {"6", "40"}
    assert u.anchor_review == "unreviewed"


def test_annotated_anchors_override_extraction_and_keep_review_state():
    u = from_plan(unit_id="u", document="d", instruction="Write.", communicative_function="argue",
                  content_atoms=["a", "b"], immutable_details=["the year is 1999"],
                  anchors=[SurfaceAnchor("X1", "1999", "number")], anchor_review="reviewed")
    assert [a.anchor_id for a in u.anchors] == ["X1"] and u.anchor_review == "reviewed"


def test_round_trip_and_hash_stability():
    u = pilot_unit()
    again = ConstraintSet.from_dict(u.to_dict())
    assert again == u and again.sha256() == u.sha256()
    assert pilot_unit(unit_id="other").sha256() != u.sha256()


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.update(extra=1), "unknown"),
    (lambda d: d["task"].update(voice="royal_we"), "voice"),
    (lambda d: d["task"].update(min_words=50, max_words=10), "min_words"),
    (lambda d: d["task"].update(max_words=0), "positive"),
    (lambda d: d["claims"].append(dict(d["claims"][0])), "duplicate"),
    (lambda d: d["anchors"][0].update(kind="vibe"), "kind"),
    (lambda d: d["anchors"][0].update(variants=[""]), "empty variant"),
    (lambda d: d.update(anchor_review="maybe"), "anchor_review"),
    (lambda d: d.update(schema_version="v0"), "schema"),
    (lambda d: d.pop("task"), "malformed"),
])
def test_malformed_constraint_sets_are_rejected(mutate, message):
    d = pilot_unit().to_dict()
    mutate(d)
    with pytest.raises(ConstraintError, match=message):
        ConstraintSet.from_dict(d)


def test_a_unit_without_required_claims_is_rejected():
    u = pilot_unit()
    bad = ConstraintSet(**{**u.__dict__, "claims": tuple(Claim(c.claim_id, c.text, c.kind, False) for c in u.claims)})
    with pytest.raises(ConstraintError, match="no required claim"):
        bad.validate()


def test_task_spec_reuses_the_contract_view():
    spec = pilot_unit().to_task_spec()
    assert spec.immutable_details == ("6", "40")
    assert "Leeds" in spec.source_text


# --- prompting -------------------------------------------------------------------------------

def test_v1_and_v2_prompts_are_byte_identical_to_plan_serialization():
    u = pilot_unit()
    fields = dict(instruction=u.task.instruction, content_atoms=[c.text for c in u.claims if c.kind == "content"],
                  immutable_details=[c.text for c in u.claims if c.kind == "detail"],
                  required_qualifications=[c.text for c in u.claims if c.kind == "qualification"])
    assert render_prompt(u, ps.SERIALIZER_V1) == ps.render_v1(**fields)
    assert render_prompt(u, ps.SERIALIZER_V2) == ps.render_v2(**fields, communicative_function="summarize")


def test_v3_names_artifact_voice_and_anchors_and_forbids_meta_description():
    p = render_prompt(reflection_unit(), SERIALIZER_V3)
    assert "Write the reflection itself, in the first person" in p
    assert "never describe the notes, the plan, 'the writer'" in p
    assert "EXACT IDENTIFIERS" in p and "- Friday" in p
    assert p.endswith("Output only the reflection.")


def test_v3_omits_empty_sections():
    u = from_plan(unit_id="u", document="d", instruction="Write.", communicative_function="argue",
                  content_atoms=["a", "b"])
    p = render_prompt(u, SERIALIZER_V3)
    assert "EXACT IDENTIFIERS" not in p and "QUALIFICATIONS" not in p


def test_unknown_serializer_raises():
    with pytest.raises(ValueError, match="unknown serializer"):
        render_prompt(pilot_unit(), "semantic-plan-v9")
