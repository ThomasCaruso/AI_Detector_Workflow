"""guarded-train-v1 construction. Synthetic rows only; each reproduces a defect class found in
the private Experiment D audit (docs/research/TRAINING_DATA_QUALITY.md)."""

import copy

import pytest

from authorship_shift.guarded.dataspec import (ADMIT, EXCLUDE, REPAIR, convert_legacy_row, infer_voice,
                                               length_band, number_supported, summarize_audits,
                                               target_identifiers)


def legacy(target, *, atoms=None, details=None, quals=None, function="reflect"):
    return {
        "id": "synthetic#u0", "instruction": "Write the specified reflection from the semantic plan.",
        "content_atoms": atoms or ["The writer recalls the first week of the garden project.",
                                   "Planting was harder than expected."],
        "immutable_details": details if details is not None else ["the garden is in Hartwell",
                                                                  "the mentor is Ada Reyes"],
        "required_qualifications": quals or ["the outcome is still uncertain"],
        "metadata": {"communicative_function": function}, "provenance": {"source_id": "synthetic"},
        "target_text": target,
    }


CLEAN = ("In my first week at the Hartwell garden, Ada Reyes showed me how to plant. "
         "It was harder than I expected, and I am still not sure how it will turn out.")


def test_a_clean_row_is_admitted_with_explicit_length_voice_and_artifact():
    rec = convert_legacy_row(legacy(CLEAN))
    assert rec["audit"]["decision"] == ADMIT and rec["schema"] == "guarded-train-v1"
    task = rec["unit"]["task"]
    assert task["voice"] == "first_person" and task["artifact"] == "reflection"
    assert task["min_words"] <= len(CLEAN.split()) <= task["max_words"]
    assert {a["text"] for a in rec["unit"]["anchors"]} == {"Hartwell", "Ada Reyes"}


def test_propositional_details_are_satisfied_by_their_identifiers_not_their_wording():
    # "the mentor is Ada Reyes" never appears verbatim; the anchor does. That is not corruption.
    assert "the mentor is Ada Reyes" not in CLEAN
    assert convert_legacy_row(legacy(CLEAN))["audit"]["anchors_missing_in_target"] == []


def test_a_plan_anchor_missing_from_the_target_excludes_the_row():
    rec = convert_legacy_row(legacy(CLEAN.replace("Ada Reyes", "my mentor")))
    assert rec["audit"]["decision"] == EXCLUDE
    assert rec["audit"]["anchors_missing_in_target"] == ["Ada Reyes"]


def test_a_cut_off_target_is_excluded():
    rec = convert_legacy_row(legacy(CLEAN.rstrip(".") + " and then the"))
    assert rec["audit"]["decision"] == EXCLUDE and "target is cut off" in rec["audit"]["reasons"]


def test_identifiers_the_plan_never_supplies_need_plan_repair():
    target = CLEAN + " Our lecturer, Professor Lund, visited on 14 April."
    rec = convert_legacy_row(legacy(target))
    assert rec["audit"]["decision"] == REPAIR
    assert set(rec["audit"]["unplanned_identifiers"]) >= {"Professor Lund", "14"}


@pytest.mark.parametrize("plan_phrase, target_phrase", [
    ("the first day was busy", "Day 1"),
    ("five activities are ranked", "my top 5"),
    ("the map is Halloran's map", "Halloran’s map"),
])
def test_paraphrased_numbers_and_possessives_are_not_reported_as_additions(plan_phrase, target_phrase):
    target = CLEAN + f" I thought about {target_phrase} again."
    rec = convert_legacy_row(legacy(target, details=["the garden is in Hartwell", "the mentor is Ada Reyes",
                                                     plan_phrase]))
    assert rec["audit"]["unplanned_identifiers"] == []


def test_sentence_initial_capitals_are_not_names():
    ids = dict(target_identifiers("It rained. This mattered. These shadows stayed. Im not sure."))
    assert ids == {}
    assert ("Ilse Varga", "name") in target_identifiers("It began with Ilse Varga and Tomas Brenner.")


def test_pointer_atoms_are_flagged_for_repair():
    atoms = ["Each parent's work is named.", "Planting was harder than expected."]
    rec = convert_legacy_row(legacy(CLEAN, atoms=atoms))
    assert rec["audit"]["decision"] == REPAIR and rec["audit"]["pointer_atoms"] == ["C1"]
    described = ["Language is described as a marker of belonging.", "Planting was harder than expected."]
    assert convert_legacy_row(legacy(CLEAN, atoms=described))["audit"]["pointer_atoms"] == []


def test_number_support_rules():
    assert number_supported("3", "the third day")
    assert number_supported("40", "forty volunteers")
    assert not number_supported("2", "these past weeks")


def test_length_band_and_voice():
    assert length_band(100) == (75, 125)
    assert infer_voice("The study found an effect. It was small.") == "any"


def test_conversion_never_mutates_the_legacy_row_and_summary_has_no_text():
    row = legacy(CLEAN + " Professor Lund agreed.")
    before = copy.deepcopy(row)
    rec = convert_legacy_row(row)
    assert row == before
    summary = summarize_audits([rec, convert_legacy_row(legacy(CLEAN))])
    assert summary["decisions"] == {ADMIT: 1, REPAIR: 1, EXCLUDE: 0}
    assert "Lund" not in str(summary) and "Hartwell" not in str(summary)
