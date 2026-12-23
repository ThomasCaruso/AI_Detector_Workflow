"""Fresh-document intake: exposed documents refused, leakage checked, plans human-authored."""

from __future__ import annotations

import json

import pytest

from authorship_shift.guarded.fresh_intake import (Intake, IntakeError, build_denylist, overlap, ngrams,
                                                   skeleton, to_constraint_set)

OLD = ("The committee met on a wet Tuesday in March and argued for most of the afternoon about whether "
       "the library should stay open on Sundays, and in the end nobody changed their mind about anything at all "
       "despite the long and careful discussion of the costs and the staffing and the heating bills.")


def fresh_text(seed: str, words: int = 80) -> str:
    vocab = ["river", "lantern", "orchard", "copper", "meadow", "violin", "harbor", "pepper", "glacier", "saddle",
             "thimble", "compass", "marble", "falcon", "garnet", "willow", "beacon", "cobalt", "juniper", "quarry"]
    h = sum(ord(c) for c in seed)
    return " ".join(vocab[(h * (i + 7) + i * i) % len(vocab)] + ("." if i % 9 == 8 else "") for i in range(words)) + "."


ATTEST = {"written_by_the_author": True, "never_shared_with_any_model": True,
          "not_used_in_any_prior_experiment": True, "may_be_used_for_this_experiment": True,
          "attested_by": "the author", "attested_on": "2026-11-10"}


@pytest.fixture
def intake(tmp_path):
    return Intake(tmp_path / "intake", build_denylist(["old_essay"], [OLD]), [OLD])


def put(tmp_path, name, text):
    p = tmp_path / f"{name}.src.txt"
    p.write_text(text, encoding="utf-8")
    return p


def complete_plan(doc, k=0):
    p = skeleton(doc, k)
    p.update(status="complete", authored_by="the author")
    p["task"].update(instruction="Write a short reflection on the trip.", communicative_function="reflect",
                     voice="first_person", min_words=60, max_words=120)
    p["facts"] = [{"text": "we left on 4 May with Ines Varga",
                   "anchors": [{"text": "4 May", "kind": "number", "variants": ["May 4"]},
                               {"text": "Ines Varga", "kind": "name", "variants": []}]}]
    p["claims"] = {"content": ["The trip was longer than planned."], "qualifications": ["it may not happen again"]}
    p["style"] = {"profile": "author-v1", "notes": "plain, short sentences"}
    return p


def test_exposed_documents_are_refused_by_id_and_by_text(intake, tmp_path):
    with pytest.raises(IntakeError, match="never fresh"):
        intake.register("old_essay", put(tmp_path, "a", fresh_text("a")), ATTEST)
    with pytest.raises(IntakeError, match="never fresh"):
        # same text, different whitespace and file bytes
        intake.register("renamed", put(tmp_path, "b", OLD.replace(" the ", "  the ") + "\n"), ATTEST)


@pytest.mark.parametrize("change, match", [
    ({"never_shared_with_any_model": False}, "attestation incomplete"),
    ({"attested_by": " "}, "attested_by"),
    ({"attested_on": "soon"}, "YYYY-MM-DD"),
])
def test_attestation_must_be_complete(intake, tmp_path, change, match):
    with pytest.raises(IntakeError, match=match):
        intake.register("new1", put(tmp_path, "n", fresh_text("n")), {**ATTEST, **change})


def test_registration_rejects_duplicates_and_short_or_unsafe_documents(intake, tmp_path):
    intake.register("new1", put(tmp_path, "n", fresh_text("n")), ATTEST)
    with pytest.raises(IntakeError, match="already registered"):
        intake.register("new1", put(tmp_path, "m", fresh_text("m")), ATTEST)
    with pytest.raises(IntakeError, match="another id"):
        intake.register("new2", put(tmp_path, "n2", fresh_text("n")), ATTEST)
    with pytest.raises(IntakeError, match="too short"):
        intake.register("new3", put(tmp_path, "s", "Too short."), ATTEST)
    with pytest.raises(IntakeError, match="identifier"):
        intake.register("bad id", put(tmp_path, "x", fresh_text("x")), ATTEST)


def test_leakage_flags_overlap_with_earlier_texts_and_between_fresh_ones(intake, tmp_path):
    intake.register("clean", put(tmp_path, "c", fresh_text("clean")), ATTEST)
    intake.register("leaky", put(tmp_path, "l", OLD + " " + fresh_text("other", 30)), ATTEST)
    report = intake.check_leakage()
    assert report["documents"]["clean"]["ok"] and not report["documents"]["leaky"]["ok"]
    assert report["documents"]["leaky"]["overlap_with_earlier"] > 0.05 and not report["ok"]


def test_near_duplicate_fresh_documents_are_flagged(intake, tmp_path):
    base = fresh_text("twin", 120)
    intake.register("twin_a", put(tmp_path, "a", base), ATTEST)
    intake.register("twin_b", put(tmp_path, "b", base + " One more closing line for the copy."), ATTEST)
    report = intake.check_leakage()
    assert report["near_duplicate_pairs"] and not report["ok"]


def test_splits_are_deterministic_document_level_and_default_to_test(intake, tmp_path):
    for i in range(12):
        intake.register(f"d{i}", put(tmp_path, f"d{i}", fresh_text(f"doc{i}") + f" Marker {i}."), ATTEST)
    assert set(intake.assign_splits(salt="F1").values()) == {"test"}
    a = intake.assign_splits(salt="F1", fractions={"validation": 0.5, "test": 0.5})
    b = intake.assign_splits(salt="F1", fractions={"validation": 0.5, "test": 0.5})
    assert a == b and set(a.values()) <= {"validation", "test"}
    with pytest.raises(IntakeError, match="sum to 1"):
        intake.assign_splits(salt="F1", fractions={"test": 0.7})


def test_four_layer_plan_maps_to_constraints_and_keeps_style_soft():
    u = to_constraint_set(complete_plan("trip"))
    assert u.unit_id == "trip#u0" and u.anchor_review == "reviewed" and u.reference_text == ""
    assert {a.text for a in u.anchors} == {"4 May", "Ines Varga"}
    assert {c.kind for c in u.claims} == {"content", "detail", "qualification"}
    assert u.style_profile == "author-v1" and "plain, short" not in json.dumps(u.to_dict())
    assert u.task.voice == "first_person" and u.task.max_words == 120


@pytest.mark.parametrize("mutate, match", [
    (lambda p: p.update(status="draft"), "not 'complete'"),
    (lambda p: p.update(authored_by=None), "authored_by"),
    (lambda p: p["facts"][0]["anchors"].append({"text": "June", "kind": "number"}), "does not occur"),
    (lambda p: p["claims"].update(content=[]), "content claim"),
    (lambda p: p["task"].update(instruction=""), "instruction"),
    (lambda p: p.update(unit_id="other#u0"), "unit id"),
    (lambda p: p["facts"][0]["anchors"][0].update(kind="color"), "anchor kind"),
])
def test_incomplete_plans_are_refused(mutate, match):
    p = complete_plan("trip")
    mutate(p)
    with pytest.raises(IntakeError, match=match):
        to_constraint_set(p)


def test_skeletons_are_empty_and_never_regenerated(intake, tmp_path):
    intake.register("trip", put(tmp_path, "t", fresh_text("trip")), ATTEST)
    path = intake.write_skeleton("trip")
    plan = json.loads(path.read_text(encoding="utf-8"))[0]
    assert plan["status"] == "draft" and plan["claims"]["content"] == [""] and plan["authored_by"] is None
    with pytest.raises(IntakeError, match="never regenerated"):
        intake.write_skeleton("trip")


def test_freeze_writes_units_without_reference_and_then_locks(intake, tmp_path):
    intake.register("trip", put(tmp_path, "t", fresh_text("trip")), ATTEST)
    with pytest.raises(IntakeError, match="splits"):
        intake.freeze()
    intake.assign_splits(salt="F1")
    with pytest.raises(IntakeError, match="no plan"):
        intake.freeze()
    path = intake.write_skeleton("trip")
    with pytest.raises(IntakeError, match="not 'complete'"):
        intake.freeze()
    path.write_text(json.dumps([complete_plan("trip")]), encoding="utf-8")
    result = intake.freeze()
    assert result == {"documents": 1, "test_units": 1, "manifest_sha256": result["manifest_sha256"]}
    frozen = intake.root / "frozen"
    unit = json.loads((frozen / "units.test.jsonl").read_text(encoding="utf-8"))
    assert unit["reference_text"] == ""
    manifest = json.loads((frozen / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "frozen" and manifest["documents"][0]["split"] == "test"
    with pytest.raises(IntakeError, match="frozen"):
        intake.register("late", put(tmp_path, "late", fresh_text("late")), ATTEST)
    with pytest.raises(IntakeError, match="already frozen"):
        intake.freeze()


def test_a_text_edited_after_registration_is_detected(intake, tmp_path):
    intake.register("trip", put(tmp_path, "t", fresh_text("trip")), ATTEST)
    (intake.root / "documents" / "trip.txt").write_text(fresh_text("other"), encoding="utf-8")
    with pytest.raises(IntakeError, match="changed after registration"):
        intake.check_leakage()


def test_ngram_overlap_helper():
    assert overlap(OLD, ngrams(OLD)) == 1.0 and overlap(fresh_text("x"), ngrams(OLD)) == 0.0
