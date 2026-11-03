"""Tests for the post-hoc ARR entry point. No torch, no model, no training.

These exercise plan compilation and the guard conditions on the two torch modes.
The guards must fail closed on genuinely absent externals -- an unfrozen protocol,
a missing Gate F report, a missing replay manifest -- and must never be a blanket
placeholder that refuses regardless of inputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "research" / "lora"))

import train_posthoc_arr_qlora as entry  # noqa: E402

from authorship_shift.arr_executor import (  # noqa: E402
    FROZEN_MAX_GRAD_NORM,
    PROTOCOL_BOUND_ACCUMULATION_NORMALIZATION,
    AccumulationNormalization,
)
from authorship_shift.arr_training import N_PERSONAL_UPDATES  # noqa: E402


def varying_vector(n: int = N_PERSONAL_UPDATES) -> list[int]:
    return [560 + ((i * 7) % 23) for i in range(n)]


# --- plan compilation ------------------------------------------------------

def test_compile_plan_preserves_the_measured_vector():
    vec = varying_vector()
    compiled = entry.compile_plan(vec, sum(vec))
    assert compiled["personal_token_vector"] == vec
    assert len(set(compiled["personal_token_vector"])) > 1


def test_compile_plan_lands_in_the_rho_band_and_ends_on_a_personal_update():
    vec = varying_vector()
    compiled = entry.compile_plan(vec, sum(vec))
    assert compiled["verification"]["in_band"] is True
    assert compiled["timeline"][-1].step_type == "PERSONAL"
    assert compiled["timeline"][-1].personal_update == N_PERSONAL_UPDATES


def test_compile_plan_uses_the_vector_for_per_update_token_counts():
    vec = varying_vector()
    compiled = entry.compile_plan(vec, sum(vec))
    personal = [r for r in compiled["timeline"] if r.step_type == "PERSONAL"]
    cumulative = 0
    for row, expected in zip(personal, vec):
        cumulative += expected
        assert row.cum_personal_scored_tokens == cumulative


def test_compile_plan_rejects_a_floor_divided_vector():
    total = 34_000
    fabricated = [total // N_PERSONAL_UPDATES] * N_PERSONAL_UPDATES
    with pytest.raises(ValueError, match="consumption total"):
        entry.compile_plan(fabricated, total)


def test_compile_plan_rejects_a_short_vector():
    vec = varying_vector(59)
    with pytest.raises(ValueError, match="60"):
        entry.compile_plan(vec, sum(vec))


def test_compile_plan_rejects_a_mismatched_consumption_total():
    vec = varying_vector()
    with pytest.raises(ValueError, match="consumption total"):
        entry.compile_plan(vec, sum(vec) + 1)


# --- vector loading --------------------------------------------------------

def test_vector_file_roundtrips(tmp_path):
    vec = varying_vector()
    p = tmp_path / "vec.json"
    p.write_text(json.dumps({"personal_token_vector": vec,
                             "consumption_total": sum(vec)}), encoding="utf-8")
    loaded, total = entry._load_vector(p)
    assert loaded == vec and total == sum(vec)


def test_missing_vector_file_fails_closed(tmp_path):
    with pytest.raises(entry.ArrPreconditionError, match="not found"):
        entry._load_vector(tmp_path / "absent.json")


def test_absent_vector_argument_fails_closed():
    with pytest.raises(entry.ArrPreconditionError, match="required"):
        entry._load_vector(None)


# --- execute guards --------------------------------------------------------

def _args(**over):
    base = dict(beta=0.01, rho=1.0, personal_token_vector=None,
                personal_token_vector_sha256=None, replay_manifest=None,
                replay_manifest_sha256=None, artifact_dir=None, gate_f=False,
                gate_f_report=None, gate_f_report_sha256=None,
                vanilla_evidence=None, vanilla_evidence_sha256=None,
                arr_evidence=None, arr_evidence_sha256=None, gate_f_role=None,
                protocol_file=None, protocol_frozen_sha256=None, execute=True)
    base.update(over)
    return argparse.Namespace(**base)


def _sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _passing_gate_f_report():
    from authorship_shift.arr_gatef import GATE_F_REPORT_CHECKS
    report = {k: True for k in GATE_F_REPORT_CHECKS}
    report["all_pass"] = True
    return report


def _failing_gate_f_report():
    from authorship_shift.arr_gatef import GATE_F_REPORT_CHECKS
    report = {k: True for k in GATE_F_REPORT_CHECKS}
    report["trace_elementwise_identical"] = False
    report["all_pass"] = False
    return report


def _protocol(tmp_path):
    p = tmp_path / "protocol.json"
    p.write_text(json.dumps({"frozen": True}), encoding="utf-8")
    return p, _sha(p)


def test_execute_refuses_without_a_protocol_file_and_digest():
    with pytest.raises(entry.ArrPreconditionError, match="protocol-file"):
        entry.execute({}, {}, [], Path("d.jsonl"), _args())


def test_execute_refuses_a_bare_digest_string_with_no_file():
    with pytest.raises(entry.ArrPreconditionError, match="protocol-file"):
        entry.execute({}, {}, [], Path("d.jsonl"),
                      _args(protocol_frozen_sha256="ab" * 32))


def test_execute_detects_a_tampered_protocol(tmp_path):
    p, digest = _protocol(tmp_path)
    p.write_text(json.dumps({"frozen": False}), encoding="utf-8")
    with pytest.raises(ValueError, match="digest mismatch"):
        entry.execute({}, {}, [], Path("d.jsonl"),
                      _args(protocol_file=p, protocol_frozen_sha256=digest))


def test_execute_refuses_without_a_gate_f_report(tmp_path):
    p, digest = _protocol(tmp_path)
    with pytest.raises(entry.ArrPreconditionError, match="gate-f-report"):
        entry.execute({}, {}, [], Path("d.jsonl"),
                      _args(protocol_file=p, protocol_frozen_sha256=digest))


def test_execute_refuses_an_unauthenticated_gate_f_report(tmp_path):
    p, digest = _protocol(tmp_path)
    report = tmp_path / "gate_f.json"
    report.write_text(json.dumps(_passing_gate_f_report()), encoding="utf-8")
    with pytest.raises(entry.ArrPreconditionError, match="gate-f-report-sha256"):
        entry.execute({}, {}, [], Path("d.jsonl"),
                      _args(protocol_file=p, protocol_frozen_sha256=digest,
                            gate_f_report=report))


def test_execute_refuses_an_arbitrary_all_pass_claim(tmp_path):
    """all_pass=true with no mandatory checks must not be accepted."""

    p, digest = _protocol(tmp_path)
    report = tmp_path / "gate_f.json"
    report.write_text(json.dumps({"all_pass": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing mandatory"):
        entry.execute({}, {}, [], Path("d.jsonl"),
                      _args(protocol_file=p, protocol_frozen_sha256=digest,
                            gate_f_report=report, gate_f_report_sha256=_sha(report)))


def test_execute_refuses_when_gate_f_did_not_pass(tmp_path):
    p, digest = _protocol(tmp_path)
    report = tmp_path / "gate_f.json"
    report.write_text(json.dumps(_failing_gate_f_report()), encoding="utf-8")
    with pytest.raises(entry.ArrPreconditionError, match="all_pass"):
        entry.execute({}, {}, [], Path("d.jsonl"),
                      _args(protocol_file=p, protocol_frozen_sha256=digest,
                            gate_f_report=report, gate_f_report_sha256=_sha(report)))


def test_execute_refuses_without_a_replay_manifest(tmp_path):
    p, digest = _protocol(tmp_path)
    report = tmp_path / "gate_f.json"
    report.write_text(json.dumps(_passing_gate_f_report()), encoding="utf-8")
    with pytest.raises(entry.ArrPreconditionError, match="replay-manifest"):
        entry.execute({}, {}, [], Path("d.jsonl"),
                      _args(protocol_file=p, protocol_frozen_sha256=digest,
                            gate_f_report=report, gate_f_report_sha256=_sha(report)))


def test_execute_guards_pass_through_once_externals_are_present(tmp_path):
    """With every external supplied the guards stop refusing and reach real work.

    It then fails on the absent dataset rather than on a blanket placeholder,
    which is what distinguishes fail-closed from never-implemented.
    """

    p, digest = _protocol(tmp_path)
    report = tmp_path / "gate_f.json"
    report.write_text(json.dumps(_passing_gate_f_report()), encoding="utf-8")
    manifest = tmp_path / "replay.json"
    manifest.write_text(json.dumps({"block_length": 512, "nominal_capacity": 1022,
                                    "groups": [], "blocks": {}}), encoding="utf-8")
    args = _args(protocol_file=p, protocol_frozen_sha256=digest,
                 gate_f_report=report, gate_f_report_sha256=_sha(report),
                 replay_manifest=manifest, replay_manifest_sha256=_sha(manifest),
                 artifact_dir=tmp_path / "out",
                 personal_token_vector=tmp_path / "vec.json")
    with pytest.raises(Exception) as exc:
        entry.execute({}, {}, [], Path("absent-dataset.jsonl"), args)
    message = str(exc.value)
    assert "placeholder" not in message.lower()
    assert "not completed" not in message.lower()


def test_gate_f_requires_an_artifact_dir():
    with pytest.raises(entry.ArrPreconditionError, match="artifact-dir"):
        entry.run_gate_f({}, {}, [], Path("d.jsonl"),
                         _args(gate_f=True, execute=False))


def test_gate_f_compare_requires_both_evidence_files(tmp_path):
    """A single capture can never be a Gate F result."""

    with pytest.raises(entry.ArrPreconditionError, match="single capture"):
        entry.run_gate_f({}, {}, [], Path("d.jsonl"),
                         _args(gate_f=True, execute=False, gate_f_role="compare",
                               artifact_dir=tmp_path))


def test_gate_f_role_must_be_one_of_the_three_declared_roles(tmp_path):
    with pytest.raises(entry.ArrPreconditionError, match="gate-f-role"):
        entry.run_gate_f({}, {}, [], Path("d.jsonl"),
                         _args(gate_f=True, execute=False, gate_f_role="whatever",
                               artifact_dir=tmp_path))


def test_entrypoint_uses_the_single_arr_gatef_comparator():
    from authorship_shift.arr_gatef import build_gate_f_report
    assert entry.build_gate_f_report is build_gate_f_report


# --- bound constants surfaced by the entry point ---------------------------

def test_entrypoint_binds_the_resolved_accumulation_rule():
    assert PROTOCOL_BOUND_ACCUMULATION_NORMALIZATION is (
        AccumulationNormalization.TOKEN_WEIGHTED_OVER_GROUP)


def test_entrypoint_binds_the_frozen_clipping_bound():
    assert FROZEN_MAX_GRAD_NORM == 1.0
