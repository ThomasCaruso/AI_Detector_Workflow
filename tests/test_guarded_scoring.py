"""Primary-outcome pipeline: blinded packet, strict ingest, pre-registered paired analysis.

The "scorer" here is the fixture oracle (a test double), so these tests check bookkeeping and
statistics, never the evaluator's quality.
"""

from __future__ import annotations

import json

import pytest

from authorship_shift import eval_contract_v2 as v2
from authorship_shift.exact_stats import wilcoxon_signed_rank_exact
from authorship_shift.guarded import scoring as sc
from authorship_shift.provenance import sha256_file

import guarded_fixtures as fx

DOCS = [f"d{i}" for i in range(6)]
UNITS = [fx.pilot_unit(f"{d}#u{k}", d) for d in DOCS for k in range(2)]
REFS = {u.unit_id: "We ran a small trial. It went well, mostly." for u in UNITS}


def deliver(tmp_path, arm, text_for):
    p = tmp_path / "private" / f"{arm}.jsonl"
    p.parent.mkdir(exist_ok=True)
    p.write_text("".join(json.dumps({"unit_id": u.unit_id, "document": u.document, "arm": arm,
                                     "status": "delivered", "text": text_for(u), "hit_token_limit": False}) + "\n"
                         for u in UNITS), encoding="utf-8")
    return p


def scorer(packet_dir, model="claude-test"):
    packet = json.loads((packet_dir / "packet.json").read_text(encoding="utf-8"))
    return v2.ScorerRecord(scorer_id="operator-evaluator", scorer_kind="llm", model=model, model_version=model,
                           prompt_sha256=packet["prompt_sha256"], rubric_sha256="e" * 64,
                           settings={"context": "fresh per item", "temperature": "not_controllable"}, session_id="s")


def view_of(packet_dir, iid):
    text = (packet_dir / "prompts" / f"{iid}.prompt.md").read_text(encoding="utf-8")
    return json.loads(text.split("# ITEMS\n\n", 1)[1])[0]


def score_all(packet_dir, *, skip=()):
    packet = json.loads((packet_dir / "packet.json").read_text(encoding="utf-8"))
    s = scorer(packet_dir)
    for iid in packet["order"]:
        if iid in skip:
            continue
        item = fx.oracle_item(view_of(packet_dir, iid))
        r = sc.ingest(packet_dir, iid, json.dumps({"scorer_model_id": "claude-test", "items": [item]}), s)
        assert r["valid"], r


@pytest.fixture
def packet(tmp_path):
    ensure = tmp_path / "private"
    ensure.mkdir()
    (tmp_path / ".gitignore").write_text("private/\n", encoding="utf-8")
    delivered = {
        "A1": deliver(tmp_path, "A1", lambda u: fx.NARRATED),
        "A2": deliver(tmp_path, "A2", lambda u: fx.GOOD if u.unit_id.endswith("u0") or u.document < "d3" else fx.NARRATED),
        "A3": deliver(tmp_path, "A3", lambda u: fx.GOOD),
        "A4": deliver(tmp_path, "A4", lambda u: "" if u.document == "d5" else fx.GOOD_PLAIN),
    }
    out = tmp_path / "private" / "packet"
    return out, delivered


def build(packet, monkeypatch, seed=3):
    out, delivered = packet
    monkeypatch.setattr(sc, "ensure_private_dir", lambda p: None)
    return sc.build_packet(UNITS, delivered, REFS, out, seed=seed)


# --------------------------------------------------------------------------- packet


def test_identical_texts_are_scored_once_and_abstentions_are_not_sent(packet, monkeypatch):
    info = build(packet, monkeypatch)
    out, _ = packet
    key = json.loads((out / "sealed" / "key.json").read_text(encoding="utf-8"))
    # per unit: NARRATED (A1 and some A2), GOOD (A3 and some A2), GOOD_PLAIN (A4 except d5)
    assert info["items"] == 12 + 12 + 10
    assert info["abstentions"] == {"A4": 2}
    shared = [v for v in key["items"].values() if len(v["arms"]) > 1]
    assert shared and all(set(v["arms"]) <= {"A1", "A2", "A3"} for v in shared)


def test_prompts_are_blind_one_item_each_and_carry_the_frozen_prompt(packet, monkeypatch):
    build(packet, monkeypatch)
    out, _ = packet
    for p in (out / "prompts").glob("*.prompt.md"):
        body = p.read_text(encoding="utf-8")
        assert body.startswith(sc.PROMPT_PATH.read_text(encoding="utf-8"))
        items = json.loads(body.split("# ITEMS\n\n", 1)[1])
        assert len(items) == 1 and items[0]["item_id"] == p.name.split(".")[0]
        assert not any(a in body for a in ('"A1"', '"A2"', '"A3"', '"A4"', "arm"))
    packet_json = json.loads((out / "packet.json").read_text(encoding="utf-8"))
    assert packet_json["prompt_sha256"] == sha256_file(sc.PROMPT_PATH)


def test_order_is_a_permutation_and_a_packet_is_never_rebuilt(packet, monkeypatch):
    build(packet, monkeypatch, seed=3)
    out, delivered = packet
    first = json.loads((out / "packet.json").read_text(encoding="utf-8"))["order"]
    with pytest.raises(sc.ScoringError, match="exists"):
        sc.build_packet(UNITS, delivered, REFS, out, seed=3)
    assert len(first) == len(set(first))


def test_a_missing_unit_in_an_arm_is_refused(packet, monkeypatch, tmp_path):
    out, delivered = packet
    lines = delivered["A1"].read_text(encoding="utf-8").splitlines()[:-1]
    delivered["A1"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(sc, "ensure_private_dir", lambda p: None)
    with pytest.raises(sc.ScoringError, match="differ"):
        sc.build_packet(UNITS, delivered, REFS, out, seed=1)


# --------------------------------------------------------------------------- ingest


def test_ingest_is_strict_and_keeps_every_attempt(packet, monkeypatch):
    build(packet, monkeypatch)
    out, _ = packet
    iid = json.loads((out / "packet.json").read_text(encoding="utf-8"))["order"][0]
    s = scorer(out)
    item = fx.oracle_item(view_of(out, iid))
    assert not sc.ingest(out, iid, "not json", s)["valid"]
    assert "reports model" in sc.ingest(out, iid, json.dumps({"scorer_model_id": "other", "items": [item]}), s)["error"]
    bad = dict(item, extra=1)
    assert not sc.ingest(out, iid, json.dumps({"scorer_model_id": "claude-test", "items": [bad]}), s)["valid"]
    ok = sc.ingest(out, iid, json.dumps({"scorer_model_id": "claude-test", "items": [item]}), s)
    assert ok["valid"] and ok["attempt"] == 4
    with pytest.raises(sc.ScoringError, match="unknown item"):
        sc.ingest(out, "E-nope", "{}", s)


# --------------------------------------------------------------------------- analysis


def test_end_to_end_primary_outcome(packet, monkeypatch):
    build(packet, monkeypatch)
    out, _ = packet
    score_all(out)
    r = sc.analyze(out, UNITS, arms=["A1", "A2", "A3", "A4"], confirmatory=[("A2", "A1"), ("A3", "A2"), ("A4", "A3")],
                   partition="fresh_holdout", alpha=0.005, human_validity_gate="passed", seed=1)
    assert r["labels"] == [] and r["items_missing"] == 0
    assert r["arms"]["A1"]["usable_rate_document_mean"] == 0.0
    assert r["arms"]["A3"]["usable_rate_document_mean"] == 1.0
    assert r["arms"]["A4"]["usable_rate_document_mean"] == pytest.approx(5 / 6, abs=1e-4)  # d5 abstained
    assert r["arms"]["A4"]["status_counts"]["abstained"] == 2
    assert r["arms"]["A1"]["task_form_failure_outputs"] > 0 and r["arms"]["A1"]["semantic_failure_outputs"] == 0
    assert all(c["role"] == "confirmatory" and "holm_p" in c for c in r["comparisons"].values())
    p1 = r["comparisons"]["A2 - A1"]
    assert p1["wins"] == 6 and p1["mean_difference"] == pytest.approx((3 * 1 + 3 * 0.5) / 6, abs=1e-4)
    # six documents cannot reach alpha 0.005 two-sided: honest "not_shown"
    assert p1["decision"] == "not_shown"


def test_unscored_items_are_undetermined_and_block_confirmation(packet, monkeypatch):
    build(packet, monkeypatch)
    out, _ = packet
    order = json.loads((out / "packet.json").read_text(encoding="utf-8"))["order"]
    score_all(out, skip=set(order[:3]))
    r = sc.analyze(out, UNITS, arms=["A1", "A2", "A3", "A4"], confirmatory=[("A3", "A1")],
                   partition="fresh_holdout", alpha=0.05, human_validity_gate="passed")
    assert r["items_missing"] == 3 and any("INCOMPLETE" in label for label in r["labels"])
    assert r["comparisons"]["A3 - A1"]["decision"].startswith("exploratory_only:")
    assert any(a["usable_rate_upper_bound_document_mean"] > a["usable_rate_document_mean"] for a in r["arms"].values())


def test_exposed_records_are_labelled_exploratory(packet, monkeypatch):
    build(packet, monkeypatch)
    out, _ = packet
    score_all(out)
    r = sc.analyze(out, UNITS, arms=["A1", "A3"], confirmatory=[("A3", "A1")], partition="exposed_holdout",
                   alpha=0.05, human_validity_gate="pending")
    assert "EXPLORATORY - NOT A FRESH HOLDOUT" in r["labels"] and "HUMAN_VALIDITY_GATE_PENDING" in r["labels"]
    assert r["comparisons"]["A3 - A1"]["decision"].startswith("exploratory_only:")


# --------------------------------------------------------------------------- statistics


def test_t_quantiles_match_tables():
    assert sc.t_quantile(0.975, 10) == pytest.approx(2.2281, abs=1e-3)
    assert sc.t_quantile(0.975, 42) == pytest.approx(2.0181, abs=1e-3)
    assert sc.t_quantile(0.975, 1) == pytest.approx(12.706, abs=1e-2)


@pytest.mark.parametrize("diffs", [[0.5, 0.25, -0.25, 1.0, 0.5, 0.0, 0.75], [1, 1, 1, 1, 1, 1], [0.5, -0.5, 0.25, -0.25],
                                   [0.1, 0.2, 0.3, -0.4, 0.5, 0.6, -0.7, 0.8]])
def test_dp_wilcoxon_matches_enumeration(diffs):
    greater = wilcoxon_signed_rank_exact(diffs, alternative="greater").p_value
    less = wilcoxon_signed_rank_exact(diffs, alternative="less").p_value
    assert sc.wilcoxon_two_sided_exact(diffs)["p_value"] == pytest.approx(min(1.0, 2 * min(greater, less)))


def test_dp_wilcoxon_runs_where_enumeration_refuses():
    diffs = [((i * 37) % 11 - 3) / 4 for i in range(43)]
    r = sc.wilcoxon_two_sided_exact(diffs)
    assert 0 <= r["p_value"] <= 1 and r["n_used"] == sum(d != 0 for d in diffs)


def test_holm_is_step_down_and_monotone():
    adj = sc.holm({"P1": 0.01, "P2": 0.04, "P3": 0.03})
    assert adj == {"P1": 0.03, "P3": 0.06, "P2": 0.06}


def test_paired_summary_is_seeded():
    d = [0.5, 0.25, 0.0, 1.0, -0.25, 0.5]
    assert sc.paired_summary(d, seed=4, reps=2000) == sc.paired_summary(d, seed=4, reps=2000)
    s = sc.paired_summary(d, seed=4, reps=2000)
    assert s["t_ci95"][0] < s["mean_difference"] < s["t_ci95"][1]
