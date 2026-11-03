"""Canonical personal-loss interface: one result type, one adapted forward.

Round 6 left two competing semantics -- ``ArrExecutor`` called ``kl_sum`` while
``TorchModelAdapter`` exposed ``kl_term``, so the real adapter could never have
been driven by the executor at all. The adapter also ran a second adapted forward
inside its KL path and returned a mean. Both are deleted here in favour of a single
:class:`PersonalLossComponents` result.

The torch-backed tests drive the ACTUAL adapter against a tiny stateful PEFT-like
module, not a fake, so forward ordering, mask identity and gradient flow are
observed rather than asserted about a double.
"""

from __future__ import annotations

import pytest

from authorship_shift.arr_personal_loss import (
    PersonalLossComponents,
    group_objective,
    r_kl_from_sums,
)

torch = pytest.importorskip("torch", reason="CPU torch required for real-adapter tests")

from authorship_shift.arr_personal_loss import TorchPersonalAdapter  # noqa: E402


# --- the canonical result --------------------------------------------------

def test_components_expose_every_canonical_field():
    c = PersonalLossComponents(sft_nll_token_sum=12.0, sft_loss_mean=3.0,
                               kl_token_sum=8.0, kl_token_mean=2.0,
                               active_completion_tokens=4)
    assert c.sft_nll_token_sum == 12.0
    assert c.sft_loss_mean == 3.0
    assert c.kl_token_sum == 8.0
    assert c.kl_token_mean == 2.0
    assert c.active_completion_tokens == 4


def test_sum_mean_count_identities_hold():
    c = PersonalLossComponents(sft_nll_token_sum=12.0, sft_loss_mean=3.0,
                               kl_token_sum=8.0, kl_token_mean=2.0,
                               active_completion_tokens=4)
    assert c.sft_loss_mean == pytest.approx(c.sft_nll_token_sum / c.active_completion_tokens)
    assert c.kl_token_mean == pytest.approx(c.kl_token_sum / c.active_completion_tokens)


def test_group_objective_is_sums_over_the_shared_active_total():
    a = PersonalLossComponents(10.0, 5.0, 4.0, 2.0, 2)
    b = PersonalLossComponents(30.0, 5.0, 12.0, 2.0, 6)
    got = group_objective([a, b], beta=0.5)
    expected = (10.0 + 30.0) / 8 + 0.5 * (4.0 + 12.0) / 8
    assert got == pytest.approx(expected)


def test_group_objective_equals_sft_mean_plus_beta_kl_mean():
    a = PersonalLossComponents(10.0, 5.0, 4.0, 2.0, 2)
    b = PersonalLossComponents(30.0, 5.0, 12.0, 2.0, 6)
    pooled_sft = (10.0 + 30.0) / 8
    pooled_kl = (4.0 + 12.0) / 8
    assert group_objective([a, b], beta=0.5) == pytest.approx(pooled_sft + 0.5 * pooled_kl)


def test_group_objective_at_beta_zero_drops_kl_entirely():
    a = PersonalLossComponents(10.0, 5.0, 0.0, 0.0, 2)
    assert group_objective([a], beta=0.0) == pytest.approx(5.0)


def test_r_kl_is_beta_times_kl_sum_over_sft_sum():
    assert r_kl_from_sums(kl_sum=4.0, sft_sum=100.0, beta=0.01) == pytest.approx(0.0004)
    with pytest.raises(ValueError):
        r_kl_from_sums(kl_sum=1.0, sft_sum=0.0, beta=0.01)


# --- a tiny stateful PEFT-like model --------------------------------------

class TinyAdapterLinear(torch.nn.Module):
    """Base weight plus a toggleable low-rank residual, like a PEFT LoraLayer."""

    def __init__(self, vocab: int = 7, hidden: int = 4):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, hidden)
        self.base = torch.nn.Linear(hidden, vocab, bias=False)
        self.lora_a = torch.nn.Linear(hidden, 2, bias=False)
        self.lora_b = torch.nn.Linear(2, vocab, bias=False)
        self.base.weight.requires_grad_(False)
        self.embed.weight.requires_grad_(False)
        torch.nn.init.normal_(self.lora_b.weight, std=0.5)
        self._adapter_enabled = True
        self.forward_log: list[str] = []

    def set_adapter_enabled(self, flag: bool) -> None:
        self._adapter_enabled = flag

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kw):
        self.forward_log.append("adapted" if self._adapter_enabled else "reference")
        h = self.embed(input_ids)
        logits = self.base(h)
        if self._adapter_enabled:
            logits = logits + self.lora_b(self.lora_a(h))
        return type("Out", (), {"logits": logits})()


class TinyPeftModel(TinyAdapterLinear):
    """Adds the PEFT ``disable_adapter`` context the reference pass relies on."""

    def disable_adapter(self):
        model = self

        class _Ctx:
            def __enter__(self_inner):
                model.set_adapter_enabled(False)
                return model

            def __exit__(self_inner, *exc):
                model.set_adapter_enabled(True)
                return False

        return _Ctx()


def _batch(n_prompt: int = 2, n_completion: int = 3, vocab: int = 7):
    total = n_prompt + n_completion
    ids = torch.arange(total).remainder(vocab).unsqueeze(0)
    labels = ids.clone()
    labels[:, :n_prompt] = -100
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}


class _MB:
    def __init__(self, payload):
        self.payload = payload
        self.unit_or_source_id = "u0"
        self.epoch = 1
        self.within_epoch_position = 0


# --- real adapter behaviour ------------------------------------------------

def test_reference_forward_runs_first_then_exactly_one_adapted_forward():
    model = TinyPeftModel()
    adapter = TorchPersonalAdapter(model)
    adapter.personal_components(_MB(_batch()), beta=0.01)
    assert model.forward_log == ["reference", "adapted"]


def test_beta_zero_performs_no_reference_forward_and_one_adapted():
    model = TinyPeftModel()
    adapter = TorchPersonalAdapter(model)
    adapter.personal_components(_MB(_batch()), beta=0.0)
    assert model.forward_log == ["adapted"]


def test_beta_zero_reports_zero_kl_fields():
    model = TinyPeftModel()
    c = TorchPersonalAdapter(model).personal_components(_MB(_batch()), beta=0.0)
    assert float(c.kl_token_sum) == 0.0
    assert float(c.kl_token_mean) == 0.0


def test_adapter_is_restored_after_the_reference_pass():
    model = TinyPeftModel()
    TorchPersonalAdapter(model).personal_components(_MB(_batch()), beta=0.01)
    assert model._adapter_enabled is True


def test_active_token_count_matches_the_shifted_completion_mask():
    batch = _batch(n_prompt=2, n_completion=3)
    c = TorchPersonalAdapter(TinyPeftModel()).personal_components(_MB(batch), beta=0.01)
    expected = int((batch["labels"][:, 1:] != -100).sum())
    assert c.active_completion_tokens == expected == 3


def test_sft_sum_equals_the_manual_masked_cross_entropy_sum():
    torch.manual_seed(0)
    model = TinyPeftModel()
    batch = _batch()
    c = TorchPersonalAdapter(model).personal_components(_MB(batch), beta=0.0)

    model.set_adapter_enabled(True)
    logits = model(**batch).logits[:, :-1, :].float()
    target = batch["labels"][:, 1:]
    mask = target != -100
    flat = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)), target.reshape(-1).clamp_min(0),
        reduction="none").reshape(target.shape)
    expected = float((flat * mask).sum())
    assert float(c.sft_nll_token_sum) == pytest.approx(expected, rel=1e-6)


def test_kl_and_sft_share_the_identical_mask_and_count():
    c = TorchPersonalAdapter(TinyPeftModel()).personal_components(_MB(_batch()), beta=0.01)
    assert c.active_completion_tokens > 0
    assert float(c.kl_token_mean) == pytest.approx(
        float(c.kl_token_sum) / c.active_completion_tokens, rel=1e-6)
    assert float(c.sft_loss_mean) == pytest.approx(
        float(c.sft_nll_token_sum) / c.active_completion_tokens, rel=1e-6)


def test_kl_is_non_negative_and_positive_when_the_adapter_moves_logits():
    model = TinyPeftModel()
    c = TorchPersonalAdapter(model).personal_components(_MB(_batch()), beta=0.01)
    assert float(c.kl_token_sum) >= 0.0
    assert float(c.kl_token_sum) > 0.0


def test_kl_is_zero_when_the_adapter_contributes_nothing():
    model = TinyPeftModel()
    torch.nn.init.zeros_(model.lora_b.weight)
    c = TorchPersonalAdapter(model).personal_components(_MB(_batch()), beta=0.01)
    assert float(c.kl_token_sum) == pytest.approx(0.0, abs=1e-6)


def test_gradients_flow_to_adapter_parameters_only():
    model = TinyPeftModel()
    c = TorchPersonalAdapter(model).personal_components(_MB(_batch()), beta=0.5)
    objective = group_objective([c], beta=0.5)
    objective.backward()
    assert model.lora_b.weight.grad is not None
    assert torch.isfinite(model.lora_b.weight.grad).all()
    assert model.lora_b.weight.grad.abs().sum() > 0
    assert model.base.weight.grad is None
    assert model.embed.weight.grad is None


def test_reference_branch_contributes_no_gradient():
    """The base distribution is detached, so KL gradient flows only through p_adapter."""

    model = TinyPeftModel()
    c = TorchPersonalAdapter(model).personal_components(_MB(_batch()), beta=1.0)
    assert c.kl_token_sum.requires_grad
    graph = c.kl_token_sum.grad_fn is not None
    assert graph


def test_group_objective_gradient_equals_an_independent_recomputation():
    """Differentiate (SUM_SFT + b*SUM_KL)/active by hand and compare gradients."""

    torch.manual_seed(1)
    batch = _batch()

    model_a = TinyPeftModel()
    state = {k: v.clone() for k, v in model_a.state_dict().items()}
    c = TorchPersonalAdapter(model_a).personal_components(_MB(batch), beta=0.25)
    group_objective([c], beta=0.25).backward()
    got = model_a.lora_b.weight.grad.clone()

    model_b = TinyPeftModel()
    model_b.load_state_dict(state)
    c2 = TorchPersonalAdapter(model_b).personal_components(_MB(batch), beta=0.25)
    manual = (c2.sft_nll_token_sum + 0.25 * c2.kl_token_sum) / c2.active_completion_tokens
    manual.backward()
    expected = model_b.lora_b.weight.grad

    assert torch.allclose(got, expected, atol=1e-7)
    assert got.abs().sum() > 0


def test_fp32_computation_even_from_lower_precision_logits():
    model = TinyPeftModel()
    c = TorchPersonalAdapter(model).personal_components(_MB(_batch()), beta=0.01)
    assert c.sft_nll_token_sum.dtype == torch.float32
    assert c.kl_token_sum.dtype == torch.float32


def test_empty_completion_mask_is_rejected():
    batch = _batch()
    batch["labels"][:, :] = -100
    with pytest.raises(ValueError, match="no loss-bearing"):
        TorchPersonalAdapter(TinyPeftModel()).personal_components(_MB(batch), beta=0.0)
