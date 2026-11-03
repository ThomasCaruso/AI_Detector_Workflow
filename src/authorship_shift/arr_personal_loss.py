"""The single canonical personal-loss interface for ARR.

An earlier revision carried two competing shapes: the executor called ``kl_sum``
while the torch adapter exposed ``kl_term``, so the real adapter could never have
been driven by the executor. The adapter additionally ran a second adapted forward
inside its KL path and returned a mean, which the caller then divided again. Both
semantics are deleted; :class:`PersonalLossComponents` is the only result type.

Ordering, at beta > 0, per personal microbatch:

1. adapter-disabled reference forward under ``no_grad``;
2. adapter restored;
3. exactly ONE trainable adapted forward.

SFT and KL are then computed in FP32 over the *identical* shifted completion mask,
from the same adapted logits, so both terms see one dropout realization.

At beta == 0 there is no reference forward at all and the KL fields are exactly
zero -- not computed and multiplied away.

The group objective is

    (SUM sft_nll_token_sum + beta * SUM kl_token_sum) / SUM active_completion_tokens

which is algebraically the pooled SFT mean plus beta times the pooled KL mean, and
divides once. That matches ``ForCausalLMLoss`` under a shared
``num_items_in_batch`` for the two-microbatch accumulation group.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class PersonalLossComponents:
    """Everything one personal microbatch contributes, in canonical form.

    The sums are the load-bearing quantities; the means are recorded because the
    training log reports both and because the sum/mean/count identity is checked.
    Values may be torch tensors or plain floats.
    """

    sft_nll_token_sum: Any
    sft_loss_mean: Any
    kl_token_sum: Any
    kl_token_mean: Any
    active_completion_tokens: int


def group_objective(components: Sequence[PersonalLossComponents], beta: float):
    """Pooled objective for one accumulation group. One division."""

    if not components:
        raise ValueError("an accumulation group must contain at least one microbatch")
    active = sum(int(c.active_completion_tokens) for c in components)
    if active <= 0:
        raise ValueError("accumulation group carries no loss-bearing completion tokens")
    sft = components[0].sft_nll_token_sum
    for c in components[1:]:
        sft = sft + c.sft_nll_token_sum
    if not beta:
        return sft / active
    kl = components[0].kl_token_sum
    for c in components[1:]:
        kl = kl + c.kl_token_sum
    return (sft + beta * kl) / active


def active_completion_tokens(labels) -> int:
    """Valid shifted targets. Computed from labels alone, before any forward.

    transformers counts these across the whole accumulation group first, then runs
    forward+backward per microbatch against that shared denominator, so the count
    has to be available without holding a graph.
    """

    try:
        shifted = labels[..., 1:]
        return int((shifted != -100).sum().item())
    except (AttributeError, TypeError):
        return sum(1 for x in list(labels)[1:] if x != -100)


def microbatch_objective(components: PersonalLossComponents, active_total: int,
                         beta: float):
    """One microbatch's contribution, divided by the GROUP's shared token total.

    Summing these over the group reproduces :func:`group_objective` exactly, while
    allowing forward+backward per microbatch the way the pinned Trainer does.
    """

    if active_total <= 0:
        raise ValueError("accumulation group carries no loss-bearing completion tokens")
    if not beta:
        return components.sft_nll_token_sum / active_total
    return (components.sft_nll_token_sum + beta * components.kl_token_sum) / active_total


def r_kl_from_sums(kl_sum: float, sft_sum: float, beta: float) -> float:
    """R_KL = beta * SUM(kl_token_sum) / SUM(sft_nll_token_sum). Sums, never means."""

    if sft_sum <= 0:
        raise ValueError("SUM(sft_nll_token_sum) must be positive; got %r" % (sft_sum,))
    return beta * kl_sum / sft_sum


class TorchPersonalAdapter:
    """Computes :class:`PersonalLossComponents` from a PEFT-wrapped causal LM.

    ``model`` must expose ``disable_adapter()`` as a context manager, the way PEFT
    does. Torch is imported lazily so this module stays importable without it.
    """

    def __init__(self, model: Any):
        self.model = model
        self.reference_forward_calls = 0
        self.adapted_forward_calls = 0

    def _model_inputs(self, payload: dict) -> dict:
        return {k: v for k, v in payload.items()
                if k in ("input_ids", "attention_mask", "labels", "position_ids")}

    @staticmethod
    def _null_context():
        import contextlib
        return contextlib.nullcontext()

    def personal_components(self, microbatch: Any, beta: float,
                            hooks: Any = None) -> PersonalLossComponents:
        import torch

        payload = microbatch.payload
        if payload is None:
            raise ValueError("personal microbatch carries no payload")
        # The Trainer's own input preparation, then its mixed-precision context.
        if hooks is not None:
            payload = hooks.prepare_inputs(payload)
        inputs = self._model_inputs(payload)
        labels = payload["labels"]

        target = labels[..., 1:]
        mask = target != -100
        active = int(mask.sum().item())
        if active <= 0:
            raise ValueError("microbatch has no loss-bearing completion tokens")

        ctx = hooks.loss_context() if hooks is not None else self._null_context()
        with ctx:
            # 1. reference first, no grad, adapter disabled -- only when beta > 0.
            base_logprobs = None
            if beta:
                with torch.no_grad():
                    with self.model.disable_adapter():
                        ref_out = self.model(**inputs)
                        base_logprobs = torch.log_softmax(
                            ref_out.logits[..., :-1, :].float(), dim=-1).detach()
                self.reference_forward_calls += 1

            # 2. exactly one trainable adapted forward.
            out = self.model(**inputs)
            self.adapted_forward_calls += 1
        logits = out.logits[..., :-1, :].float()

        # 3. SFT and KL over the identical shifted mask, in FP32.
        flat = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            target.reshape(-1).clamp_min(0),
            reduction="none").reshape(target.shape)
        sft_sum = (flat * mask).sum()

        if beta:
            log_pa = torch.log_softmax(logits, dim=-1)
            kl_tok = (log_pa.exp() * (log_pa - base_logprobs)).sum(dim=-1)
            kl_sum = (kl_tok * mask).sum()
        else:
            kl_sum = torch.zeros((), dtype=torch.float32, device=sft_sum.device)

        return PersonalLossComponents(
            sft_nll_token_sum=sft_sum,
            sft_loss_mean=sft_sum / active,
            kl_token_sum=kl_sum,
            kl_token_mean=kl_sum / active,
            active_completion_tokens=active,
        )

    def replay_components(self, microbatch: Any, hooks: Any = None):
        """Replay carries no KL term; only the summed LM NLL and its token count.

        Replay runs through the same ``prepare_inputs``/``loss_context`` path as the
        personal microbatches: it is an ordinary trainable forward on the same device
        under the same autocast policy, and differs only in having no KL term.
        """

        import torch

        payload = microbatch.payload
        if payload is None:
            raise ValueError("replay microbatch carries no payload")
        if hooks is not None:
            payload = hooks.prepare_inputs(payload)
        inputs = self._model_inputs(payload)
        labels = payload["labels"]
        target = labels[..., 1:]
        mask = target != -100
        active = int(mask.sum().item())

        ctx = hooks.loss_context() if hooks is not None else self._null_context()
        with ctx:
            out = self.model(**inputs)
            self.adapted_forward_calls += 1
        logits = out.logits[..., :-1, :].float()
        flat = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            target.reshape(-1).clamp_min(0),
            reduction="none").reshape(target.shape)
        return (flat * mask).sum(), active
