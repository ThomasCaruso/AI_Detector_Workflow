"""Executable ARR training loop.

This is the part that actually trains. It consumes microbatches, backpropagates a
differentiable loss under the frozen normalization, applies each timeline row's
learning rate, and steps the optimizer once per pure accumulation group.

``arr_training`` holds the torch-free planning core -- the replay plan, the
optimizer timeline, the LR schedule, token accounting and outcome classification.
This module executes that plan. The split is deliberate: the plan is compiled and
hashed before training, so the executor never decides placement, only performs it.

Torch never appears here. The model, optimizer and checkpoint writer arrive as
injected seams, so the same code path runs under test doubles and under a real
quantized Qwen with a real AdamW. The entry point in
``research/lora/train_posthoc_arr_qlora.py`` constructs the real objects behind
``--execute``.

Normalization, restated because it is load-bearing:

* Personal microbatches use the frozen vanilla path's normalization. Gate F has to
  reproduce that execution contract, so the accumulation rule is a REQUIRED
  argument with no default -- see :class:`AccumulationNormalization`.
* Replay microbatches divide by a fixed nominal group capacity, never by their own
  token count, so trimming a final block's loss mask reduces exposure
  proportionally instead of reweighting the tokens that survive.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

from authorship_shift.arr_personal_loss import (
    active_completion_tokens,
    group_objective,
    microbatch_objective,
)
from authorship_shift.arr_training import (
    CHECKPOINT_PERSONAL_UPDATES,
    GRAD_ACCUM,
    N_PERSONAL_UPDATES,
    REPLAY_MICROBATCHES_PER_STEP,
    RKLAccumulator,
    TimelineRow,
    checkpoint_plan,
    personal_lr,
)


def _scalar(x) -> float:
    """Raw float from a torch tensor, a numeric double, or a plain number."""

    for attr in ("item", "value"):
        got = getattr(x, attr, None)
        if callable(got):
            return float(got())
        if got is not None:
            return float(got)
    return float(x)


def _flatten(values) -> list:
    """Fully flatten a nested sequence or a torch tensor into plain Python scalars.

    Used only for trace evidence, so it must not assume a batch size and must not
    depend on torch: Gate F compares these rows elementwise across two runs that may
    be captured by different code paths.
    """

    tolist = getattr(values, "tolist", None)
    if callable(tolist):
        values = tolist()
    out: list = []
    for item in values:
        if isinstance(item, (list, tuple)):
            out.extend(_flatten(item))
        else:
            out.append(item)
    return out


def _shifted_targets(labels) -> list:
    """labels[..., 1:] flattened, keeping -100 in place so the mask stays derivable."""

    tolist = getattr(labels, "tolist", None)
    rows = tolist() if callable(tolist) else list(labels)
    if rows and isinstance(rows[0], (list, tuple)):
        out: list = []
        for row in rows:
            out.extend(_shifted_targets(row))
        return out
    return list(rows)[1:]


def input_tensor_digest(payload) -> str | None:
    """Deterministic digest of the exact model-facing batch.

    Two runs that feed the model identical tensors produce the same digest without
    the artifact having to carry every input id. Computed from flattened plain
    values so a tensor-side and a list-side capture of the same batch agree.
    """

    if not payload:
        return None
    fields = {}
    for key in ("input_ids", "attention_mask", "labels"):
        if key in payload:
            fields[key] = _flatten(payload[key])
    if not fields:
        return None
    blob = json.dumps(fields, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class AccumulationNormalization(Enum):
    """How the two personal microbatches of one update combine.

    RESOLVED (B03) from the pinned primary source: transformers v5.15.1 Trainer
    unwraps PEFT before inspecting the forward signature, prefetches the
    gradient-accumulation group and counts valid shifted labels
    (``labels[..., 1:] != -100``) across all its microbatches. Qwen3ForCausalLM
    forwards ``num_items_in_batch`` through ``**kwargs`` to ``self.loss_function``,
    and ``ForCausalLMLoss`` / ``fixed_cross_entropy`` divides a SUMMED cross
    entropy by that shared count. TRL v1.10.0 SFTTrainer forwards it to the parent
    loss path, prompt and padding labels are -100 under completion-only loss, and
    label smoothing is zero. The binding value is therefore
    :data:`PROTOCOL_BOUND_ACCUMULATION_NORMALIZATION`.

    ``MEAN_OF_MICROBATCH_MEANS`` is retained only so the superseded reading stays
    nameable in the audit history. It is not the vanilla rule.
    """

    MEAN_OF_MICROBATCH_MEANS = "mean_of_microbatch_means"
    TOKEN_WEIGHTED_OVER_GROUP = "token_weighted_over_group"


#: The rule the frozen vanilla path actually uses. Still passed explicitly rather
#: than defaulted, so no caller can inherit it by accident.
PROTOCOL_BOUND_ACCUMULATION_NORMALIZATION = (
    AccumulationNormalization.TOKEN_WEIGHTED_OVER_GROUP)

#: Frozen vanilla clipping bound, applied identically at every optimizer-step
#: boundary including replay steps (B04). Not a replay-specific tuning knob.
FROZEN_MAX_GRAD_NORM = 1.0


@dataclass(frozen=True)
class PersonalMicrobatch:
    """One personal example as emitted by the vanilla dataloader."""

    unit_or_source_id: Any
    epoch: int
    within_epoch_position: int
    payload: Any = None


@dataclass(frozen=True)
class ReplayMicrobatch:
    """One replay block with its planned loss-bearing target count."""

    block_ids: tuple
    loss_bearing_tokens: int
    nominal_capacity: int
    payload: Any = None


@dataclass
class ArrExecutor:
    """Executes a compiled optimizer timeline against injected torch-side objects.

    ``model`` must provide exactly two methods:

    * ``personal_components(mb, beta, hooks=None) -> PersonalLossComponents`` --
      performs the reference forward first when beta > 0, then ONE adapted forward,
      and returns the canonical sums, means and active token count;
    * ``replay_components(mb, hooks=None) -> (loss_sum, n_tokens)``.

    Both names are the ones ``TorchPersonalAdapter`` actually defines. There is
    deliberately no separate ``kl_sum``/``kl_term`` or ``replay_microbatch_nll_sum``
    entry point: competing shapes previously meant the real adapter could not be
    driven by this executor at all.

    ``optimizer`` must expose ``param_groups``, ``step()`` and ``zero_grad()``.
    """

    model: Any
    optimizer: Any
    timeline: Sequence[TimelineRow]
    personal_source: Any
    replay_source: Any
    accumulation_normalization: AccumulationNormalization
    beta: float = 0.0
    checkpoint_writer: Any = None
    clip_grad_fn: Any = None
    max_grad_norm: float = FROZEN_MAX_GRAD_NORM
    accelerator: Any = None
    lr_scheduler: Any = None
    model_for_sync: Any = None
    hooks: Any = None
    logger: Any = None
    trainable_param_snapshot: Any = None

    personal_update: int = 0
    total_optimizer_step: int = 0
    replay_tokens_consumed: int = 0
    backward_calls: int = 0
    reference_forward_call_count: int = 0
    replay_microbatch_call_count: int = 0
    replay_grad_total: float = 0.0
    last_personal_group_grad: float = 0.0
    personal_scheduler_steps: int = 0
    skipped_optimizer_steps: int = 0
    total_kl_contribution: float = 0.0
    personal_consumption_trace: list[dict[str, Any]] = field(default_factory=list)
    group_log: list[dict[str, Any]] = field(default_factory=list)
    rkl: Any = None
    #: Trainable-parameter state captured at the two protocol checkpoints, keyed
    #: "checkpoint_30" / "checkpoint_60". Gate F compares these against the vanilla
    #: side, so they are captured whether or not a checkpoint writer is attached.
    parameter_snapshots: dict[str, Any] = field(default_factory=dict)
    global_microbatch_index: int = 0

    def __post_init__(self) -> None:
        if self.accumulation_normalization is None:
            # B03 bound this; None means "use the bound rule" rather than "guess".
            self.accumulation_normalization = PROTOCOL_BOUND_ACCUMULATION_NORMALIZATION
        if not isinstance(self.accumulation_normalization, AccumulationNormalization):
            raise TypeError(
                "accumulation_normalization must be an AccumulationNormalization; "
                "it has no default because guessing the vanilla accumulation rule "
                "would silently change the control arm")
        if self.accumulation_normalization is not PROTOCOL_BOUND_ACCUMULATION_NORMALIZATION:
            raise ValueError(
                "B03 binds personal accumulation to %s. %s is retained only so the "
                "superseded reading stays nameable in the audit history; it may not "
                "be executed."
                % (PROTOCOL_BOUND_ACCUMULATION_NORMALIZATION.value,
                   self.accumulation_normalization.value))
        if self.beta < 0:
            raise ValueError("beta must be non-negative")
        if self.rkl is None:
            self.rkl = RKLAccumulator(self.beta)

    @property
    def uses_kl(self) -> bool:
        """At beta = 0 the reference forward is skipped entirely, not zeroed out."""

        return self.beta != 0.0

    def _set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def _zero_grad(self) -> None:
        """Zero through the prepared model when hooks are present, as Trainer does."""

        if self.hooks is not None:
            self.hooks.zero_grad()
        self.optimizer.zero_grad()

    def _snapshot(self):
        return (self.trainable_param_snapshot()
                if callable(self.trainable_param_snapshot) else None)

    @staticmethod
    def _snapshot_delta_norm(before, after) -> float:
        if not before or not after:
            return 0.0
        total = 0.0
        for key in before:
            if key not in after:
                continue
            for a, b in zip(before[key], after[key]):
                total += (float(b) - float(a)) ** 2
        return total ** 0.5

    def _active_count(self, mb) -> int:
        """Token count for one microbatch, obtained WITHOUT a forward pass."""

        hook = getattr(self.model, "active_token_count", None)
        if callable(hook):
            return int(hook(mb))
        payload = getattr(mb, "payload", None)
        if payload is None or "labels" not in payload:
            raise ValueError(
                "cannot determine the microbatch's loss-bearing token count before "
                "the forward pass; supply labels or an active_token_count hook")
        return active_completion_tokens(payload["labels"])

    def _personal_group(self, row: TimelineRow) -> None:
        self.personal_update = row.personal_update
        self._set_lr(row.learning_rate)
        self._zero_grad()

        # Prefetch the group and count its shifted completion targets first, the
        # way transformers computes num_items_in_batch before any forward, so each
        # microbatch can be backpropagated against the shared denominator.
        before = self._snapshot()
        microbatches = [self.personal_source.next_microbatch()
                        for _ in range(GRAD_ACCUM)]
        token_counts = [self._active_count(mb) for mb in microbatches]
        active_total = sum(token_counts)
        if active_total <= 0:
            raise ValueError("personal accumulation group carries no loss-bearing tokens")

        sft_sum_raw = 0.0
        kl_sum_raw = 0.0
        group_grad = 0.0
        for micro, (mb, n_tokens) in enumerate(zip(microbatches, token_counts)):
            c = self._forward_components(mb)
            if int(c.active_completion_tokens) != n_tokens:
                raise ValueError(
                    "prefetched token count %d disagrees with the forward's %d for "
                    "personal update %d microbatch %d"
                    % (n_tokens, int(c.active_completion_tokens),
                       row.personal_update, micro))
            if self.uses_kl:
                self.reference_forward_call_count += 1
            sft_sum_raw += _scalar(c.sft_nll_token_sum)
            kl_sum_raw += _scalar(c.kl_token_sum)

            self.personal_consumption_trace.append(self._trace_row(mb, micro, row,
                                                                   n_tokens))

            loss = microbatch_objective(c, active_total, self.beta)
            self._backward(loss, is_last_microbatch=(micro == GRAD_ACCUM - 1))
            self.backward_calls += 1
            group_grad += getattr(loss, "dvalue", 0.0)

        self.last_personal_group_grad = group_grad
        self.total_kl_contribution += self.beta * kl_sum_raw
        # Raw per-update sums, never normalized values: R_KL is a ratio of sums.
        self.rkl.add(personal_update=row.personal_update,
                     kl_sum=kl_sum_raw, sft_nll_sum=sft_sum_raw)

        pre, post = self._clip()
        self._optimizer_step()
        self._zero_grad()
        self._advance_personal_scheduler()
        update_norm = self._snapshot_delta_norm(before, self._snapshot())
        if self.logger is not None:
            self.logger.record_personal(
                personal_update=row.personal_update,
                total_optimizer_step=row.total_optimizer_step,
                sft_nll_sum=sft_sum_raw,
                sft_loss_mean=sft_sum_raw / active_total,
                kl_sum=kl_sum_raw, kl_mean=kl_sum_raw / active_total,
                grad_norm=pre if pre is not None else 0.0,
                learning_rate=row.learning_rate, active_tokens=active_total,
                adapter_update_norm=update_norm)
        self.group_log.append({
            "type": "PERSONAL",
            "total_optimizer_step": row.total_optimizer_step,
            "personal_update": row.personal_update,
            "learning_rate": row.learning_rate,
            "microbatches": len(microbatches),
            "personal_microbatches": len(microbatches),
            "replay_microbatches": 0,
            "loss_bearing_tokens": active_total,
            "per_microbatch_loss_bearing_tokens": list(token_counts),
            "sft_nll_sum": sft_sum_raw,
            "sft_loss_mean": sft_sum_raw / active_total,
            "kl_sum": kl_sum_raw,
            "kl_mean": kl_sum_raw / active_total,
            "beta_kl": self.beta * kl_sum_raw,
            "accumulation_normalization": self.accumulation_normalization.value,
            "pre_clip_grad_norm": pre,
            "post_clip_grad_norm": post,
            "clip_max_grad_norm": self.max_grad_norm,
        })

    def _trace_row(self, mb, micro: int, row: TimelineRow, n_tokens: int) -> dict:
        """One complete Gate F trace row.

        Every field ``arr_gatef.TRACE_ROW_FIELDS`` compares is emitted here. The
        tensor-derived fields are read from the model-facing payload, so an ARR-side
        row and a vanilla-side row that saw the same batch agree elementwise. When a
        caller supplies no payload those three fields are ``None`` rather than
        invented, and Gate F fails closed on the nulls.
        """

        payload = getattr(mb, "payload", None)
        targets = None
        mask = None
        if payload and "labels" in payload:
            targets = _shifted_targets(payload["labels"])
            mask = [0 if t == -100 else 1 for t in targets]
        index = self.global_microbatch_index
        self.global_microbatch_index += 1
        return {
            "epoch": mb.epoch,
            "within_epoch_position": mb.within_epoch_position,
            "unit_or_source_id": mb.unit_or_source_id,
            "microbatch_index": micro,
            "global_microbatch_index": index,
            "accumulation_group_index": row.personal_update - 1,
            "personal_optimizer_update_index": row.personal_update,
            "loss_bearing_tokens": n_tokens,
            "target_token_ids": targets,
            "completion_mask": mask,
            "input_tensor_digest": input_tensor_digest(payload),
        }

    def _forward_components(self, mb):
        """Route the batch through the Trainer's own preparation and loss context."""

        if self.hooks is None:
            return self.model.personal_components(mb, self.beta)
        return self.model.personal_components(mb, self.beta, hooks=self.hooks)

    def _replay_forward(self, mb):
        """Replay uses the same prepared-runtime path as personal microbatches."""

        if self.hooks is None:
            return self.model.replay_components(mb)
        return self.model.replay_components(mb, hooks=self.hooks)

    def _backward(self, loss, is_last_microbatch: bool = True) -> None:
        """Backward through the injected accelerator when one is supplied.

        A raw ``loss.backward()`` on a prepared mixed-precision model is not the
        frozen execution contract, so the accelerator wins whenever present. Only
        the final microbatch of a group synchronises gradients; the earlier ones
        run under ``no_sync``, matching the pinned accumulation behaviour.
        """

        if self.hooks is not None:
            self.hooks.set_sync_gradients(bool(is_last_microbatch))
            if is_last_microbatch or not self.hooks.has_no_sync():
                self.hooks.backward(loss)
            else:
                with self.hooks.no_sync():
                    self.hooks.backward(loss)
            return
        if self.accelerator is None:
            loss.backward()
            return
        if is_last_microbatch or not hasattr(self.accelerator, "no_sync"):
            self.accelerator.backward(loss)
        else:
            with self.accelerator.no_sync(self.model_for_sync):
                self.accelerator.backward(loss)

    def _optimizer_step(self) -> None:
        """Step, and treat a skipped step as a protocol failure rather than noise."""

        self.optimizer.step()
        skipped = getattr(self.optimizer, "step_was_skipped", None)
        if skipped is None and self.hooks is not None:
            skipped = self.hooks.step_was_skipped()
        if skipped is None:
            skipped = getattr(self.accelerator, "optimizer_step_was_skipped", None)
        if skipped:
            self.skipped_optimizer_steps += 1
            raise ValueError(
                "optimizer step %d was skipped (gradient scaler overflow). Under this "
                "protocol a skipped update changes the personal trajectory and is a "
                "protocol failure, not a recoverable event."
                % (self.total_optimizer_step,))

    def _advance_personal_scheduler(self) -> None:
        """Exactly one scheduler step per successful PERSONAL update. Never on replay."""

        if self.hooks is not None:
            self.hooks.scheduler_step()
        elif self.lr_scheduler is not None:
            self.lr_scheduler.step()
        self.personal_scheduler_steps += 1

    def _scale_personal(self, loss, n_tokens: int, token_counts: Sequence[int]):
        """Divide the microbatch NLL SUM by the group's shared token total.

        This is ForCausalLMLoss under a shared ``num_items_in_batch``: summed cross
        entropy across the accumulation group divided by the group's valid
        shifted-label count. The superseded mean-of-means reading stays reachable
        only so tests can demonstrate that the two genuinely differ.
        """

        if self.accumulation_normalization is AccumulationNormalization.MEAN_OF_MICROBATCH_MEANS:
            return loss / float(GRAD_ACCUM)
        total = float(sum(token_counts))
        if total <= 0:
            raise ValueError("personal accumulation group carries no loss-bearing tokens")
        return loss / total

    def _replay_group(self, row: TimelineRow) -> None:
        self._set_lr(row.learning_rate)
        self._zero_grad()

        executed = 0
        for _micro in range(REPLAY_MICROBATCHES_PER_STEP):
            mb = self.replay_source.next_microbatch()
            self.replay_microbatch_call_count += 1
            loss, n_tokens = self._replay_forward(mb)
            scaled = loss / float(mb.nominal_capacity)
            self._backward(scaled,
                           is_last_microbatch=(_micro == REPLAY_MICROBATCHES_PER_STEP - 1))
            self.backward_calls += 1
            self.replay_grad_total += getattr(scaled, "dvalue", 0.0)
            executed += int(n_tokens)

        planned = row.replay_group_tokens
        if planned is not None and executed != planned:
            raise ValueError(
                "replay group %r executed %d loss-bearing tokens but the frozen plan "
                "specifies %d; realized rho would diverge from the compiled plan"
                % (row.replay_group, executed, planned))
        self.replay_tokens_consumed += executed

        pre, post = self._clip()
        self._optimizer_step()
        self._zero_grad()
        if self.logger is not None:
            self.logger.record_replay(replay_group=row.replay_group,
                                      loss=float(_scalar(scaled)),
                                      loss_bearing_tokens=executed)
        # Deliberately NO scheduler step: replay must not advance the 60-update
        # personal schedule.
        self.group_log.append({
            "type": "REPLAY",
            "total_optimizer_step": row.total_optimizer_step,
            "replay_group": row.replay_group,
            "gap": row.gap,
            "learning_rate": row.learning_rate,
            "microbatches": REPLAY_MICROBATCHES_PER_STEP,
            "personal_microbatches": 0,
            "replay_microbatches": REPLAY_MICROBATCHES_PER_STEP,
            "loss_bearing_tokens": executed,
            "pre_clip_grad_norm": pre,
            "post_clip_grad_norm": post,
            "clip_max_grad_norm": self.max_grad_norm,
        })

    def _clip_impl(self):
        if self.hooks is not None:
            return float(self.hooks.clip())
        return float(self.clip_grad_fn())

    def _clip(self):
        """Clip once, after exactly two same-type microbatches, before stepping.

        Identical bound and identical timing for personal and replay groups (B04):
        clipping belongs to the frozen execution contract, not to replay tuning.
        The clip function mirrors ``torch.nn.utils.clip_grad_norm_`` and returns the
        PRE-clip total norm, which is recorded on the optimizer timeline.
        """

        if self.hooks is None and self.clip_grad_fn is None:
            return None, None
        pre = self._clip_impl()
        return pre, min(pre, self.max_grad_norm)

    def _maybe_checkpoint(self, row: TimelineRow, boundaries: dict[int, dict[str, int]]) -> None:
        """Write the checkpoint and capture Gate F parameter evidence at the boundary.

        The snapshot is taken at the checkpoint boundary itself -- not at the end of
        the run -- because Gate F compares parameter state at personal updates 30 and
        60 specifically. It is captured independently of ``checkpoint_writer`` so a
        Gate F capture that writes no checkpoint directories still yields evidence.
        """

        for personal_update, spec in boundaries.items():
            if spec["total_optimizer_step"] != row.total_optimizer_step:
                continue
            if personal_update in CHECKPOINT_PERSONAL_UPDATES:
                snapshot = self._snapshot()
                if snapshot is not None:
                    self.parameter_snapshots["checkpoint_%d" % (personal_update,)] = \
                        snapshot
            if self.checkpoint_writer is not None:
                self.checkpoint_writer.write(
                    personal_update=personal_update,
                    total_optimizer_step=spec["total_optimizer_step"])

    def run(self) -> "ArrExecutor":
        boundaries = checkpoint_plan(self.timeline)
        for row in self.timeline:
            self.total_optimizer_step = row.total_optimizer_step
            if row.step_type == "PERSONAL":
                self._personal_group(row)
            elif row.step_type == "REPLAY":
                self._replay_group(row)
            else:
                raise ValueError("unknown step type %r" % (row.step_type,))
            self._maybe_checkpoint(row, boundaries)
        return self

    def equivalence_report(self) -> dict[str, Any]:
        """Evidence for the Gate F beta = 0, rho = 0 comparison against vanilla."""

        personal = [r for r in self.timeline if r.step_type == "PERSONAL"]
        replay = [r for r in self.timeline if r.step_type == "REPLAY"]
        return {
            "reference_forward_call_count": self.reference_forward_call_count,
            "replay_microbatch_call_count": self.replay_microbatch_call_count,
            "personal_optimizer_updates": len(personal),
            "replay_optimizer_steps": len(replay),
            "total_optimizer_steps": len(self.timeline),
            "personal_consumption_rows": len(self.personal_consumption_trace),
            "accumulation_normalization": self.accumulation_normalization.value,
            "max_grad_norm": self.max_grad_norm,
            "personal_scheduler_steps": self.personal_scheduler_steps,
            "skipped_optimizer_steps": self.skipped_optimizer_steps,
            "personal_lr_values_match_vanilla":
                [r.learning_rate for r in personal] ==
                [personal_lr(k) for k in range(1, N_PERSONAL_UPDATES + 1)],
            "is_vanilla_equivalent_shape":
                not replay
                and len(personal) == N_PERSONAL_UPDATES
                and len(self.timeline) == N_PERSONAL_UPDATES
                and self.reference_forward_call_count == 0
                and self.replay_microbatch_call_count == 0,
        }
