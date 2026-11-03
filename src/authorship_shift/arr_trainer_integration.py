"""Minimal extension of the pinned Trainer, and trace-only ID instrumentation.

ARR does not run its own training loop next to the vanilla one. Model and optimizer
preparation, mixed precision, gradient checkpointing, the accelerator and the
60-step personal scheduler all come from ``Trainer._prepare_for_training``; ARR only
decides *when* each prepared step runs, from a timeline compiled and hashed
beforehand.

Pinned signatures, taken as authoritative from the exact sources below. Two of them
were previously encoded wrongly, which is why a bridge that "looked right" would
have raised at runtime:

* ``Trainer._prepare_for_training(...)`` **returns**
  ``(prepared_model, prepared_train_dataloader)``. Discarding that return and using
  ``trainer.model`` is wrong -- the prepared model is not necessarily the same
  object.
* ``Trainer._clip_grad_norm(self, model)`` takes **one** model argument and reads
  ``args.max_grad_norm`` itself. Passing a second positional is a ``TypeError``, so
  the bound is asserted on ``args`` instead.

  transformers v5.15.1 src/transformers/trainer.py
  transformers v5.15.1 src/transformers/loss/loss_utils.py
  transformers v5.15.1 src/transformers/models/qwen3/modeling_qwen3.py
  trl v1.10.0 trl/trainer/sft_trainer.py

Only the reviewed single-GPU, non-distributed, non-DeepSpeed, non-FSDP
configuration is supported. Every other mode fails closed.

ID tracing: the SFTTrainer mapping retains ``id``/``split``, but
``Trainer._remove_unused_columns`` drops them before collation because Qwen3's
forward does not accept them -- so tracing requires ``remove_unused_columns=False``
and the wrapper must hand the id forward *attached to the batch it came from*.
Reading a "last id" off the collator would associate the wrong id under any
prefetching.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from authorship_shift.arr_executor import FROZEN_MAX_GRAD_NORM
from authorship_shift.arr_training import GRAD_ACCUM, N_PERSONAL_UPDATES

SUPPORTED_PREPARATION_MODE = "single-gpu-non-distributed-no-deepspeed-no-fsdp"
TRACE_KEY = "_arr_trace_id"

REQUIRED_TRAINER_PRIMITIVES = (
    "_prepare_for_training", "_clip_grad_norm", "_prepare_inputs",
    "compute_loss_context_manager", "get_train_dataloader",
)


class RuntimeModeError(RuntimeError):
    """The runtime configuration is outside the reviewed single-GPU envelope."""


def assert_supported_runtime(args: Any) -> str:
    """Fail closed on anything the protocol has not reviewed."""

    parallel = str(getattr(args, "parallel_mode", "not_parallel"))
    if parallel not in ("not_parallel", "ParallelMode.NOT_PARALLEL"):
        raise RuntimeModeError("unreviewed parallel_mode %r" % (parallel,))
    if int(getattr(args, "world_size", 1)) != 1:
        raise RuntimeModeError("distributed world_size %r is not reviewed"
                               % (getattr(args, "world_size", None),))
    if int(getattr(args, "n_gpu", 1)) > 1:
        raise RuntimeModeError("multi-GPU n_gpu %r is not reviewed"
                               % (getattr(args, "n_gpu", None),))
    if getattr(args, "deepspeed", None):
        raise RuntimeModeError("DeepSpeed is not reviewed for this study")
    if getattr(args, "fsdp", None):
        raise RuntimeModeError("FSDP is not reviewed for this study")
    if int(getattr(args, "per_device_train_batch_size", 1)) != 1:
        raise RuntimeModeError("frozen recipe requires per_device_train_batch_size=1")
    if int(getattr(args, "gradient_accumulation_steps", GRAD_ACCUM)) != GRAD_ACCUM:
        raise RuntimeModeError("frozen recipe requires gradient_accumulation_steps=%d"
                               % (GRAD_ACCUM,))
    got = float(getattr(args, "max_grad_norm", -1.0))
    if got != FROZEN_MAX_GRAD_NORM:
        raise RuntimeModeError(
            "args.max_grad_norm must be %r; Trainer._clip_grad_norm reads it directly "
            "and takes no bound argument. Got %r"
            % (FROZEN_MAX_GRAD_NORM, got))
    return SUPPORTED_PREPARATION_MODE


def assert_trace_safe_dataloader_config(args: Any) -> None:
    """ID tracing only works, and is only reviewed, under this exact configuration."""

    if getattr(args, "remove_unused_columns", True):
        raise RuntimeModeError(
            "ID tracing requires remove_unused_columns=False: otherwise "
            "Trainer._remove_unused_columns drops `id` before the collator ever sees "
            "it, and the trace would be null")
    if int(getattr(args, "dataloader_num_workers", 0)) != 0:
        raise RuntimeModeError("ID tracing requires dataloader workers=0; worker "
                               "processes would break batch/id association")
    if getattr(args, "dataloader_persistent_workers", False):
        raise RuntimeModeError("persistent dataloader workers are not reviewed")
    if getattr(args, "packing", False):
        raise RuntimeModeError("packing is not reviewed; it merges examples per batch")
    if getattr(args, "use_liger_kernel", False):
        raise RuntimeModeError("Liger kernel is not reviewed for this study")


@dataclass
class PinnedRuntimeHooks:
    """The only route from ARR into the pinned Trainer/Accelerator primitives.

    When these hooks are supplied a raw ``tensor.backward()`` is impossible: every
    backward goes through ``accelerator.backward``, every batch through
    ``trainer._prepare_inputs``, and every forward inside the Trainer's own
    mixed-precision context.
    """

    trainer: Any
    prepared_model: Any
    accelerator: Any
    optimizer: Any
    lr_scheduler: Any
    context_entries: int = 0

    def prepare_inputs(self, batch: Any) -> Any:
        return self.trainer._prepare_inputs(batch)

    def loss_context(self):
        self.context_entries += 1
        return self.trainer.compute_loss_context_manager()

    def backward(self, loss) -> None:
        self.accelerator.backward(loss)

    def set_sync_gradients(self, flag: bool) -> None:
        state = getattr(self.accelerator, "gradient_state", None)
        if state is not None and hasattr(state, "_set_sync_gradients"):
            state._set_sync_gradients(bool(flag))

    def no_sync(self, model: Any = None):
        return self.accelerator.no_sync(model if model is not None else self.prepared_model)

    def has_no_sync(self) -> bool:
        return hasattr(self.accelerator, "no_sync")

    def clip(self) -> float:
        """One model argument only. The bound lives on ``args.max_grad_norm``."""

        return self.trainer._clip_grad_norm(self.prepared_model)

    def step_was_skipped(self) -> bool:
        return bool(getattr(self.accelerator, "optimizer_step_was_skipped", False))

    def zero_grad(self) -> None:
        self.prepared_model.zero_grad()

    def scheduler_step(self) -> None:
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()


@dataclass
class PinnedRuntime:
    """The Trainer's own prepared objects, plus evidence that they are its own."""

    trainer: Any
    preparation_mode: str
    max_steps: int
    prepared_model: Any
    prepared_dataloader: Any
    optimizer: Any
    lr_scheduler: Any
    accelerator: Any
    hooks: PinnedRuntimeHooks
    notes: dict = field(default_factory=dict)

    def evidence(self) -> dict:
        args = self.trainer.args
        return {
            "preparation_mode": self.preparation_mode,
            "prepared_via": "Trainer._prepare_for_training",
            "prepared_model_from_return_value": True,
            "prepared_dataloader_from_return_value": True,
            "max_steps": self.max_steps,
            "gradient_accumulation_steps": int(getattr(args, "gradient_accumulation_steps", GRAD_ACCUM)),
            "per_device_train_batch_size": int(getattr(args, "per_device_train_batch_size", 1)),
            "world_size": int(getattr(args, "world_size", 1)),
            "max_grad_norm": float(getattr(args, "max_grad_norm", -1.0)),
            "clip_via": "Trainer._clip_grad_norm(model)",
            "scheduler_present": self.lr_scheduler is not None,
            "accelerator_present": self.accelerator is not None,
            **self.notes,
        }


def prepare_pinned_runtime(trainer: Any,
                           max_steps: int = N_PERSONAL_UPDATES) -> PinnedRuntime:
    """Prepare through the Trainer itself and keep what it returns.

    ``max_steps`` is the count of PERSONAL optimizer updates, so the scheduler the
    Trainer builds decays over exactly those 60 steps. Replay steps later reuse a
    gap's personal learning rate without advancing it.
    """

    missing = [name for name in REQUIRED_TRAINER_PRIMITIVES
               if not callable(getattr(trainer, name, None))]
    if missing:
        raise RuntimeModeError(
            "the pinned Trainer primitives %r are unavailable; the real path may not "
            "fall back to approximate behaviour" % (missing,))

    mode = assert_supported_runtime(trainer.args)
    raw_loader = trainer.get_train_dataloader()
    prepared_model, prepared_loader = trainer._prepare_for_training(
        max_steps=max_steps, train_dataloader=raw_loader,
        resume_from_checkpoint=None)
    if prepared_model is None or prepared_loader is None:
        raise RuntimeModeError(
            "Trainer._prepare_for_training returned no prepared model/dataloader; "
            "ARR must use the returned objects, not trainer.model")

    hooks = PinnedRuntimeHooks(
        trainer=trainer, prepared_model=prepared_model,
        accelerator=trainer.accelerator, optimizer=trainer.optimizer,
        lr_scheduler=trainer.lr_scheduler)
    return PinnedRuntime(
        trainer=trainer, preparation_mode=mode, max_steps=max_steps,
        prepared_model=prepared_model, prepared_dataloader=prepared_loader,
        optimizer=trainer.optimizer, lr_scheduler=trainer.lr_scheduler,
        accelerator=trainer.accelerator, hooks=hooks)


class TracingCollator:
    """Wraps the original collator to carry the source id alongside the batch.

    The wrapper reads ``id`` from the feature without mutating it, delegates the
    untouched feature list, and attaches the id to the RETURNED batch under a
    private key. The consumer pops that key from the same batch, so an id can never
    be associated with a different batch under prefetching. The delegate's tensors
    are unchanged, and nothing named ``id`` or ``split`` reaches the model.
    """

    def __init__(self, delegate: Any, id_key: str = "id"):
        self.delegate = delegate
        self.id_key = id_key
        self.captured_ids: list[Any] = []

    def __call__(self, features):
        if len(features) != 1:
            raise RuntimeModeError(
                "ID tracing is only reviewed for single-example microbatches "
                "(per_device_train_batch_size=1); got %d features. Packing, Liger "
                "and multi-example batching are out of scope." % (len(features),))
        value = features[0].get(self.id_key)
        if value is None:
            raise RuntimeModeError(
                "feature carries no %r. Set remove_unused_columns=False so the "
                "SFTTrainer mapping's id survives to collation." % (self.id_key,))
        self.captured_ids.append(value)

        batch = self.delegate(features)
        batch[TRACE_KEY] = value
        return batch
