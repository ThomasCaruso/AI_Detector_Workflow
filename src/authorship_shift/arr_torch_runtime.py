"""Torch-side wiring for the ARR run, and the pure pieces that configure it.

The design goal is that nothing decidable without a GPU lives behind a torch
import. So the SFTConfig field set, the personal per-update token vector, the
Gate F comparison, the frozen replay block source and atomic artifact writing are
all plain Python and unit-tested here. Only :func:`build_runtime` and the adapter
classes it returns touch torch, and they import it lazily inside the call.

The vanilla path in ``research/lora/train_personal_qlora.py`` is the source of
truth. This module reuses its ``SFTTrainer`` construction so the sampler, collator,
completion-only masks, optimizer and scheduler are the historical objects rather
than reimplementations. ARR then drives stepping from a pre-compiled timeline.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from authorship_shift.arr_executor import (
    FROZEN_MAX_GRAD_NORM,
    PersonalMicrobatch,
    ReplayMicrobatch,
)
from authorship_shift.arr_training import GRAD_ACCUM, N_PERSONAL_UPDATES


# --- vanilla SFTConfig parity ---------------------------------------------

def sft_config_kwargs(config: dict[str, Any], *, bf16: bool) -> dict[str, Any]:
    """The exact SFTConfig field set the frozen vanilla trainer builds.

    Kept as a pure dict so parity with ``train_personal_qlora.execute`` is
    testable without TRL installed. ``max_grad_norm`` is stated explicitly rather
    than left to the default, because B04 makes the clipping bound part of the
    execution contract for both personal and replay steps.
    """

    training = config["training"]
    return {
        "output_dir": str(config["output_dir"]),
        "max_length": int(training["max_length"]),
        "learning_rate": float(training["learning_rate"]),
        "num_train_epochs": float(training["num_train_epochs"]),
        "per_device_train_batch_size": int(training["per_device_train_batch_size"]),
        "gradient_accumulation_steps": int(training["gradient_accumulation_steps"]),
        "gradient_checkpointing": bool(training.get("gradient_checkpointing", True)),
        "completion_only_loss": True,
        "max_grad_norm": FROZEN_MAX_GRAD_NORM,
        "bf16": bool(bf16),
        "fp16": not bool(bf16),
        "eval_strategy": "no",
        "save_strategy": "epoch",
        "logging_steps": 5,
        "seed": int(training["seed"]),
        "report_to": "none",
    }


# --- personal per-update token vector -------------------------------------

def validate_personal_token_vector(vector: Sequence[int], consumption_total: int) -> None:
    """Reject a fabricated or unbalanced per-update token vector.

    The vector must be measured, one entry per personal optimizer update, each
    entry already aggregating that update's two microbatches. Floor-dividing a
    total across 60 updates destroys the remainder and the real variation, so a
    fabricated vector fails the sum check here rather than silently skewing the
    replay budget.
    """

    if len(vector) != N_PERSONAL_UPDATES:
        raise ValueError(
            "personal token vector must have exactly %d entries, one per personal "
            "optimizer update; got %d" % (N_PERSONAL_UPDATES, len(vector)))
    bad = [i for i, n in enumerate(vector) if not isinstance(n, int) or n <= 0]
    if bad:
        raise ValueError(
            "every per-update loss-bearing count must be a positive int; offending "
            "update indices (0-based): %r" % (bad[:5],))
    total = sum(vector)
    if total != consumption_total:
        raise ValueError(
            "personal token vector sums to %d but the independently recorded "
            "120-microbatch consumption total is %d; never infer per-update counts "
            "by floor-dividing a total" % (total, consumption_total))


def personal_token_vector_from_trace(trace: Iterable[dict[str, Any]]) -> list[int]:
    """Build the 60-entry vector from the recorded consumption trace.

    Each update contributes exactly ``GRAD_ACCUM`` microbatch rows; anything else
    means the trace is incomplete and the vector would be wrong.
    """

    buckets: dict[int, list[int]] = {}
    for row in trace:
        k = int(row["personal_optimizer_update_index"])
        buckets.setdefault(k, []).append(int(row["loss_bearing_tokens"]))
    missing = [k for k in range(1, N_PERSONAL_UPDATES + 1) if k not in buckets]
    if missing:
        raise ValueError("trace is missing personal updates %r" % (missing[:5],))
    wrong = {k: len(v) for k, v in buckets.items() if len(v) != GRAD_ACCUM}
    if wrong:
        raise ValueError(
            "every personal update must contribute exactly %d microbatch rows; "
            "offending updates: %r" % (GRAD_ACCUM, sorted(wrong.items())[:5]))
    return [sum(buckets[k]) for k in range(1, N_PERSONAL_UPDATES + 1)]


# Gate F comparison lives ONLY in authorship_shift.arr_gatef. The legacy
# compare_gate_f / GateFContract / validate_gate_f_report here formed a
# second, weaker implementation with a different field set and an external
# tolerance contract. They are DELETED so exactly one comparator exists.


# --- frozen replay blocks --------------------------------------------------

def _as_flat_list(values) -> list:
    """Flatten a raw list or a batched tensor/sequence down to one sequence."""

    tolist = getattr(values, "tolist", None)
    if callable(tolist):
        values = tolist()
    seq = list(values)
    while seq and isinstance(seq[0], (list, tuple)):
        if len(seq) != 1:
            raise ValueError("expected batch size 1; got %d rows" % (len(seq),))
        seq = list(seq[0])
    return seq


def shifted_loss_bearing_count(labels) -> int:
    """Valid shifted targets: labels[1:] != -100.

    Accepts either a raw Python list or a batched ``[1, seq]`` tensor, because the
    same count is needed before collation (from the frozen manifest) and after it
    (from the model-facing batch). Recomputed from the labels themselves rather
    than trusted from a manifest, since a manifest that disagrees with its own data
    would silently move rho.
    """

    return sum(1 for x in _as_flat_list(labels)[1:] if x != -100)


def build_replay_payload(block: dict) -> dict:
    """A single replay block as a MODEL-READY batch.

    Returns batch-size-one ``torch.long`` tensors of shape ``[1, seq]``, because
    the adapter slices ``labels[..., 1:]`` and the model needs batched integer
    tensors. An earlier revision returned flat Python lists, which meant the very
    first replay microbatch would have raised.

    The conversion is deterministic and consumes no RNG: it is a straight
    ``torch.tensor`` construction from the frozen block. Labels are carried through
    byte-for-byte, so the frozen loss mask -- including any deterministic final-block
    shortening -- survives exactly. No generic collator is allowed to rewrite them.

    IMPORT-SAFE FALLBACK, not production semantics: when torch is not installed this
    returns flat copied Python lists instead, purely so torch-free planning code and
    test doubles stay importable and executable. The real executable path requires
    torch and always receives ``[1, seq]`` tensors; flat lists would raise in the
    adapter's ``labels[..., 1:]`` slice, which is exactly the defect that made this
    function return tensors in the first place.
    """

    try:
        import torch
    except ImportError:
        torch = None

    for key in ("input_ids", "attention_mask", "labels"):
        if key not in block:
            raise ValueError("replay block %r is missing %r"
                             % (block.get("block_id"), key))
    ids = _as_flat_list(block["input_ids"])
    mask = _as_flat_list(block["attention_mask"])
    labels = _as_flat_list(block["labels"])
    n = len(ids)
    if len(mask) != n or len(labels) != n:
        raise ValueError("replay block %r has ragged fields" % (block.get("block_id"),))

    if torch is None:
        return {"input_ids": list(ids), "attention_mask": list(mask),
                "labels": list(labels)}

    return {
        "input_ids": torch.tensor([ids], dtype=torch.long),
        "attention_mask": torch.tensor([mask], dtype=torch.long),
        "labels": torch.tensor([labels], dtype=torch.long),
    }


def block_token_sha256(block: dict) -> str:
    payload = json.dumps([list(block["input_ids"]), list(block["labels"])],
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_replay_manifest(manifest: dict, require_hashes: bool = False) -> dict:
    """Authenticate the frozen replay manifest before any execution.

    Checks that every referenced block exists and carries real data, that
    recomputed shifted counts equal the declared counts, that declared source
    intervals do not overlap, and -- when required -- that block token digests
    match.
    """

    blocks = manifest.get("blocks")
    if not isinstance(blocks, dict) or not blocks:
        raise ValueError("replay manifest carries no block data; a manifest of "
                         "counts alone cannot be executed")
    groups = manifest.get("groups", [])
    for gi, group in enumerate(groups):
        ids = list(group.get("blocks", []))
        counts = [int(c) for c in group.get("loss_bearing_tokens", [])]
        if len(ids) != 2 or len(counts) != 2:
            raise ValueError("group %d must reference exactly two blocks and two "
                             "counts" % (gi,))
        if len(set(ids)) != 2:
            raise ValueError("group %d references the same block twice; each "
                             "microbatch takes a distinct block" % (gi,))
        for bid, declared in zip(ids, counts):
            if bid not in blocks:
                raise ValueError("group %d references missing block %r" % (gi, bid))
            block = blocks[bid]
            for key in ("input_ids", "attention_mask", "labels"):
                if key not in block:
                    raise ValueError("replay block %r is missing %r" % (bid, key))
            width = len(_as_flat_list(block["input_ids"]))
            if (len(_as_flat_list(block["attention_mask"])) != width
                    or len(_as_flat_list(block["labels"])) != width):
                raise ValueError("replay block %r has ragged fields" % (bid,))
            # Counted from the raw frozen labels, so authentication needs no torch.
            actual = shifted_loss_bearing_count(block["labels"])
            if actual != declared:
                raise ValueError(
                    "block %r recomputed shifted loss-bearing count %d does not "
                    "match the declared %d" % (bid, actual, declared))
            if declared <= 0:
                raise ValueError("block %r must be non-empty" % (bid,))

    intervals = []
    for bid, block in blocks.items():
        span = block.get("source_interval")
        if span is not None:
            intervals.append((int(span[0]), int(span[1]), bid))
    intervals.sort()
    for (a0, a1, aid), (b0, b1, bid) in zip(intervals, intervals[1:]):
        if b0 < a1:
            raise ValueError("source token intervals overlap between %r and %r"
                             % (aid, bid))

    if require_hashes:
        for bid, block in blocks.items():
            declared = block.get("token_sha256")
            if declared is None:
                raise ValueError("block %r has no token_sha256" % (bid,))
            actual = block_token_sha256(block)
            if actual != declared:
                raise ValueError("block %r token hash mismatch: recomputed %s"
                                 % (bid, actual))
    return manifest


class FrozenReplayBlockSource:
    """Emits replay microbatches, each carrying one real block payload.

    Deterministic by construction: the manifest fixes block order and per-block
    loss-bearing counts, so nothing is sampled at run time. It carries its own
    generator label purely so the artifact can record that replay never drew from
    the personal sampler's RNG.
    """

    def __init__(self, manifest: dict[str, Any],
                 generator_label: str = "replay-generator",
                 require_hashes: bool = False):
        validate_replay_manifest(manifest, require_hashes=require_hashes)
        self.manifest = manifest
        self.generator_label = generator_label
        self.draws_from_personal_sampler = False
        self.nominal_capacity = int(manifest["nominal_capacity"])
        self._blocks = manifest["blocks"]
        # (block_id, declared_count) in frozen order. Tensors are built lazily at
        # consumption so that manifest authentication stays torch-free.
        self._queue: list[tuple] = []
        for group in manifest["groups"]:
            for bid, declared in zip(group["blocks"], group["loss_bearing_tokens"]):
                self._queue.append((bid, int(declared)))
        self._index = 0

    def next_microbatch(self) -> ReplayMicrobatch:
        if self._index >= len(self._queue):
            raise ValueError(
                "frozen replay block source exhausted after %d microbatches; the "
                "timeline asked for more replay than the manifest contains"
                % (len(self._queue),))
        bid, declared = self._queue[self._index]
        self._index += 1
        payload = build_replay_payload(self._blocks[bid])
        executed = shifted_loss_bearing_count(payload["labels"])
        if executed != declared:
            raise ValueError(
                "replay block %r produced %d loss-bearing targets after collation "
                "but the frozen plan specifies %d" % (bid, executed, declared))
        return ReplayMicrobatch(block_ids=(bid,), loss_bearing_tokens=declared,
                                nominal_capacity=self.nominal_capacity,
                                payload=payload)

    @property
    def draws(self) -> int:
        return self._index

    rng_draws = draws


# GateFContract and validate_gate_f_report were DELETED here in round 8. The
# tolerance is no longer supplied by an external contract artifact: it is the
# user-authorized precommitment held in authorship_shift.arr_gatef, which is
# also the only report validator.


def authenticate_digest(path: Path | str, expected_sha256: str | None) -> str:
    """Recompute a file digest and compare. Never trust a supplied string alone."""

    target = Path(path)
    if not target.exists():
        raise FileNotFoundError("cannot authenticate absent file: %s" % (target,))
    actual = hashlib.sha256(target.read_bytes()).hexdigest()
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError("digest mismatch for %s: expected %s, recomputed %s"
                         % (target, expected_sha256, actual))
    return actual


# --- atomic, authenticated artifact writing --------------------------------

class AtomicJsonWriter:
    """Write JSON via a temp file and an atomic replace, returning its digest.

    A half-written Gate F artifact is worse than none, and an artifact silently
    overwritten by a rerun destroys the audit trail, so clobbering is refused
    unless explicitly allowed.
    """

    def write(self, path: Path | str, payload: Any, *, overwrite: bool = False) -> str:
        target = Path(path)
        if target.exists() and not overwrite:
            raise FileExistsError(
                "%s already exists; refusing to overwrite an artifact" % (target,))
        target.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(payload, indent=1, sort_keys=False)  # may raise TypeError
        fd, tmp = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, target)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        return hashlib.sha256(target.read_bytes()).hexdigest()


class AtomicCheckpointWriter:
    """Save to a temp sibling, hash, manifest, then atomically rename.

    ``save_model`` writing straight into the final directory can leave a partial
    or clobbered checkpoint if it fails midway, which would be indistinguishable
    from a complete one later.
    """

    def __init__(self, save_fn, root: Path | str, json_writer: "AtomicJsonWriter" = None):
        self.save_fn = save_fn
        self.root = Path(root)
        self.json_writer = json_writer or AtomicJsonWriter()

    def target_for(self, personal_update: int, total_optimizer_step: int) -> Path:
        return self.root / ("checkpoint-personal%02d-step%03d"
                            % (personal_update, total_optimizer_step))

    def write(self, personal_update: int, total_optimizer_step: int) -> dict:
        final = self.target_for(personal_update, total_optimizer_step)
        if final.exists():
            raise FileExistsError(
                "refusing to clobber an existing checkpoint: %s" % (final,))
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=str(self.root), suffix=".tmp"))
        try:
            self.save_fn(str(tmp))
            digests = {}
            for path in sorted(tmp.rglob("*")):
                if path.is_file():
                    digests[str(path.relative_to(tmp)).replace("\\", "/")] = \
                        hashlib.sha256(path.read_bytes()).hexdigest()
            manifest = {"personal_update": personal_update,
                        "total_optimizer_step": total_optimizer_step,
                        "file_sha256": digests}
            self.json_writer.write(tmp / "checkpoint_manifest.json", manifest)
            if final.exists():
                raise FileExistsError(
                    "checkpoint target appeared during save: %s" % (final,))
            os.replace(str(tmp), str(final))
            return manifest
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise


# --- torch-dependent adapters ---------------------------------------------

@dataclass
class TorchRuntime:
    """Everything the executor needs, built from the vanilla trainer."""

    model: Any
    optimizer: Any
    personal_source: Any
    clip_grad_fn: Any
    trainer: Any
    tokenizer: Any


class VanillaPersonalSource:
    """Yields personal microbatches from the Trainer's own prepared dataloader.

    The unit id travels ON the batch under a private key attached by
    :class:`~authorship_shift.arr_trainer_integration.TracingCollator`, and is popped
    from that same batch here. An earlier revision asked the collator for its "last
    id", which associates the wrong id as soon as anything prefetches.
    """

    def __init__(self, dataloader, epochs: int = 2):
        self.dataloader = dataloader
        self.epochs = epochs
        self.rng_draws = 0
        self.emitted: list[PersonalMicrobatch] = []
        self._iter = None
        self._epoch = 0
        self._pos = 0

    def _advance_epoch(self) -> None:
        self._epoch += 1
        if self._epoch > self.epochs:
            raise ValueError("personal source exhausted after %d epochs" % (self.epochs,))
        self._iter = iter(self.dataloader)
        self._pos = 0

    def next_microbatch(self) -> PersonalMicrobatch:
        from authorship_shift.arr_trainer_integration import TRACE_KEY

        if self._iter is None:
            self._advance_epoch()
        try:
            batch = next(self._iter)
        except StopIteration:
            self._advance_epoch()
            batch = next(self._iter)

        if not hasattr(batch, "pop") or TRACE_KEY not in batch:
            raise ValueError(
                "batch carries no TRACE_KEY (%s). Enable TracingCollator and set "
                "remove_unused_columns=False; a null trace id would make the Gate F "
                "trace vacuous." % (TRACE_KEY,))
        unit_id = batch.pop(TRACE_KEY)

        mb = PersonalMicrobatch(unit_or_source_id=unit_id, epoch=self._epoch,
                                within_epoch_position=self._pos, payload=batch)
        self._pos += 1
        self.rng_draws += 1
        self.emitted.append(mb)
        return mb


def count_completion_targets(labels: Any) -> int:
    """Valid shifted labels, matching the Trainer's num_items_in_batch count."""

    shifted = labels[..., 1:]
    return int((shifted != -100).sum().item())


# TorchModelAdapter was DELETED in round 7. It exposed ``kl_term`` while the
# executor called ``kl_sum``, so it could never have been driven at all, and it ran
# a second adapted forward inside its KL path and returned a mean. The canonical
# replacement is ``authorship_shift.arr_personal_loss.TorchPersonalAdapter``.


def make_clip_grad_fn(model: Any, max_grad_norm: float = FROZEN_MAX_GRAD_NORM):
    """Clip trainable parameters, returning the PRE-clip total norm."""

    def _clip() -> float:
        import torch

        params = [p for p in model.parameters() if p.requires_grad]
        return float(torch.nn.utils.clip_grad_norm_(params, max_grad_norm))

    return _clip
