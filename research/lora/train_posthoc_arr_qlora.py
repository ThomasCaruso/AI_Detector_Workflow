"""Post-hoc ARR entry point. Separate from the historical personal trainer.

``train_personal_qlora.py`` is the frozen vanilla path that produced Experiments
B, C and D. Nothing here modifies it: the dataset contract, prompt rendering and
config loading are imported from it, so the ARR arm is checked by exactly the same
code rather than a reimplementation that could drift. Its ``SFTTrainer`` is also
what builds the sampler, completion-only collator, optimizer and scheduler, so
personal example order is the historical order by construction.

What differs from vanilla, and only this:

* a KL penalty toward the frozen base behaviour on personal completions;
* interleaved next-token replay in the 59 internal gaps between personal updates.

Both are one bundled treatment -- ARR_BUNDLE -- and this file does not decompose
them.

Modes:

``--dry-run`` (default)
    Contract checks, plan compilation and arithmetic verification. No torch.

``--gate-f``
    beta = 0, rho = 0 equivalence run against the vanilla execution contract,
    emitting the 120-row consumption trace, the 60-entry personal token vector,
    the LR table and the comparison report. This is what licenses reuse of the
    frozen D-control adapter.

``--execute``
    The ARR run itself. Guarded: refuses unless the protocol is frozen, Gate F
    has passed, and the frozen replay manifest is present.

Both torch modes fail closed on genuinely absent externals -- missing dataset,
manifest, frozen protocol or Gate F approval -- and nothing else.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from authorship_shift.arr_executor import (  # noqa: E402
    FROZEN_MAX_GRAD_NORM,
    PROTOCOL_BOUND_ACCUMULATION_NORMALIZATION,
    ArrExecutor,
)
from authorship_shift.arr_gatef import (  # noqa: E402
    GateFEvidence,
    build_gate_f_report,
    validate_gate_f_report,
)
from authorship_shift.arr_torch_runtime import (  # noqa: E402
    AtomicCheckpointWriter,
    AtomicJsonWriter,
    FrozenReplayBlockSource,
    VanillaPersonalSource,
    authenticate_digest,
    make_clip_grad_fn,
    personal_token_vector_from_trace,
    sft_config_kwargs,
    validate_personal_token_vector,
    validate_replay_manifest,
)
from authorship_shift.arr_personal_loss import TorchPersonalAdapter  # noqa: E402
from authorship_shift.arr_trainer_integration import (  # noqa: E402
    TracingCollator,
    prepare_pinned_runtime,
)
from authorship_shift.arr_logging import ArrTrainingLogger  # noqa: E402
from authorship_shift.arr_training import (  # noqa: E402
    BLOCK_LEN,
    N_PERSONAL_UPDATES,
    N_REPLAY_GAPS,
    RHO_BAND,
    bresenham_replay_placement,
    build_optimizer_timeline,
    checkpoint_plan,
    personal_lr,
    plan_replay,
    verify_replay_plan,
)
from authorship_shift.lora_data import load_jsonl  # noqa: E402

# Imported, never modified: the ARR arm is validated by the vanilla contract code.
from train_personal_qlora import (  # noqa: E402
    build_training_rows,
    expected_experiment_id_for,
    load_config,
    serializer_version_for,
    verify_train_dataset,
)


class ArrPreconditionError(RuntimeError):
    """A protocol precondition for running ARR is not satisfied."""


def compile_plan(personal_token_vector, consumption_total: int,
                 target_rho: float = 1.0) -> dict[str, Any]:
    """Compile and verify the replay plan and optimizer timeline.

    Takes the measured 60-entry per-update token vector, never a total to be
    divided: floor-dividing would drop the remainder and flatten the real
    variation, skewing every downstream rho figure.
    """

    vector = [int(n) for n in personal_token_vector]
    validate_personal_token_vector(vector, consumption_total=consumption_total)

    plan = plan_replay(personal_tokens=sum(vector), target_rho=target_rho)
    report = verify_replay_plan(plan, raise_on_fail=False)
    if not report["all_pass"]:
        raise ArrPreconditionError(
            "replay plan failed pre-training verification: %r" % (report,))

    placement = bresenham_replay_placement(len(plan.groups))
    timeline = build_optimizer_timeline(placement, vector, plan.group_tokens)
    return {
        "plan": plan,
        "verification": report,
        "placement": placement,
        "timeline": timeline,
        "checkpoints": checkpoint_plan(timeline),
        "personal_token_vector": vector,
    }


def _load_vector(path: Path | None) -> tuple[list[int], int]:
    if path is None:
        raise ArrPreconditionError(
            "--personal-token-vector is required: the replay plan cannot be compiled "
            "without the measured 60-entry per-update loss-bearing counts")
    if not path.exists():
        raise ArrPreconditionError("personal token vector not found: %s" % (path,))
    payload = json.loads(path.read_text(encoding="utf-8"))
    vector = [int(n) for n in payload["personal_token_vector"]]
    total = int(payload["consumption_total"])
    validate_personal_token_vector(vector, consumption_total=total)
    return vector, total


def _trainable_snapshot_fn(model):
    """Flattened trainable parameters, for Gate F parameter evidence."""

    def _snapshot():
        return {name: [float(v) for v in param.detach().flatten().tolist()]
                for name, param in model.named_parameters()
                if param.requires_grad}

    return _snapshot


def _build_trainer(config: dict[str, Any], examples):
    """Seed, then construct the vanilla SFTTrainer. SHARED by both Gate F sides.

    Seeding happens before the base model is loaded and before the LoRA adapter is
    created, so both Gate F captures start from byte-identical adapter
    initialization and identical sampler state. Seeding after construction would
    leave the two sides with different initial adapters and make any comparison
    between them meaningless.

    This function deliberately does NOT prepare a pinned ARR runtime: the vanilla
    capture must let ``Trainer.train`` do its own preparation, exactly as the frozen
    path does.
    """

    import hashlib

    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig, set_seed)
    from trl import SFTConfig, SFTTrainer

    seed = int(config["training"]["seed"])
    set_seed(seed)
    torch_rng = hashlib.sha256(
        bytes(torch.random.get_rng_state().tolist())).hexdigest()

    rows = build_training_rows(examples, serializer_version=serializer_version_for(config))
    # The same train-only assertion the vanilla trainer makes before constructing
    # a trainer; a non-train row must never reach the model.
    train_rows = [row for row in rows if row["split"] == "train"]
    if len(train_rows) != len(rows):
        raise ArrPreconditionError("non-train row reached trainer construction")
    rows = train_rows
    quant = config["quantization"]
    bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    compute_dtype = torch.bfloat16 if bf16 else torch.float16
    model_name = str(config["base_model"])
    revision = str(config["base_model_revision"])

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, revision=revision, device_map="auto", torch_dtype=compute_dtype,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=bool(quant.get("load_in_4bit", True)),
            bnb_4bit_quant_type=str(quant.get("bnb_4bit_quant_type", "nf4")),
            bnb_4bit_use_double_quant=bool(quant.get("bnb_4bit_use_double_quant", True)),
            bnb_4bit_compute_dtype=compute_dtype))
    model = prepare_model_for_kbit_training(model)

    lora = config["lora"]
    # remove_unused_columns=False is required for id tracing: without it
    # Trainer._remove_unused_columns drops `id` before the collator sees it and the
    # Gate F trace would be null on both sides. Set here rather than in the vanilla
    # parity helper so that helper keeps describing the frozen field set exactly.
    sft_kwargs = dict(sft_config_kwargs(config, bf16=bf16),
                      remove_unused_columns=False)
    trainer = SFTTrainer(
        model=model, processing_class=tokenizer,
        args=SFTConfig(**sft_kwargs),
        train_dataset=Dataset.from_list(rows),
        peft_config=LoraConfig(
            r=int(lora["r"]), lora_alpha=int(lora["lora_alpha"]),
            lora_dropout=float(lora["lora_dropout"]),
            target_modules=lora["target_modules"],
            bias=str(lora.get("bias", "none")),
            task_type=str(lora.get("task_type", "CAUSAL_LM"))))

    assert_trace_safe_dataloader_config(trainer.args)
    if hasattr(trainer, "data_collator"):
        trainer.data_collator = TracingCollator(trainer.data_collator)

    data_seed = getattr(trainer.args, "data_seed", None)
    return {
        "trainer": trainer,
        "tokenizer": tokenizer,
        "rows": rows,
        "seed_configuration": {
            "seed": seed,
            "torch_rng": torch_rng,
            "sampler": {"data_seed": int(data_seed) if data_seed is not None else seed,
                        "shuffle_source": "Trainer.get_train_dataloader",
                        "num_workers": int(getattr(trainer.args,
                                                   "dataloader_num_workers", 0))},
        },
    }


def _build_runtime(config: dict[str, Any], examples, beta: float):
    """Shared trainer construction, then the pinned ARR runtime around it.

    Preparation comes from the Trainer itself -- model/optimizer preparation, mixed
    precision, gradient checkpointing, the accelerator and the 60-step personal
    scheduler. ARR only decides when each prepared step runs.
    """

    built = _build_trainer(config, examples)
    trainer = built["trainer"]
    runtime = prepare_pinned_runtime(trainer, max_steps=N_PERSONAL_UPDATES)
    return {
        "trainer": trainer,
        "tokenizer": built["tokenizer"],
        "runtime": runtime,
        "seed_configuration": built["seed_configuration"],
        "model": runtime.prepared_model,
        "optimizer": runtime.optimizer,
        "accelerator": runtime.accelerator,
        "lr_scheduler": runtime.lr_scheduler,
        "personal_source": VanillaPersonalSource(runtime.prepared_dataloader, epochs=2),
        "adapter": TorchPersonalAdapter(runtime.prepared_model),
        "clip_grad_fn": runtime.hooks.clip,
        "logger": ArrTrainingLogger(beta=beta),
        "param_snapshot": _trainable_snapshot_fn(runtime.prepared_model),
    }


class VanillaObservation:
    """Observation-only instrumentation of an ordinary ``Trainer.train`` run.

    Nothing here changes the loss, the optimizer, the scheduler or the data. The
    wrapper around ``compute_loss`` pops the private trace key -- which vanilla never
    had -- records the batch, and delegates untouched. The per-update summed NLL is
    RECOVERED from the values the Trainer itself supplies:

        loss_microbatch = sum_microbatch / num_items_in_batch

    so ``sum_microbatch = loss * num_items_in_batch`` and the group sum is the sum of
    the two. That yields the same quantity the ARR executor logs as
    ``sft_nll_sum``, without computing anything a second time.

    If the pinned Trainer does not supply ``num_items_in_batch``, the summed NLL
    cannot be recovered observationally and this fails closed rather than emitting a
    differently-normalized number that Gate F would compare as if it matched.
    """

    def __init__(self, trainer, examples_per_epoch: int):
        self.trainer = trainer
        self.examples_per_epoch = max(1, int(examples_per_epoch))
        self.trace: list[dict[str, Any]] = []
        self.losses: list[float] = []
        self.learning_rates: list[float] = []
        self.parameter_snapshots: dict[str, Any] = {}
        self._group_sum = 0.0
        self._index = 0
        self._original_compute_loss = None

    # -- compute_loss wrapper ---------------------------------------------
    def _record(self, inputs, num_items_in_batch, loss_value) -> None:
        from authorship_shift.arr_executor import (_shifted_targets,
                                                   input_tensor_digest)
        from authorship_shift.arr_personal_loss import active_completion_tokens

        if num_items_in_batch is None:
            raise RuntimeError(
                "the pinned Trainer supplied no num_items_in_batch, so the vanilla "
                "per-update summed NLL cannot be recovered by observation alone. "
                "Gate F must not compare a differently-normalized loss series.")

        i = self._index
        self._index += 1
        labels = inputs.get("labels")
        targets = _shifted_targets(labels) if labels is not None else None
        self.trace.append({
            "epoch": 1 + i // self.examples_per_epoch,
            "within_epoch_position": i % self.examples_per_epoch,
            "unit_or_source_id": self._pending_id,
            "microbatch_index": i % 2,
            "global_microbatch_index": i,
            "accumulation_group_index": i // 2,
            "personal_optimizer_update_index": i // 2 + 1,
            "loss_bearing_tokens": (int(active_completion_tokens(labels))
                                    if labels is not None else None),
            "target_token_ids": targets,
            "completion_mask": ([0 if t == -100 else 1 for t in targets]
                                if targets is not None else None),
            "input_tensor_digest": input_tensor_digest(inputs),
        })

        if i % 2 == 0:
            self._group_sum = 0.0
            groups = getattr(self.trainer.optimizer, "param_groups", None)
            if groups:
                self.learning_rates.append(float(groups[0]["lr"]))
        self._group_sum += float(loss_value) * float(num_items_in_batch)
        if i % 2 == 1:
            self.losses.append(self._group_sum)

    def install(self) -> "VanillaObservation":
        trainer = self.trainer
        self._original_compute_loss = trainer.compute_loss
        self._pending_id = None
        observer = self

        def compute_loss(model, inputs, return_outputs=False,
                         num_items_in_batch=None, **kwargs):
            observer._pending_id = inputs.pop(TRACE_KEY, None)
            out = observer._original_compute_loss(
                model, inputs, return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch, **kwargs)
            loss = out[0] if isinstance(out, tuple) else out
            observer._record(inputs, num_items_in_batch, float(loss.detach()))
            return out

        trainer.compute_loss = compute_loss
        trainer.add_callback(_CheckpointSnapshotCallback(self))
        return self


class _CheckpointSnapshotCallback:
    """Captures trainable parameters at personal updates 30 and 60. Read-only."""

    def __init__(self, observer: VanillaObservation):
        self.observer = observer

    def on_step_end(self, args, state, control, **kwargs):
        step = int(getattr(state, "global_step", 0))
        if step in (30, 60):
            snapshot = _trainable_snapshot_fn(self.observer.trainer.model)()
            self.observer.parameter_snapshots["checkpoint_%d" % step] = snapshot
        return control


def _capture_evidence(role, config, examples, args, beta):
    """Produce ONE side of Gate F, by the execution path that role names.

    The two roles run genuinely different code. ``vanilla-capture`` calls
    ``Trainer.train`` -- the frozen path -- with observation-only instrumentation.
    ``arr-zero-capture`` drives :class:`ArrExecutor` at beta = 0 and rho = 0 through
    the pinned hooks. Both are pre-seeded identically by ``_build_trainer`` before
    the base model and the LoRA adapter exist. Producing both sides from the same
    executor would make the comparison self-referential, so each branch records the
    ``execution_path`` it actually took.
    """

    optimizer_hyperparameters = {
        "learning_rate": float(config["training"]["learning_rate"]),
        "max_grad_norm": FROZEN_MAX_GRAD_NORM,
        "gradient_accumulation_steps": 2}
    gate_f_timeline = build_optimizer_timeline([0] * N_REPLAY_GAPS,
                                               [1] * N_PERSONAL_UPDATES, [])

    if role == "vanilla-capture":
        built = _build_trainer(config, examples)
        trainer = built["trainer"]
        observer = VanillaObservation(
            trainer, examples_per_epoch=len(built["rows"])).install()
        trainer.train()
        if len(observer.trace) != 2 * N_PERSONAL_UPDATES:
            raise RuntimeError(
                "vanilla instrumentation observed %d microbatches, not %d; an "
                "incomplete vanilla trace cannot license Gate F"
                % (len(observer.trace), 2 * N_PERSONAL_UPDATES))
        missing_ck = [k for k in ("checkpoint_30", "checkpoint_60")
                      if k not in observer.parameter_snapshots]
        if missing_ck:
            raise RuntimeError(
                "vanilla parameter evidence is missing %r; Gate F requires both "
                "protocol checkpoints and must not substitute another criterion"
                % (missing_ck,))
        return GateFEvidence(
            role=role,
            execution_path=VANILLA_EXECUTION_PATH,
            trace=observer.trace,
            losses=observer.losses,
            learning_rates=observer.learning_rates,
            scheduler_step_indices=list(range(1, len(observer.losses) + 1)),
            optimizer_hyperparameters=optimizer_hyperparameters,
            seed_configuration=built["seed_configuration"],
            reference_forward_call_count=0,
            replay_call_count=0,
            checkpoint_semantics=checkpoint_plan(gate_f_timeline),
            preparation_evidence={"preparation_mode": "Trainer.train",
                                  "instrumentation": "observation_only",
                                  "loss_sum_recovered_from": "num_items_in_batch"},
            parameter_snapshots=observer.parameter_snapshots)

    if role != "arr-zero-capture":
        raise ArrPreconditionError(
            "unknown Gate F capture role %r" % (role,))

    rt = _build_runtime(config, examples, beta=beta)
    executor = ArrExecutor(
        model=rt["adapter"], optimizer=rt["optimizer"], timeline=gate_f_timeline,
        beta=beta,
        personal_source=rt["personal_source"], replay_source=None,
        checkpoint_writer=None,
        accumulation_normalization=PROTOCOL_BOUND_ACCUMULATION_NORMALIZATION,
        hooks=rt["runtime"].hooks, logger=rt["logger"],
        trainable_param_snapshot=rt.get("param_snapshot"))
    executor.run()

    losses = [g["sft_nll_sum"] for g in executor.group_log if g["type"] == "PERSONAL"]
    lrs = [g["learning_rate"] for g in executor.group_log if g["type"] == "PERSONAL"]
    return GateFEvidence(
        role=role,
        execution_path=ARR_ZERO_EXECUTION_PATH,
        trace=executor.personal_consumption_trace,
        losses=losses,
        learning_rates=lrs,
        scheduler_step_indices=list(range(1, executor.personal_scheduler_steps + 1)),
        optimizer_hyperparameters=optimizer_hyperparameters,
        seed_configuration=rt["seed_configuration"],
        reference_forward_call_count=executor.reference_forward_call_count,
        replay_call_count=executor.replay_microbatch_call_count,
        checkpoint_semantics=checkpoint_plan(gate_f_timeline),
        preparation_evidence=rt["runtime"].evidence(),
        # Captured AT the checkpoint boundaries by the executor, not re-read at the
        # end of the run: an end-of-run read cannot show state at update 30.
        parameter_snapshots=executor.parameter_snapshots)


def run_gate_f(config, manifest, examples, dataset_path, args) -> int:
    """One of three roles: vanilla capture, ARR-zero capture, or compare.

    A capture writes only its own side. Only ``compare`` can emit all_pass, and only
    from two authenticated evidence files.
    """

    out_dir = Path(args.artifact_dir) if args.artifact_dir else None
    if out_dir is None:
        raise ArrPreconditionError("--artifact-dir is required for --gate-f")
    role = args.gate_f_role
    if role not in ("vanilla-capture", "arr-zero-capture", "compare"):
        raise ArrPreconditionError(
            "--gate-f-role must be vanilla-capture, arr-zero-capture or compare")
    writer = AtomicJsonWriter()

    if role == "compare":
        if not args.vanilla_evidence or not args.arr_evidence:
            raise ArrPreconditionError(
                "compare requires --vanilla-evidence and --arr-evidence; a single "
                "capture is never a Gate F result")
        authenticate_digest(Path(args.vanilla_evidence), args.vanilla_evidence_sha256)
        authenticate_digest(Path(args.arr_evidence), args.arr_evidence_sha256)
        van = GateFEvidence.from_dict(
            json.loads(Path(args.vanilla_evidence).read_text(encoding="utf-8")))
        arr = GateFEvidence.from_dict(
            json.loads(Path(args.arr_evidence).read_text(encoding="utf-8")))
        report = build_gate_f_report(van, arr)
        validate_gate_f_report(report)
        digest = writer.write(out_dir / "gate_f_report.json", report)
        print(json.dumps({"mode": "gate-f", "role": role,
                          "all_pass": report["all_pass"],
                          "artifact_sha256": digest}, indent=1))
        return 0 if report["all_pass"] else 1

    verify_train_dataset(dataset_path, manifest, examples,
                         expected_experiment_id=expected_experiment_id_for(config))
    evidence = _capture_evidence(role, config, examples, args, beta=0.0)
    digest = writer.write(out_dir / ("gate_f_evidence_%s.json" % role),
                          evidence.to_dict())
    print(json.dumps({"mode": "gate-f", "role": role, "all_pass": None,
                      "artifact_sha256": digest,
                      "note": "a single capture is never a Gate F result; run "
                              "--gate-f-role compare with both evidence files"},
                     indent=1))
    return 0


def execute(config: dict[str, Any], manifest: dict[str, Any], examples,
            dataset_path: Path, args: argparse.Namespace) -> int:
    """The ARR run. Fails closed on absent preconditions, never on a placeholder."""

    if not args.protocol_file or not args.protocol_frozen_sha256:
        raise ArrPreconditionError(
            "--protocol-file and --protocol-frozen-sha256 are both required: a bare "
            "digest string authenticates nothing, so the frozen protocol file must "
            "be present and rehashed here")
    authenticate_digest(Path(args.protocol_file), args.protocol_frozen_sha256)

    if not args.gate_f_report:
        raise ArrPreconditionError(
            "--gate-f-report is required: Gate F licenses reuse of the frozen "
            "D-control adapter and must have passed before ARR trains")
    if not args.gate_f_report_sha256:
        raise ArrPreconditionError(
            "--gate-f-report-sha256 is required: an unauthenticated Gate F report "
            "is just a JSON file claiming it passed")
    gate_f = Path(args.gate_f_report)
    authenticate_digest(gate_f, args.gate_f_report_sha256)
    report = json.loads(gate_f.read_text(encoding="utf-8"))
    validate_gate_f_report(report)
    if not report.get("all_pass"):
        raise ArrPreconditionError("Gate F report does not record all_pass=true")

    if not args.replay_manifest:
        raise ArrPreconditionError("--replay-manifest is required for --execute")
    if not args.replay_manifest_sha256:
        raise ArrPreconditionError("--replay-manifest-sha256 is required")
    replay_path = Path(args.replay_manifest)
    authenticate_digest(replay_path, args.replay_manifest_sha256)

    out_dir = Path(args.artifact_dir) if args.artifact_dir else None
    if out_dir is None:
        raise ArrPreconditionError("--artifact-dir is required for --execute")
    if args.personal_token_vector:
        authenticate_digest(Path(args.personal_token_vector),
                            args.personal_token_vector_sha256)

    verify_train_dataset(dataset_path, manifest, examples,
                         expected_experiment_id=expected_experiment_id_for(config))
    vector, total = _load_vector(Path(args.personal_token_vector))
    compiled = compile_plan(vector, total, args.rho)

    replay_manifest = validate_replay_manifest(
        json.loads(replay_path.read_text(encoding="utf-8")), require_hashes=True)
    rt = _build_runtime(config, examples, beta=args.beta)
    writer = AtomicJsonWriter()

    checkpoint_writer = AtomicCheckpointWriter(
        save_fn=lambda tmp_dir: rt["trainer"].save_model(tmp_dir),
        root=out_dir, json_writer=writer)

    executor = ArrExecutor(
        model=rt["adapter"], optimizer=rt["optimizer"],
        timeline=compiled["timeline"], beta=args.beta,
        personal_source=rt["personal_source"],
        replay_source=FrozenReplayBlockSource(replay_manifest, require_hashes=True),
        checkpoint_writer=checkpoint_writer,
        accumulation_normalization=PROTOCOL_BOUND_ACCUMULATION_NORMALIZATION,
        max_grad_norm=FROZEN_MAX_GRAD_NORM,
        hooks=rt["runtime"].hooks, logger=rt["logger"],
        trainable_param_snapshot=rt.get("param_snapshot"))
    executor.run()

    executed_rho = executor.replay_tokens_consumed / total

    hashes = {
        "optimizer_timeline": writer.write(
            out_dir / "arr_optimizer_timeline.json",
            {"rows": [r.as_row() for r in compiled["timeline"]],
             "group_log": executor.group_log}),
        "consumption_trace": writer.write(
            out_dir / "arr_personal_consumption_trace.json",
            {"rows": executor.personal_consumption_trace}),
        "rkl": writer.write(out_dir / "arr_rkl_report.json", executor.rkl.report()),
        "training_log": writer.write(out_dir / "arr_training_log.json",
                                     {"entries": rt["logger"].entries}),
        "run_summary": writer.write(out_dir / "arr_run_summary.json", {
            "beta": args.beta, "rho_target": args.rho,
            # Compiled value kept for provenance; the executed value is what the run
            # actually consumed, and the boolean is the comparison of the two.
            "realized_rho": compiled["verification"]["realized_rho"],
            "realized_rho_executed": executed_rho,
            "realized_rho_verified_against_executor": (
                executor.replay_tokens_consumed
                == compiled["verification"]["replay_loss_bearing_tokens"]),
            "replay_tokens_consumed": executor.replay_tokens_consumed,
            "total_optimizer_steps": executor.total_optimizer_step,
            "checkpoints": compiled["checkpoints"],
            "protocol_frozen_sha256": args.protocol_frozen_sha256}),
    }
    print(json.dumps({"mode": "execute", "artifact_hashes": hashes}, indent=1))
    return 0


def dry_run(config: dict[str, Any], manifest: dict[str, Any], examples,
            dataset_path: Path, args: argparse.Namespace) -> int:
    verify_train_dataset(dataset_path, manifest, examples,
                         expected_experiment_id=expected_experiment_id_for(config))
    rows = build_training_rows(examples, serializer_version=serializer_version_for(config))
    print("dataset_valid=true")
    print(f"experiment={manifest['experiment_id']}")
    print(f"train_examples={len(examples)}")
    print(f"prepared_prompt_completion_rows={len(rows)}")
    print("holdout_loaded=false")
    print(f"base_model={config['base_model']}")
    print(f"base_model_revision={config['base_model_revision']}")
    print(f"beta={args.beta}")
    print(f"rho_tokens_target={args.rho}")
    print(f"replay_block_len={BLOCK_LEN}")
    print(f"accumulation_normalization={PROTOCOL_BOUND_ACCUMULATION_NORMALIZATION.value}")
    print(f"max_grad_norm={FROZEN_MAX_GRAD_NORM}")

    if args.personal_token_vector:
        vector, total = _load_vector(Path(args.personal_token_vector))
        compiled = compile_plan(vector, total, args.rho)
        v = compiled["verification"]
        print(f"personal_token_vector_entries={len(vector)}")
        print(f"personal_loss_bearing_tokens={total}")
        print(f"replay_groups={v['group_count']}")
        print(f"replay_loss_bearing_tokens={v['replay_loss_bearing_tokens']}")
        print(f"realized_rho={v['realized_rho']:.6f}")
        print(f"rho_band={list(RHO_BAND)}")
        print(f"total_optimizer_steps={len(compiled['timeline'])}")
        print(f"checkpoints={compiled['checkpoints']}")
    else:
        print("replay_plan=not_compiled (pass --personal-token-vector)")

    print("mode=dry-run")
    print("model_download=false")
    print("gpu_required=false")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate, Gate-F, or execute the post-hoc ARR run. Separate "
                    "from the frozen vanilla personal trainer by design.")
    parser.add_argument("dataset", type=Path, nargs="?")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--rho", type=float, default=1.00)
    parser.add_argument("--personal-token-vector", type=Path, default=None,
                        help="JSON with the measured 60-entry per-update loss-bearing "
                             "counts and the 120-microbatch consumption total")
    parser.add_argument("--replay-manifest", type=Path, default=None)
    parser.add_argument("--artifact-dir", type=Path, default=None)
    parser.add_argument("--gate-f", action="store_true", dest="gate_f")
    parser.add_argument("--gate-f-report", type=Path, default=None)
    parser.add_argument("--gate-f-report-sha256", default=None)
    parser.add_argument("--vanilla-evidence", type=Path, default=None)
    parser.add_argument("--vanilla-evidence-sha256", default=None)
    parser.add_argument("--arr-evidence", type=Path, default=None)
    parser.add_argument("--arr-evidence-sha256", default=None)
    parser.add_argument("--gate-f-role", default=None,
                        choices=["vanilla-capture", "arr-zero-capture", "compare"])
    parser.add_argument("--replay-manifest-sha256", default=None)
    parser.add_argument("--personal-token-vector-sha256", default=None)
    parser.add_argument("--protocol-file", type=Path, default=None)
    parser.add_argument("--protocol-frozen-sha256", default=None)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)

    if args.dataset is None or args.manifest is None:
        parser.error("dataset and --manifest are required")

    config = load_config(args.config)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    examples = load_jsonl(args.dataset)
    if args.gate_f:
        return run_gate_f(config, manifest, examples, args.dataset, args)
    if args.execute:
        return execute(config, manifest, examples, args.dataset, args)
    return dry_run(config, manifest, examples, args.dataset, args)


if __name__ == "__main__":
    raise SystemExit(main())
