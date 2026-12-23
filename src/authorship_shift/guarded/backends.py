"""Injectable generation backends with pinned identities.

Every candidate records the exact identity of the backend that produced it: model,
revision, adapter digest, adapter scale, prompt serializer and decoding settings. The
orchestrator refuses a result whose identity differs from the one requested, so a backend
can never silently fall back to another model, revision, adapter or scale.

Three implementations:

``ReplayBackend``   serves texts generated elsewhere (for example on a rented GPU) from a
                    JSONL file. Its identity must declare the model that really produced them.
``ScriptedBackend`` a test double. Its identity kind is ``test_double`` and every report
                    built from it is labelled SYNTHETIC.
``HFLocalBackend``  local Transformers/PEFT inference. Imports lazily, never touches the
                    network (``local_files_only``, ``HF_HUB_OFFLINE``), verifies the snapshot
                    revision and adapter digest before loading anything.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from ..provenance import canonical_json_sha256, sha256_file, sha256_text
from .constraints import ConstraintSet
from .prompting import render_prompt

BACKEND_KINDS = ("hf_local", "replay", "test_double")
# Closed decoding schema: every key is applied explicitly by HFLocalBackend, so the snapshot's
# generation_config.json can never fill a gap (Qwen3 ships top_k=20 there). Review E1.
DECODING_KEYS = frozenset({"temperature", "top_p", "top_k", "min_p", "repetition_penalty",
                           "max_new_tokens", "do_sample", "enable_thinking"})
LOAD_KEYS = {"quantization": ("none", "nf4"), "compute_dtype": ("bfloat16", "float16", "float32")}
_HEX40 = __import__("re").compile(r"^[0-9a-f]{40}$")


class BackendError(RuntimeError):
    """A backend could not produce a trustworthy result. Never swallowed."""


class IdentityMismatch(BackendError):
    """A result came back under a different identity than the one requested."""


@dataclass(frozen=True)
class BackendIdentity:
    name: str
    kind: str
    model: str
    model_revision: str
    serializer: str
    decoding: Mapping[str, Any]
    adapter_sha256: str | None = None
    adapter_scale: float | None = None
    # Digest of adapter_config.json: lora_alpha / r set the baseline LoraScaler multiplies,
    # so the weights digest alone does not pin the effective adapter. Review E6.
    adapter_config_sha256: str | None = None
    load: Mapping[str, Any] = field(default_factory=dict)  # quantization, compute dtype

    def validate(self) -> None:
        if self.kind not in BACKEND_KINDS:
            raise BackendError(f"backend kind {self.kind!r} not in {BACKEND_KINDS}")
        for name in ("name", "model", "model_revision", "serializer"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise BackendError(f"backend identity requires {name}")
        if (self.adapter_sha256 is None) != (self.adapter_scale is None):
            raise BackendError("adapter_sha256 and adapter_scale must be set together")
        if self.adapter_scale is not None:
            if isinstance(self.adapter_scale, bool) or not isinstance(self.adapter_scale, (int, float)):
                raise BackendError("adapter_scale must be a number")
            if not 0.0 <= self.adapter_scale <= 4.0:
                raise BackendError(f"adapter_scale {self.adapter_scale} outside [0, 4]")
        unknown = set(self.decoding) - DECODING_KEYS
        if unknown:
            raise BackendError(f"unknown decoding keys {sorted(unknown)}; they would be silently ignored")
        for key, value in self.load.items():
            if key not in LOAD_KEYS or value not in LOAD_KEYS[key]:
                raise BackendError(f"load setting {key}={value!r} not in {LOAD_KEYS}")
        if self.kind == "hf_local":
            if not _HEX40.match(self.model_revision):
                raise BackendError("hf_local model_revision must be the full 40-hex commit")
            missing = DECODING_KEYS - set(self.decoding)
            if missing:
                raise BackendError(f"decoding settings must be explicit; missing {sorted(missing)}")
            if set(self.load) != set(LOAD_KEYS):
                raise BackendError(f"load settings must be explicit: {sorted(LOAD_KEYS)}")
            if self.adapter_sha256 is not None and self.adapter_config_sha256 is None:
                raise BackendError("an hf_local adapter needs adapter_config_sha256")

    @property
    def is_test_double(self) -> bool:
        return self.kind == "test_double"

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["decoding"] = dict(self.decoding)
        out["load"] = dict(self.load)
        if self.adapter_scale is not None:  # 1 and 1.0 are one identity (review B19)
            out["adapter_scale"] = float(self.adapter_scale)
        return out

    def sha256(self) -> str:
        return canonical_json_sha256(self.to_dict())


@dataclass(frozen=True)
class GenerationRequest:
    constraints: ConstraintSet
    prompt: str
    seed: int
    sample_index: int


@dataclass(frozen=True)
class GenerationResult:
    text: str
    identity: BackendIdentity
    prompt_sha256: str
    new_tokens: int | None = None
    hit_token_limit: bool = False
    # Digest of the exact token ids fed to the model (chat template applied). Two runs with the
    # same prompt but a different tokenizer or template differ here (review E10).
    input_ids_sha256: str | None = None


class GenerationBackend(Protocol):
    @property
    def identity(self) -> BackendIdentity: ...

    def generate(self, request: GenerationRequest) -> GenerationResult: ...


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    unit_id: str
    text: str
    identity: BackendIdentity
    seed: int
    sample_index: int
    prompt_sha256: str
    new_tokens: int | None
    hit_token_limit: bool
    parent_id: str | None = None  # set only for a revision; always an original candidate

    @property
    def text_sha256(self) -> str:
        return sha256_text(self.text)

    def to_record(self, *, include_text: bool) -> dict[str, Any]:
        record = {
            "candidate_id": self.candidate_id, "unit_id": self.unit_id,
            "backend": self.identity.name, "backend_sha256": self.identity.sha256(),
            "seed": self.seed, "sample_index": self.sample_index,
            "prompt_sha256": self.prompt_sha256, "text_sha256": self.text_sha256,
            "new_tokens": self.new_tokens, "hit_token_limit": self.hit_token_limit,
            "parent_id": self.parent_id,
        }
        if include_text:
            record["text"] = self.text
        return record


def derive_seed(root_seed: int, *parts: object) -> int:
    """A stable 31-bit seed from a root seed and labels. Independent of Python's hash salt."""

    digest = hashlib.sha256(json.dumps([root_seed, *map(str, parts)]).encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def generate_candidates(
    constraints: ConstraintSet,
    plan: Sequence[tuple[GenerationBackend, int]],
    *,
    root_seed: int,
) -> list[Candidate]:
    """Generate ``n`` candidates from each backend. Each backend renders its own serializer."""

    constraints.validate()
    out: list[Candidate] = []
    names = [backend.identity.name for backend, _ in plan]
    if len(names) != len(set(names)):
        raise BackendError(f"duplicate backend names in plan: {names}")
    for backend, n in plan:
        requested = backend.identity
        requested.validate()
        if n < 1:
            raise BackendError(f"backend {requested.name}: sample count must be >= 1")
        prompt = render_prompt(constraints, requested.serializer)
        prompt_sha = sha256_text(prompt)
        for k in range(n):
            # Common random numbers: sample k of every backend shares one seed, so paired
            # backend comparisons are not confounded by independent sampling noise (review E9).
            seed = derive_seed(root_seed, constraints.unit_id, "sample", k)
            result = backend.generate(GenerationRequest(constraints, prompt, seed, k))
            if not isinstance(result.text, str):
                raise BackendError(f"backend {requested.name} returned non-text output")
            if result.identity.sha256() != requested.sha256():
                raise IdentityMismatch(
                    f"backend {requested.name} returned identity {result.identity.sha256()[:12]} "
                    f"but {requested.sha256()[:12]} was requested"
                )
            if result.prompt_sha256 != prompt_sha:
                raise BackendError(f"backend {requested.name} reports a different prompt than it was given")
            out.append(Candidate(
                candidate_id=f"{requested.name}-s{k}", unit_id=constraints.unit_id,
                text=result.text.strip(), identity=requested, seed=seed, sample_index=k,
                prompt_sha256=prompt_sha, new_tokens=result.new_tokens,
                hit_token_limit=result.hit_token_limit,
            ))
    return out


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------

class ReplayBackend:
    """Serves pre-generated outputs. A missing entry is an error, never a substitute.

    With ``require_provenance`` every row must carry the backend digest, the prompt digest
    and the seed it was generated with; the harness requires this outside synthetic runs so
    a replayed output cannot be attributed to a backend, prompt or seed it did not come from.
    """

    REQUIRED = ("unit_id", "sample_index", "text")
    PROVENANCE = ("backend_sha256", "prompt_sha256", "seed")

    def __init__(self, identity: BackendIdentity, rows: Sequence[Mapping[str, Any]], *,
                 require_provenance: bool = False):
        identity.validate()
        if identity.kind != "replay":
            raise BackendError("ReplayBackend requires identity kind 'replay'")
        self._identity = identity
        self._rows: dict[tuple[str, int], Mapping[str, Any]] = {}
        required = self.REQUIRED + (self.PROVENANCE if require_provenance else ())
        for row in rows:
            missing = [k for k in required if row.get(k) is None]
            if missing:
                raise BackendError(f"replay row missing {missing}")
            if not isinstance(row["text"], str) or not isinstance(row.get("hit_token_limit", False), bool):
                raise BackendError("replay row text must be a string and hit_token_limit a boolean")
            if row.get("backend_sha256") not in (None, *self.accepted_backend_digests(identity)):
                raise IdentityMismatch(f"replay row for {row['unit_id']} was produced by another backend")
            key = (str(row["unit_id"]), int(row["sample_index"]))
            if key in self._rows:
                raise BackendError(f"duplicate replay row {key}")
            self._rows[key] = row

    @staticmethod
    def accepted_backend_digests(identity: BackendIdentity) -> tuple[str, ...]:
        """The replay identity itself, or the hf_local identity that generated the rows: same
        name, model, revision, serializer, decoding, load and adapter - only the kind differs.
        That lets an honest GPU-host row carry the digest of what actually ran (review E4)."""

        import dataclasses

        return identity.sha256(), dataclasses.replace(identity, kind="hf_local").sha256()

    @classmethod
    def from_jsonl(cls, identity: BackendIdentity, path: str | Path, *,
                   require_provenance: bool = False) -> "ReplayBackend":
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        return cls(identity, rows, require_provenance=require_provenance)

    @property
    def identity(self) -> BackendIdentity:
        return self._identity

    def generate(self, request: GenerationRequest) -> GenerationResult:
        key = (request.constraints.unit_id, request.sample_index)
        row = self._rows.get(key)
        if row is None:
            raise BackendError(f"replay backend {self._identity.name} has no output for {key}")
        if row.get("prompt_sha256") not in (None, sha256_text(request.prompt)):
            raise BackendError(f"replay output for {key} was generated from a different prompt")
        if row.get("seed") not in (None, request.seed):
            raise BackendError(f"replay output for {key} was generated with a different seed")
        return GenerationResult(text=str(row["text"]), identity=self._identity,
                                prompt_sha256=sha256_text(request.prompt),
                                new_tokens=row.get("new_tokens"),
                                hit_token_limit=bool(row.get("hit_token_limit", False)))


# ---------------------------------------------------------------------------
# Test double
# ---------------------------------------------------------------------------

class ScriptedBackend:
    """Test double: returns scripted text per unit. Never a model-performance source."""

    def __init__(self, identity: BackendIdentity,
                 script: Mapping[str, Sequence[str]] | Callable[[GenerationRequest], str],
                 *, hit_token_limit: Mapping[str, bool] | None = None):
        identity.validate()
        if identity.kind != "test_double":
            raise BackendError("ScriptedBackend requires identity kind 'test_double'")
        self._identity = identity
        self._script = script
        self._hit = dict(hit_token_limit or {})
        self.requests: list[GenerationRequest] = []

    @property
    def identity(self) -> BackendIdentity:
        return self._identity

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.requests.append(request)
        if callable(self._script):
            text = self._script(request)
        else:
            texts = self._script.get(request.constraints.unit_id)
            if not texts:
                raise BackendError(f"scripted backend {self._identity.name} has no text for {request.constraints.unit_id}")
            text = texts[request.sample_index % len(texts)]
        return GenerationResult(text=text, identity=self._identity, prompt_sha256=sha256_text(request.prompt),
                                new_tokens=len(text.split()),
                                hit_token_limit=self._hit.get(request.constraints.unit_id, False))


# ---------------------------------------------------------------------------
# Local Transformers inference (GPU host only; not exercised by the CPU suite)
# ---------------------------------------------------------------------------

class HFLocalBackend:
    """Local Qwen3 (+ optional LoRA) inference with every identity check done before import.

    The checks that matter - snapshot revision, adapter digest, offline mode - run in
    ``__init__`` without importing torch, so they are unit-tested on CPU. Model loading is
    deferred to the first ``generate`` call.
    """

    def __init__(self, identity: BackendIdentity, *, model_dir: str | Path,
                 adapter_dir: str | Path | None = None):
        identity.validate()
        if identity.kind != "hf_local":
            raise BackendError("HFLocalBackend requires identity kind 'hf_local'")
        model_dir = Path(model_dir)
        if not model_dir.is_dir():
            raise BackendError(f"model_dir {model_dir} does not exist")
        # Hugging Face cache layout: .../snapshots/<full revision sha>/
        if model_dir.name != identity.model_revision:
            raise BackendError(
                f"model snapshot {model_dir.name[:12]} does not match pinned revision {identity.model_revision[:12]}"
            )
        if identity.adapter_sha256 is not None:
            if adapter_dir is None:
                raise BackendError("identity declares an adapter but no adapter_dir was given")
            weights = Path(adapter_dir) / "adapter_model.safetensors"
            if not weights.is_file():
                raise BackendError(f"adapter weights missing at {weights}")
            actual = sha256_file(weights)
            if actual != identity.adapter_sha256:
                raise BackendError(f"adapter digest {actual[:12]} != pinned {identity.adapter_sha256[:12]}")
            config = Path(adapter_dir) / "adapter_config.json"
            if not config.is_file() or sha256_file(config) != identity.adapter_config_sha256:
                raise BackendError("adapter_config.json missing or its digest differs from the pinned one")
        elif adapter_dir is not None:
            raise BackendError("adapter_dir given but identity declares no adapter")
        self._identity = identity
        self._model_dir = model_dir
        self._adapter_dir = Path(adapter_dir) if adapter_dir else None
        self._loaded: tuple[Any, Any] | None = None

    @property
    def identity(self) -> BackendIdentity:
        return self._identity

    def _load(self) -> tuple[Any, Any]:  # pragma: no cover - requires GPU host and weights
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import torch  # noqa: F401
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self._model_dir, local_files_only=True)
        dtype = getattr(torch, self._identity.load["compute_dtype"])
        kwargs: dict[str, Any] = {"local_files_only": True, "device_map": "auto", "dtype": dtype}
        if self._identity.load["quantization"] == "nf4":
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
        model = AutoModelForCausalLM.from_pretrained(self._model_dir, **kwargs)
        if self._adapter_dir is not None:
            from peft import PeftModel

            from ..lora_scaling import LoraScaler

            model = PeftModel.from_pretrained(model, self._adapter_dir, local_files_only=True)
            # Absolute (not cumulative) scaling against the captured baseline.
            LoraScaler(model).apply(float(self._identity.adapter_scale))
        model.eval()
        return tok, model

    def generate(self, request: GenerationRequest) -> GenerationResult:  # pragma: no cover
        import torch

        if self._loaded is None:
            self._loaded = self._load()
        tok, model = self._loaded
        d = self._identity.decoding
        chat = tok.apply_chat_template([{"role": "user", "content": request.prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=bool(d["enable_thinking"]))
        inputs = tok(chat, return_tensors="pt").to(model.device)
        torch.manual_seed(request.seed)
        # Every decoding key is passed explicitly; none falls back to generation_config.json.
        out = model.generate(**inputs, do_sample=bool(d["do_sample"]), temperature=float(d["temperature"]),
                             top_p=float(d["top_p"]), top_k=int(d["top_k"]), min_p=float(d["min_p"]),
                             repetition_penalty=float(d["repetition_penalty"]),
                             max_new_tokens=int(d["max_new_tokens"]))
        new = out[0, inputs["input_ids"].shape[1]:]
        text = tok.decode(new, skip_special_tokens=True)
        ids = inputs["input_ids"][0].tolist()
        return GenerationResult(text=text, identity=self._identity, prompt_sha256=sha256_text(request.prompt),
                                new_tokens=int(new.shape[0]),
                                hit_token_limit=int(new.shape[0]) >= int(d["max_new_tokens"]),
                                input_ids_sha256=sha256_text(",".join(map(str, ids))))
