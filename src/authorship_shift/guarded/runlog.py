"""Run manifests, restartable unit records, and a text-free event log.

* The manifest binds a run directory to one config digest, one code commit and the identity
  digests of every backend and verifier. Re-opening a directory with a different manifest
  raises instead of mixing two runs.
* Each unit's decision is written atomically (temp file + replace) with the digest of its
  inputs. A restarted run skips units whose stored input digest matches and refuses units
  whose digest differs, so a changed constraint set cannot be silently mixed with old results.
* The event log is for operations, not analysis. It accepts only numbers, booleans and short
  identifier-like strings, so candidate text, plans and reference text - all private corpus
  material - cannot reach it. A violation raises :class:`LogLeak`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from typing import Any, Mapping

from ..provenance import canonical_json_sha256, sha256_text

RUN_SCHEMA = "guarded-run-v1"
# fullmatch, not match: "$" also matches before a trailing newline (review B21).
_SAFE_STR = re.compile(r"[A-Za-z0-9_.:#|/=+-]{0,128}")
PACKAGE_REPO = Path(__file__).resolve().parents[3]
ENV_PACKAGES = ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "tokenizers")


class RunConflict(RuntimeError):
    pass


class LogLeak(ValueError):
    pass


def code_identity(repo: str | Path | None = None) -> dict[str, Any]:
    """Local git commit and dirty flag of the repository that holds this package (not the
    caller's working directory - review B14/E7). No network access."""

    cwd = str(repo) if repo else str(PACKAGE_REPO)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=cwd,
                                    capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", True
    return {"commit": commit, "tracked_tree_dirty": dirty,
            "python": sys.version.split()[0], "platform": platform.platform()}


def environment_versions() -> dict[str, str | None]:
    """Installed versions of the numerical stack (None if absent). Review E2: a replay made
    under another torch/transformers is a different run even with identical weights."""

    from importlib import metadata

    out: dict[str, str | None] = {}
    for name in ENV_PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def is_safe_identifier(value: str) -> bool:
    return isinstance(value, str) and bool(_SAFE_STR.fullmatch(value))


def _check_safe(key: str, value: Any) -> None:
    if value is None or isinstance(value, (bool, int, float)):
        return
    if isinstance(value, str):
        if not _SAFE_STR.fullmatch(value):
            raise LogLeak(f"log field {key!r} is not an identifier-like string")
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_safe(key, item)
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            _check_safe(f"{key}.{k}", str(k))
            _check_safe(f"{key}.{k}", v)
        return
    raise LogLeak(f"log field {key!r} has unsupported type {type(value).__name__}")


@dataclass
class RunStore:
    root: Path
    manifest: dict[str, Any]

    @classmethod
    def open(cls, root: str | Path, manifest: Mapping[str, Any]) -> "RunStore":
        root = Path(root)
        manifest = dict(manifest)
        manifest.setdefault("schema", RUN_SCHEMA)
        path = root / "manifest.json"
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if canonical_json_sha256(existing) != canonical_json_sha256(manifest):
                diff = sorted(k for k in set(existing) | set(manifest) if existing.get(k) != manifest.get(k))
                raise RunConflict(f"{root} belongs to a different run (differs in {diff}); use a new directory")
        else:
            (root / "units").mkdir(parents=True, exist_ok=True)
            _atomic_write(path, manifest)
        return cls(root, manifest)

    def _unit_path(self, unit_id: str) -> Path:
        return self.root / "units" / f"{sha256_text(unit_id)[:20]}.json"

    def _load(self, unit_id: str) -> dict[str, Any] | None:
        path = self._unit_path(unit_id)
        if not path.exists():
            return None
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RunConflict(f"stored result for {unit_id} is corrupt ({type(exc).__name__}); "
                              "delete that unit file to regenerate it") from exc
        if not isinstance(stored, dict) or stored.get("unit_id") != unit_id:
            raise RunConflict(f"stored result at {path.name} does not belong to {unit_id}")
        return stored

    def completed(self, unit_id: str, input_sha256: str) -> bool:
        stored = self._load(unit_id)
        if stored is None:
            return False
        if stored.get("input_sha256") != input_sha256:
            raise RunConflict(f"stored result for {unit_id} was produced from different inputs")
        return True

    def write_unit(self, unit_id: str, input_sha256: str, payload: Mapping[str, Any]) -> None:
        _atomic_write(self._unit_path(unit_id), {"unit_id": unit_id, "input_sha256": input_sha256, **payload})

    def read_unit(self, unit_id: str) -> dict[str, Any]:
        stored = self._load(unit_id)
        if stored is None:
            raise RunConflict(f"no stored result for {unit_id}")
        return stored

    def log(self, event: str, **fields: Any) -> None:
        _check_safe("event", event)
        for key, value in fields.items():
            _check_safe(key, value)
        line = json.dumps({"t": round(time.time(), 3), "event": event, **fields}, sort_keys=True)
        with (self.root / "events.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _atomic_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(json.dumps(value, ensure_ascii=False, indent=1, sort_keys=True).encode("utf-8"))
    os.replace(tmp, path)
