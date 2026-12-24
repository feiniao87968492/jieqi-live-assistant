"""Explicit live candidates with verified, frozen asset identities."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping

from .yaml_utils import parse_simple_yaml


class CandidateError(ValueError):
    """A candidate is malformed or its declared assets cannot be verified."""


class CandidateChangedError(CandidateError):
    """A frozen candidate's asset changed after registration."""


def _sha256(path: Path) -> str:
    try:
        before = path.stat()
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        after = path.stat()
    except OSError as exc:
        raise CandidateError(f"Cannot read candidate asset {path}: {exc}") from exc
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise CandidateChangedError(f"Candidate asset changed while hashing: {path}")
    return digest.hexdigest()


def _single_line(value: object, field_name: str) -> str:
    if isinstance(value, bool):
        value = str(value).lower()
    if not isinstance(value, (str, int, float)):
        raise CandidateError(f"{field_name} must be text or a number")
    text = str(value)
    if any(char in text for char in "\r\n\0"):
        raise CandidateError(f"{field_name} must contain a single line")
    return text


def _budget(value: object) -> int:
    try:
        number = int(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise CandidateError("budget_ms must be a positive integer") from exc
    if isinstance(value, bool) or str(number) != str(value) or number <= 0 or number > 60_000:
        raise CandidateError("budget_ms must be an integer from 1 to 60000")
    return number


def _path(value: object, root: Path, field_name: str) -> Path:
    text = _single_line(value, field_name)
    if not text.strip():
        raise CandidateError(f"{field_name} is required")
    path = Path(text).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def _arguments(value: object, field_name: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise CandidateError(f"{field_name} must be a list of arguments")
    return tuple(_single_line(argument, field_name) for argument in value)


@dataclass(frozen=True)
class CandidateSpec:
    id: str
    label: str
    engine: Path
    nnue: Path
    options: Mapping[str, str]
    budget_ms: int = 1000
    arguments: tuple[str, ...] = ()
    oracle: Path | None = None
    oracle_arguments: tuple[str, ...] = ()
    expected_engine_sha256: str | None = None
    expected_nnue_sha256: str | None = None
    _engine_hash: str = field(init=False, repr=False)
    _nnue_hash: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", self.id):
            raise CandidateError("candidate id must contain letters, digits, dot, underscore or hyphen")
        if not isinstance(self.label, str) or not self.label.strip():
            raise CandidateError("candidate label is required")
        object.__setattr__(self, "engine", Path(self.engine).resolve())
        object.__setattr__(self, "nnue", Path(self.nnue).resolve())
        object.__setattr__(self, "budget_ms", _budget(self.budget_ms))
        object.__setattr__(self, "arguments", _arguments(self.arguments, "arguments"))
        object.__setattr__(self, "oracle_arguments", _arguments(self.oracle_arguments, "oracle_arguments"))
        if self.oracle is not None:
            object.__setattr__(self, "oracle", Path(self.oracle).resolve())
        if not isinstance(self.options, Mapping):
            raise CandidateError("options must be a mapping")
        options = {"Threads": "1", "Hash": "64", "ChasingRule": "skyrule_Jieqi"}
        names: set[str] = set()
        for name, value in self.options.items():
            if not isinstance(name, str) or not name.strip():
                raise CandidateError("UCI option names must be nonempty text")
            name = _single_line(name, "UCI option name").strip()
            normalized = name.casefold()
            if normalized == "evalfile":
                raise CandidateError("Set nnue instead of overriding the EvalFile option")
            if normalized in names:
                raise CandidateError(f"Duplicate UCI option: {name}")
            names.add(normalized)
            canonical = next((known for known in options if known.casefold() == normalized), name)
            options[canonical] = _single_line(value, f"UCI option {name}")
        object.__setattr__(self, "options", MappingProxyType(options))
        for role, path, expected in (("engine", self.engine, self.expected_engine_sha256), ("nnue", self.nnue, self.expected_nnue_sha256)):
            actual = _sha256(path)
            if expected is not None:
                if not isinstance(expected, str) or not re.fullmatch("[0-9a-fA-F]{64}", expected):
                    raise CandidateError(f"{role}_sha256 must be a complete SHA-256 digest")
                if actual != expected.lower():
                    raise CandidateError(f"Candidate {self.id} {role} SHA-256 does not match its configuration")
            object.__setattr__(self, f"_{role}_hash", actual)

    def fingerprint(self) -> dict:
        """Rehash the actual assets, rejecting changes to this frozen profile."""
        for role, path, expected in (("engine", self.engine, self._engine_hash), ("nnue", self.nnue, self._nnue_hash)):
            try:
                actual = _sha256(path)
            except CandidateChangedError:
                raise
            except CandidateError as exc:
                raise CandidateChangedError(f"Frozen candidate asset unavailable: {path}") from exc
            if actual != expected:
                raise CandidateChangedError(f"Candidate {self.id} {role} changed; register it for a new game")
        record = {"candidate_id": self.id, "label": self.label, "engine": str(self.engine), "engine_sha256": self._engine_hash, "nnue": str(self.nnue), "nnue_sha256": self._nnue_hash, "options": dict(self.options), "arguments": list(self.arguments), "budget_ms": self.budget_ms}
        identity = {key: value for key, value in record.items() if key not in {"label", "engine", "nnue"}}
        record["fingerprint"] = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()
        return record


def load_candidates(path: Path, root: Path) -> list[CandidateSpec]:
    """Load a registry; defaults inherit current config paths and expected hashes."""
    root = Path(root).resolve()
    try:
        registry = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise CandidateError(f"Cannot read candidate registry {path}: {exc}") from exc
    if not isinstance(registry, dict) or registry.get("schema") != "jieqi-live-candidates-v1":
        raise CandidateError("Expected candidate registry schema jieqi-live-candidates-v1")
    entries = registry.get("candidates")
    if not isinstance(entries, list) or not entries:
        raise CandidateError("candidates must be a nonempty list")
    candidates: list[CandidateSpec] = []
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise CandidateError("Every candidate must be an object")
        candidate_id = entry.get("id")
        if not isinstance(candidate_id, str) or candidate_id in seen:
            raise CandidateError("Candidate ids must be present and unique")
        seen.add(candidate_id)
        base: dict = {}
        options: dict = {}
        if "from_config" in entry:
            config_path = _path(entry["from_config"], root, "from_config")
            try:
                base = parse_simple_yaml(config_path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError) as exc:
                raise CandidateError(f"Cannot load candidate source config {config_path}: {exc}") from exc
            required = ("engine", "nnue", "engine_sha256", "nnue_sha256", "threads", "hash_mb", "chasing_rule", "movetime_ms")
            if not isinstance(base, dict) or any(key not in base for key in required):
                raise CandidateError("Source config must declare engine, network, both hashes, resources, rule and movetime")
            if any(key in entry for key in ("engine", "nnue", "engine_sha256", "nnue_sha256")):
                raise CandidateError("A from_config candidate cannot override its source asset identities")
            options = {"Threads": base["threads"], "Hash": base["hash_mb"], "ChasingRule": base["chasing_rule"]}
        extra = entry.get("options", {})
        if not isinstance(extra, dict):
            raise CandidateError("options must be a mapping")
        options.update(extra)
        data = {**base, **entry}
        if not all(key in data for key in ("engine", "nnue")):
            raise CandidateError(f"Candidate {candidate_id} must declare engine and nnue")
        candidates.append(CandidateSpec(id=candidate_id, label=entry.get("label", candidate_id), engine=_path(data["engine"], root, "engine"), nnue=_path(data["nnue"], root, "nnue"), options=options, budget_ms=_budget(entry.get("budget_ms", base.get("movetime_ms", 1000))), arguments=_arguments(entry.get("arguments", ()), "arguments"), oracle=_path(entry["oracle"], root, "oracle") if entry.get("oracle") else None, oracle_arguments=_arguments(entry.get("oracle_arguments", ()), "oracle_arguments"), expected_engine_sha256=data.get("engine_sha256"), expected_nnue_sha256=data.get("nnue_sha256")))
    return candidates
