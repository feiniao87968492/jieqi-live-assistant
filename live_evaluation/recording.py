"""Durable observation-only live session records.

``session.json`` is immutable metadata. All observations, corrections, failures
and results live in the verified append-only event stream; no hidden board is
generated here. A session has one OS-locked writer and may have many readers.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA = "jieqi-external-session-v1"
ZERO_HASH = "0" * 64
OUTCOMES = {"win", "draw", "loss", "unknown"}
TERMINAL_STATUSES = {"completed", "aborted", "interrupted"}
_FORBIDDEN_METADATA_KEYS = {"board", "true_board", "true_pieces", "true_layout", "true_moves",
                            "true_state", "private_history", "opponent_history", "opponent_private_history",
                            "pools", "hidden_layout", "dark_identities"}
_RESERVED_EVENTS = {"session_started", "session_finished", "session_resumed", "recovery"}


class RecordingError(RuntimeError):
    """The record is invalid or cannot safely be written."""


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _canonical(value: Any) -> bytes:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (ValueError, TypeError, OverflowError) as error:
        raise RecordingError(f"record must be finite JSON: {error}") from error


def _clone(value: Any) -> Any:
    return json.loads(_canonical(value))


def _assert_metadata_only(value: Any) -> None:
    if isinstance(value, dict):
        forbidden = _FORBIDDEN_METADATA_KEYS.intersection(str(key).casefold() for key in value)
        if forbidden:
            raise RecordingError(f"session metadata cannot contain board or private state ({sorted(forbidden)[0]})")
        for item in value.values():
            _assert_metadata_only(item)
    elif isinstance(value, list):
        for item in value:
            _assert_metadata_only(item)


def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    data = _canonical(value) + b"\n"
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _finite_json(data: bytes, label: str) -> Any:
    try:
        value = json.loads(data.decode("utf-8"),
                           parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        _canonical(value)
        return value
    except (ValueError, UnicodeError, TypeError) as error:
        raise RecordingError(f"invalid {label}: {error}") from error


def _manifest(directory: Path) -> dict:
    try:
        value = _finite_json((directory / "session.json").read_bytes(), "session metadata")
    except OSError as error:
        raise RecordingError(f"cannot read session metadata: {error}") from error
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise RecordingError("unsupported session schema")
    if value.get("session_id") != directory.name:
        raise RecordingError("session id does not match directory")
    if not isinstance(value.get("metadata"), dict):
        raise RecordingError("session metadata must be an object")
    _assert_metadata_only(value["metadata"])
    if value.get("metadata_sha256") != _sha(value["metadata"]):
        raise RecordingError("session metadata hash mismatch")
    return value


def _validate_outcome(payload: dict, *, final: bool = False) -> None:
    outcome, source, evidence = payload.get("outcome"), payload.get("source"), payload.get("evidence")
    if outcome not in OUTCOMES:
        raise RecordingError("invalid platform outcome")
    if (final or outcome != "unknown" or source is not None) and source not in {"human", "platform"}:
        raise RecordingError("platform outcome source must be human or platform")
    if evidence is not None and not isinstance(evidence, dict):
        raise RecordingError("outcome evidence must be an object")
    if outcome != "unknown" and source == "platform":
        if not evidence or not isinstance(evidence.get("path"), str) or not isinstance(evidence.get("sha256"), str):
            raise RecordingError("a platform result requires recorded image evidence")


def _validate_viewer_identified(payload: dict) -> None:
    viewer, confidence = payload.get("viewer"), payload.get("confidence")
    source, evidence = payload.get("source"), payload.get("evidence")
    if not isinstance(viewer,str) or viewer not in {"w", "b"}:
        raise RecordingError("identified viewer must be w or b")
    if (type(confidence) not in (int, float) or not 0.90 <= confidence <= 1.0):
        raise RecordingError("viewer identification confidence must be in [0.90, 1]")
    if not isinstance(source,str) or source not in {"manual", "platform"}:
        raise RecordingError("viewer identification source must be manual or platform")
    if not isinstance(evidence, dict):
        raise RecordingError("viewer identification evidence must be an object")
    if source == 'platform':
        frame=evidence.get('frame')
        if not isinstance(frame,dict) or not isinstance(frame.get('path'),str) or not isinstance(frame.get('sha256'),str):
            raise RecordingError("platform viewer identification requires recorded frame evidence")


def _verified_events(data: bytes, manifest: dict, allow_tail: bool = False) -> tuple[list[dict], bytes, bytes]:
    """Verify one byte snapshot before returning any decoded event."""
    tail = b""
    prefix = data
    if data and not data.endswith(b"\n"):
        if not allow_tail:
            raise RecordingError("incomplete trailing event; explicit resume is required")
        split = data.rfind(b"\n") + 1
        prefix, tail = data[:split], data[split:]
    events = []
    previous = ZERO_HASH
    monotonic_by_segment: dict[str, int] = {}
    for line in prefix.splitlines():
        if not line:
            raise RecordingError("empty event line")
        event = _finite_json(line, "event JSON")
        if not isinstance(event, dict):
            raise RecordingError("event must be an object")
        if type(event.get("seq")) is not int or event["seq"] != len(events) + 1:
            raise RecordingError("event sequence mismatch")
        if event.get("session_id") != manifest["session_id"]:
            raise RecordingError("event session id mismatch")
        if event.get("prev_sha256") != previous:
            raise RecordingError("event previous hash mismatch")
        unsigned = {key: value for key, value in event.items() if key != "sha256"}
        if event.get("sha256") != _sha(unsigned):
            raise RecordingError("event hash mismatch")
        if not isinstance(event.get("type"), str) or not isinstance(event.get("payload"), dict):
            raise RecordingError("event type or payload is invalid")
        if event["type"] == "session_finished":
            payload = event["payload"]
            if payload.get("status") not in TERMINAL_STATUSES:
                raise RecordingError("session final lifecycle status or platform outcome is invalid")
            _validate_outcome(payload, final=True)
        if event["type"] == "outcome_confirmed":
            _validate_outcome(event["payload"])
        if event["type"] == "viewer_identified":
            _validate_viewer_identified(event["payload"])
        segment, clock = event.get("clock_segment"), event.get("monotonic_ns")
        if not isinstance(segment, str) or type(clock) is not int or clock < 0:
            raise RecordingError("event monotonic clock is invalid")
        if clock < monotonic_by_segment.get(segment, -1):
            raise RecordingError("event monotonic clock goes backwards")
        monotonic_by_segment[segment] = clock
        try:
            stamp = datetime.fromisoformat(event["utc_time"])
            if stamp.utcoffset() is None:
                raise ValueError("missing UTC timezone")
        except (KeyError, TypeError, ValueError) as error:
            raise RecordingError("event UTC timestamp is invalid") from error
        previous = event["sha256"]
        events.append(event)
    if not events or events[0]["type"] != "session_started":
        raise RecordingError("session start event is missing")
    first = events[0]["payload"]
    if (first.get("schema") != SCHEMA or first.get("metadata") != manifest["metadata"]
            or first.get("created_at") != manifest["created_at"]):
        raise RecordingError("session metadata does not match hashed start event")
    return events, prefix, tail


def _derive(manifest: dict, events: list[dict]) -> dict:
    status, outcome, source, evidence = "running", "unknown", None, None
    metadata = manifest["metadata"]
    viewer, viewer_source = metadata.get("viewer", "unknown"), "metadata"
    viewer_confidence = 1.0 if viewer in {"w", "b"} else None
    failures = []
    history_incomplete = False
    for event in events:
        kind, payload = event["type"], event["payload"]
        if kind == 'analysis_started':
            history_incomplete |= bool(payload.get('history_incomplete', True))
        if kind == "failure":
            failures.append({"seq": event["seq"], **payload})
        elif kind == "outcome_confirmed":
            found = payload.get("outcome", "unknown")
            if found in OUTCOMES and found != "unknown":
                outcome, source, evidence = found, payload.get("source"), payload.get("evidence")
        elif kind == "viewer_identified":
            _validate_viewer_identified(payload)
            if viewer in {"w", "b"}:
                raise RecordingError("viewer identification conflicts with frozen session side")
            viewer, viewer_source = payload["viewer"], payload["source"]
            viewer_confidence = payload["confidence"]
        elif kind == "session_finished":
            status = payload["status"]
            if payload.get("outcome", "unknown") != "unknown":
                outcome, source, evidence = payload["outcome"], payload.get("source"), payload.get("evidence")
        elif kind == "session_resumed":
            status = "paused"
        elif kind in {"session_paused", "paused"}:
            status = "paused"
        elif kind in {"session_running", "resumed"}:
            status = "paused" if payload.get("requires_confirmation", False) else "running"
    return {"schema": SCHEMA, "session_id": manifest["session_id"],
            "created_at": manifest["created_at"], "metadata": _clone(manifest["metadata"]),
            "session_status": status, "platform_outcome": outcome,
            "viewer": viewer, "viewer_source": viewer_source,
            "viewer_confidence": viewer_confidence,
            "outcome_source": source, "outcome_evidence": evidence,
            "history_incomplete": history_incomplete,
            "failure_events": failures,
            "failure_kinds": sorted({str(row.get("kind", "unknown")) for row in failures}),
            "requires_reconfirmation": status == "paused",
            "last_sequence": len(events), "last_event_sha256": events[-1]["sha256"],
            "events": events}


def read_session(directory: Path) -> dict:
    """Read and verify a session; never trusts mutable summary projections."""
    directory = Path(directory)
    manifest = _manifest(directory)
    try:
        data = (directory / "events.jsonl").read_bytes()
    except OSError as error:
        raise RecordingError(f"cannot read events: {error}") from error
    events, _, _ = _verified_events(data, manifest)
    _verify_evidence(directory, events)
    return _derive(manifest, events)


def _verify_evidence(directory: Path, value: Any, hinted: bool = False) -> None:
    """Validate declared image references without treating engine paths as frames."""
    if isinstance(value, list):
        for item in value:
            _verify_evidence(directory, item, hinted)
    elif isinstance(value, dict):
        path, digest = value.get("path"), value.get("sha256")
        normalized = path.replace("\\", "/") if isinstance(path, str) else ""
        is_artifact = normalized.startswith(("frames/", "recovery/"))
        if (path is not None or digest is not None) and (hinted or is_artifact):
            if not isinstance(path, str) or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise RecordingError("evidence path or hash is invalid")
            target = (directory / path).resolve()
            try:
                target.relative_to(directory.resolve())
            except ValueError as error:
                raise RecordingError("evidence path escapes session directory") from error
            try:
                actual = hashlib.sha256(target.read_bytes()).hexdigest()
            except OSError as error:
                raise RecordingError(f"cannot read evidence for hash verification: {error}") from error
            if digest != actual:
                raise RecordingError("evidence image hash mismatch")
        for key, item in value.items():
            if isinstance(item, (dict, list)):
                _verify_evidence(directory, item, hinted or key in {"evidence", "frame", "frames", "screenshot"})


def _move_rows(events: list[dict]) -> list[dict]:
    suggestions: dict[str, str] = {}
    attempts: dict[str, str] = {}
    last_suggestion = ""
    rows = []
    segment, segment_start = 0, 0
    for event in events:
        payload = event["payload"]
        if event['type'] == 'analysis_started':
            segment += 1; segment_start = len(rows)
            suggestions.clear(); attempts.clear(); last_suggestion = ''
        elif event["type"] == "recommendation":
            last_suggestion = str(payload.get("move", ""))
            key = payload.get("position_hash")
            if key:
                suggestions[str(key)] = last_suggestion
        elif event["type"] in {"execution_started", "auto_execution_started"}:
            key = payload.get("position_hash")
            if key:
                attempts[str(key)] = str(payload.get("move", ""))
        elif event["type"] in {"correction", "resumed", "session_resumed"}:
            suggestions.clear()
            last_suggestion = ""
            after = payload.get("after")
            if event["type"] == "correction" and isinstance(after, dict) and "history" in after:
                from .observed_state import ObservedPosition, ObservationError
                try:
                    corrected = ObservedPosition.from_dict(after)
                except ObservationError as error:
                    raise RecordingError(f"invalid corrected history: {error}") from error
                # Preserve evidence only for the unchanged prefix. Replacement
                # moves are human corrections, never successful automatic clicks.
                prefix = 0
                for row, token in zip(rows[segment_start:], corrected.history):
                    if row["token"] != token:
                        break
                    prefix += 1
                rows = rows[:segment_start + prefix]
                position = corrected.base_position()
                for index, token in enumerate(corrected.history):
                    if index >= prefix:
                        rows.append({"seq": event["seq"], "utc_time": event["utc_time"],
                                     "ply": index + 1, "segment": segment, "own_move": position.side_to_move == position.viewer,
                                     "position_hash": position.position_hash, "recommended_move": "",
                                     "actual_move": token[:4], "token": token, "execution_mode": "correction",
                                     "auto_attempt_confirmed": False, "aligned": ""})
                    position = position.apply_token(token)
        elif event["type"] in {"move_executed", "analysis_move_observed"}:
            # A controller-confirmed event is actual; an explicit false means
            # an attempted click and must not become an actual chess move.
            confirmed = payload.get("confirmed", True)
            if not confirmed:
                continue
            before = payload.get("before") or {}
            position_hash = payload.get("position_hash") or (before.get("position_hash") if isinstance(before, dict) else None)
            recommended = payload.get("recommended_move")
            own_move = payload.get("own_move", True)
            if recommended is None and own_move:
                recommended = suggestions.get(str(position_hash), "") if position_hash else last_suggestion
            actual = str(payload.get("move", payload.get("actual_move", "")))
            rows.append({"seq": event["seq"], "utc_time": event["utc_time"],
                         "ply": payload.get("ply", len(rows) - segment_start + 1), "segment": segment, "own_move": bool(own_move),
                         "position_hash": position_hash or "", "recommended_move": recommended or "",
                         "actual_move": actual, "token": str(payload.get("token", actual)),
                         "execution_mode": payload.get("execution_mode", ""),
                         "auto_attempt_confirmed": bool(own_move and payload.get("execution_mode") == "auto"
                             and position_hash and attempts.get(str(position_hash)) == actual),
                         "aligned": (str(recommended) == actual) if recommended else ""})
            if own_move:
                last_suggestion = ""
    return rows


def session_summary(state: dict) -> dict:
    events = state.get("events", [])
    rows = _move_rows(events)
    comparisons = [row for row in rows if row["own_move"] and row["recommended_move"]]
    matches = sum(row["aligned"] is True for row in comparisons)
    confirmed_auto = sum(row["auto_attempt_confirmed"] for row in rows)
    auto_attempts = sum(event["type"] in {"execution_started", "auto_execution_started"}
                        for event in events)
    failures: dict[str, int] = {}
    for row in state.get("failure_events", []):
        name = str(row.get("kind", "unknown"))
        failures[name] = failures.get(name, 0) + 1
    result = {key: _clone(state[key]) for key in ("schema", "session_id", "created_at", "metadata",
              "session_status", "platform_outcome", "viewer", "viewer_source", "viewer_confidence",
              "outcome_source", "outcome_evidence",
              "failure_kinds", "last_sequence", "last_event_sha256")}
    result.update({"failures": failures,
                   "history_incomplete": state.get('history_incomplete', False),
                   "human_overrides": sum(event["type"] == "human_override" for event in events),
                   "corrections": sum(event["type"] == "correction" for event in events),
                   "recommendation_actual_comparisons": len(comparisons),
                   "recommendation_actual_matches": matches,
                   "recommendation_alignment": matches / len(comparisons) if comparisons else None,
                   "auto_execution_attempts": auto_attempts,
                   "auto_execution_confirmed": confirmed_auto,
                   "auto_execution_success": confirmed_auto / auto_attempts if auto_attempts else None,
                   "confirmed_moves": len(rows)})
    return result


class _WriterLock:
    def __init__(self, directory: Path):
        self.stream = (directory / ".writer.lock").open("a+b")
        try:
            self.stream.seek(0, os.SEEK_END)
            if self.stream.tell() == 0:
                self.stream.write(b"\0")
                self.stream.flush()
            self.stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self.stream.close()
            raise RecordingError("session already has an active writer") from error

    def close(self):
        if self.stream.closed:
            return
        try:
            self.stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        finally:
            self.stream.close()


class SessionRecorder:
    def __init__(self, root: Path, metadata: dict, session_id: str | None = None):
        if not isinstance(metadata, dict):
            raise RecordingError("metadata must be an object")
        metadata = _clone(metadata)
        _assert_metadata_only(metadata)
        if session_id is None:
            session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:10]
        if (not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", session_id)
                or session_id in {".", ".."}):
            raise RecordingError("invalid session id")
        self.session_id = session_id
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        self.directory = root / session_id
        try:
            self.directory.mkdir()
        except FileExistsError as error:
            raise RecordingError("session directory already exists") from error
        self._lock = _WriterLock(self.directory)
        self._mutex = threading.RLock()
        self._closed = False
        self._frozen = False
        self._events: list[dict] = []
        self._clock_segment = uuid.uuid4().hex
        self._manifest = {"schema": SCHEMA, "session_id": session_id, "created_at": _utc(),
                          "metadata": metadata, "metadata_sha256": _sha(metadata)}
        try:
            (self.directory / "frames").mkdir()
            _atomic_json(self.directory / "session.json", self._manifest)
            self._append_event("session_started", {"schema": SCHEMA, "metadata": metadata,
                               "created_at": self._manifest["created_at"]})
        except Exception:
            self._lock.close()
            self._closed = True
            raise

    @property
    def metadata(self) -> dict:
        return _clone(self._manifest["metadata"])

    @property
    def events(self) -> list[dict]:
        """A defensive copy of verified or durably written event history."""
        with self._mutex:
            return _clone(self._events)

    @property
    def finished(self) -> bool:
        return bool(self._events and self._events[-1]["type"] == "session_finished")

    def _append_event(self, event_type: str, payload: dict) -> dict:
        if self._closed:
            raise RecordingError("session recorder is closed")
        if self._frozen:
            raise RecordingError("session recorder is frozen after a storage failure; verify and resume it")
        event = {"seq": len(self._events) + 1, "session_id": self.session_id,
                 "type": event_type, "payload": _clone(payload), "utc_time": _utc(),
                 "monotonic_ns": time.monotonic_ns(), "clock_segment": self._clock_segment,
                 "prev_sha256": self._events[-1]["sha256"] if self._events else ZERO_HASH}
        event["sha256"] = _sha(event)
        try:
            with (self.directory / "events.jsonl").open("ab") as stream:
                stream.write(_canonical(event) + b"\n")
                stream.flush()
                os.fsync(stream.fileno())
            self._events.append(event)
            _atomic_json(self.directory / "summary.json", session_summary(_derive(self._manifest, self._events)))
        except Exception as error:
            self._frozen = True
            if isinstance(error, RecordingError):
                raise
            raise RecordingError(f"could not durably append event: {error}") from error
        return _clone(event)

    def append(self, event_type: str, payload: dict) -> dict:
        if not isinstance(event_type, str) or not event_type.strip() or len(event_type) > 100:
            raise RecordingError("invalid event type")
        if event_type in _RESERVED_EVENTS:
            raise RecordingError("reserved lifecycle event")
        if not isinstance(payload, dict):
            raise RecordingError("event payload must be an object")
        with self._mutex:
            if self.finished:
                raise RecordingError("session is already finished")
            if event_type == "outcome_confirmed":
                _validate_outcome(payload)
                _verify_evidence(self.directory, payload)
                current = _derive(self._manifest, self._events)["platform_outcome"]
                found = payload["outcome"]
                if current != "unknown" and found not in {"unknown", current}:
                    raise RecordingError("confirmed outcome conflicts with existing evidence")
            if event_type == "viewer_identified":
                _validate_viewer_identified(payload)
                _verify_evidence(self.directory, payload)
                current = _derive(self._manifest, self._events)["viewer"]
                if current != "unknown":
                    raise RecordingError("viewer has already been identified")
            return self._append_event(event_type, payload)

    def save_frame(self, image, label: str = "frame") -> dict:
        with self._mutex:
            if self._closed or self.finished:
                raise RecordingError("session recorder is not writable")
            if self._frozen:
                raise RecordingError("session recorder is frozen after a storage failure; verify and resume it")
            if not isinstance(label, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", label):
                raise RecordingError("invalid frame label")
            name = f"{len(self._events):06d}-{label}-{uuid.uuid4().hex[:10]}.png"
            relative = Path("frames") / name
            destination = self.directory / relative
            try:
                with destination.open("xb") as stream:
                    image.save(stream, format="PNG")
                    stream.flush()
                    os.fsync(stream.fileno())
            except Exception:
                if destination.exists():
                    destination.unlink()
                raise
            data = destination.read_bytes()
            return {"path": relative.as_posix(), "sha256": hashlib.sha256(data).hexdigest(),
                    "width": image.width, "height": image.height, "bytes": len(data)}

    def _export_moves(self) -> None:
        rows = _move_rows(self._events)
        fields = ["seq", "utc_time", "segment", "ply", "own_move", "position_hash", "recommended_move",
                  "actual_move", "token", "execution_mode", "auto_attempt_confirmed", "aligned"]
        destination = self.directory / "moves.csv"
        with destination.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def finish(self, outcome: str = "unknown", status: str = "completed", source: str = "human",
               evidence: dict | None = None) -> dict:
        if outcome not in OUTCOMES or status not in TERMINAL_STATUSES:
            raise RecordingError("invalid outcome or terminal lifecycle status")
        _validate_outcome({"outcome": outcome, "source": source, "evidence": evidence}, final=True)
        with self._mutex:
            state = _derive(self._manifest, self._events)
            known = state["platform_outcome"]
            if known != "unknown" and outcome not in {"unknown", known}:
                raise RecordingError("result conflicts with an already confirmed outcome")
            if self.finished:
                return session_summary(state)
            if self._closed:
                raise RecordingError("session recorder is closed")
            if outcome == "unknown" and known != "unknown":
                outcome, source, evidence = known, state["outcome_source"] or source, state["outcome_evidence"]
            payload = {"outcome": outcome, "status": status, "source": source, "evidence": _clone(evidence)}
            _validate_outcome(payload, final=True)
            _verify_evidence(self.directory, payload)
            self._append_event("session_finished", payload)
            self._export_moves()
            return session_summary(_derive(self._manifest, self._events))

    def close(self, status: str = "interrupted") -> None:
        with self._mutex:
            if self._closed:
                return
            try:
                if not self.finished and not self._frozen:
                    self.finish(status=status)
            finally:
                self._closed = True
                self._lock.close()

    @classmethod
    def resume(cls, directory: Path) -> "SessionRecorder":
        directory = Path(directory)
        manifest = _manifest(directory)
        lock = _WriterLock(directory)
        try:
            data = (directory / "events.jsonl").read_bytes()
            events, prefix, tail = _verified_events(data, manifest, allow_tail=True)
            _verify_evidence(directory, events)
            state = _derive(manifest, events)
            if state["session_status"] in {"completed", "aborted"}:
                raise RecordingError("completed sessions cannot be resumed")
            recorder = cls.__new__(cls)
            recorder.session_id, recorder.directory = manifest["session_id"], directory
            recorder._manifest, recorder._events = manifest, events
            recorder._lock, recorder._mutex = lock, threading.RLock()
            recorder._closed, recorder._frozen, recorder._clock_segment = False, False, uuid.uuid4().hex
            if tail:
                recovery_dir = directory / "recovery"
                recovery_dir.mkdir(exist_ok=True)
                stamp = uuid.uuid4().hex
                original = recovery_dir / (stamp + "-original.jsonl")
                discarded = recovery_dir / (stamp + "-tail.bin")
                for path, content in ((original, data), (discarded, tail)):
                    with path.open("xb") as stream:
                        stream.write(content)
                        stream.flush()
                        os.fsync(stream.fileno())
                # Only remove a non-newline-terminated suffix after preserving
                # its exact bytes and verifying every complete preceding row.
                with (directory / "events.jsonl").open("r+b") as stream:
                    stream.truncate(len(prefix))
                    stream.flush()
                    os.fsync(stream.fileno())
                recorder._append_event("recovery", {
                    "reason": "incomplete_trailing_event", "discarded_bytes": len(tail),
                    "original": {"path": original.relative_to(directory).as_posix(),
                                 "sha256": hashlib.sha256(data).hexdigest()},
                    "discarded_tail": {"path": discarded.relative_to(directory).as_posix(),
                                       "sha256": hashlib.sha256(tail).hexdigest()}})
            recorder._append_event("session_resumed", {"requires_reconfirmation": True,
                                    "automatic_execution_allowed": False})
            return recorder
        except Exception:
            lock.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
