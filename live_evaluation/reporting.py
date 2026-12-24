"""Descriptive live-platform summaries; no paired self-play inference."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from .recording import SCHEMA, RecordingError, read_session, session_summary


def _session_directories(root: Path) -> list[Path]:
    root = Path(root)
    if not root.exists():
        return []
    if (root / "session.json").exists() or (root / "events.jsonl").exists():
        return [root]
    return sorted((child for child in root.iterdir() if child.is_dir()
                   and ((child / "session.json").exists() or (child / "events.jsonl").exists())),
                  key=lambda path: path.name)


def _aggregate(rows: list[dict]) -> dict:
    outcomes = Counter(row.get("platform_outcome", "unknown") for row in rows)
    confirmed = sum(outcomes[name] for name in ("win", "draw", "loss"))
    completed = sum(row.get("session_status") == "completed" for row in rows)
    failures, failure_sessions = Counter(), Counter()
    for row in rows:
        current = row.get("failures", {})
        failures.update(current)
        failure_sessions.update(current.keys())
    comparisons = sum(row.get("recommendation_actual_comparisons", 0) for row in rows)
    matches = sum(row.get("recommendation_actual_matches", 0) for row in rows)
    attempts = sum(row.get("auto_execution_attempts", 0) for row in rows)
    executions = sum(row.get("auto_execution_confirmed", 0) for row in rows)
    return {"sessions": len(rows), "confirmed": confirmed, "completed": completed,
            "wins": outcomes["win"], "draws": outcomes["draw"], "losses": outcomes["loss"],
            "unknown": len(rows) - confirmed,
            "completion_rate": completed / len(rows) if rows else 0.0,
            "score_rate": (outcomes["win"] + .5 * outcomes["draw"]) / confirmed if confirmed else None,
            "win_rate": outcomes["win"] / confirmed if confirmed else None,
            "failures": dict(sorted(failures.items())),
            "failure_sessions": dict(sorted(failure_sessions.items())),
            "human_overrides": sum(row.get("human_overrides", 0) for row in rows),
            "corrections": sum(row.get("corrections", 0) for row in rows),
            "recommendation_actual_comparisons": comparisons,
            "recommendation_actual_matches": matches,
            "recommendation_alignment": matches / comparisons if comparisons else None,
            "auto_execution_attempts": attempts, "auto_execution_confirmed": executions,
            "auto_execution_success": executions / attempts if attempts else None}


def summarize_sessions(root: Path) -> dict:
    """Count every discoverable started session, including damaged records.

    Corrupt sessions contribute an unknown result and a visible integrity
    failure. Their unverified claimed wins can never enter the score numerator.
    """
    rows, integrity_errors = [], []
    for directory in _session_directories(Path(root)):
        try:
            row = session_summary(read_session(directory))
        except (RecordingError, OSError) as error:
            row = {"session_id": directory.name, "metadata": {}, "created_at": "unknown",
                   "session_status": "interrupted", "platform_outcome": "unknown",
                   "failures": {"storage_integrity": 1}}
            integrity_errors.append({"session_id": directory.name, "error": str(error)})
        rows.append(row)
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        metadata = row.get("metadata", {})
        candidate = metadata.get("candidate", {})
        candidate_id = candidate.get("candidate_id", candidate.get("id", "unknown")) if isinstance(candidate, dict) else str(candidate)
        fingerprint = (candidate.get("fingerprint") if isinstance(candidate, dict) else None)
        if not fingerprint:
            # Older/imported profiles still separate by all frozen asset and
            # option metadata, rather than merging same-label different models.
            fingerprint = hashlib.sha256(json.dumps(candidate, sort_keys=True, ensure_ascii=False,
                                                    separators=(",", ":")).encode("utf-8")).hexdigest()
        key = (str(candidate_id), str(fingerprint), str(metadata.get("mode", "unknown")),
               str(row.get("viewer", "unknown")), str(row.get("viewer_source", "unknown")),
               str(row.get("created_at", "unknown"))[:10],
               json.dumps(metadata.get("time_control", "unknown"), sort_keys=True, ensure_ascii=False),
               bool(row.get('history_incomplete', False)))
        groups.setdefault(key, []).append(row)
    grouped = []
    for key in sorted(groups):
        candidate, fingerprint, mode, viewer, viewer_source, date, time_control, incomplete = key
        grouped.append({"candidate_id": candidate, "candidate_fingerprint": fingerprint, "mode": mode, "viewer": viewer,
                        "viewer_source": viewer_source,
                        "date": date, "time_control": json.loads(time_control), 'history_incomplete': incomplete,
                        **_aggregate(groups[key])})
    complete = [row for row in rows if not row.get('history_incomplete', False)]
    partial = [row for row in rows if row.get('history_incomplete', False)]
    return {"schema": SCHEMA, "analysis": "descriptive_platform_sessions",
            **_aggregate(complete), 'total_sessions': len(rows), 'analysis_sessions': len(partial),
            'analysis_summary': _aggregate(partial), "groups": grouped, "integrity_errors": integrity_errors,
            "session_summaries": rows}


def export_summary(root: Path, output: Path) -> Path:
    """Write group-level CSV with explicit denominators and failure counts."""
    summary = summarize_sessions(root)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["candidate_id", "candidate_fingerprint", "mode", "viewer", "viewer_source", "date", "time_control", 'history_incomplete', "sessions", "completed",
              "confirmed", "wins", "draws", "losses", "unknown", "completion_rate", "score_rate",
              "win_rate", "failures", "failure_sessions", "human_overrides", "corrections",
              "recommendation_actual_comparisons", "recommendation_actual_matches", "recommendation_alignment",
              "auto_execution_attempts", "auto_execution_confirmed", "auto_execution_success"]
    with output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for group in summary["groups"]:
            row = {key: group.get(key) for key in fields}
            for key in ("time_control", "failures", "failure_sessions"):
                row[key] = json.dumps(row[key], ensure_ascii=False, sort_keys=True)
            writer.writerow(row)
    return output
