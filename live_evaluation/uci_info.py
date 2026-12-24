"""Helpers for parsing UCI info lines returned by AB-JChess."""

from __future__ import annotations


def parse_score(line: str) -> tuple[str | None, str | None, int | None]:
    parts = line.split()
    if "score" not in parts:
        return None, None, None
    index = parts.index("score")
    if index + 2 >= len(parts):
        return None, None, None
    kind = parts[index + 1]
    if kind not in {"cp", "mate"}:
        return None, None, None
    try:
        value = int(parts[index + 2])
    except ValueError:
        return None, None, None
    return f"{kind} {value}", kind, value


def last_full_info(window: list[str]) -> dict:
    found = {
        "depth": None,
        "score": None,
        "score_kind": None,
        "score_value": None,
        "nodes": None,
        "engine_time_ms": None,
        "pv": "",
    }
    for line in window:
        if not line.startswith("info ") or " score " not in line or " pv " not in line:
            continue
        parts = line.split()
        if "depth" in parts:
            found["depth"] = int(parts[parts.index("depth") + 1])
        score, kind, value = parse_score(line)
        found["score"] = score
        found["score_kind"] = kind
        found["score_value"] = value
        if "nodes" in parts:
            found["nodes"] = int(parts[parts.index("nodes") + 1])
        if "time" in parts:
            found["engine_time_ms"] = int(parts[parts.index("time") + 1])
        found["pv"] = " ".join(parts[parts.index("pv") + 1:])
    return found
