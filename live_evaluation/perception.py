"""Conservative transition inference from visible, classified square labels."""
from __future__ import annotations

import math
from typing import Iterable, Sequence

from .jieqi_layout import square_index
from .contracts import BOARD_CONFIDENCE_THRESHOLD
from .observed_state import ObservedPosition, ObservationError


def is_initial_board(labels: Sequence[str]) -> bool:
    return tuple(labels) == ObservedPosition.initial().board


def infer_transition(position: ObservedPosition, labels: Sequence[str],
                     legal_moves: Iterable[str], confidence: Sequence[float] | None = None,
                     threshold: float = BOARD_CONFIDENCE_THRESHOLD) -> tuple[str, str | None] | None:
    if len(labels) != 90 or '?' in labels or tuple(labels) == position.board:
        return None
    if confidence is not None and (len(confidence) != 90 or any(
            not math.isfinite(c) or c < threshold for c in confidence)):
        return None
    matches = []
    for move in legal_moves:
        try:
            source, target = square_index(move[:2]), square_index(move[2:])
            revealed = labels[target] if position.board[source] in 'Xx' else None
            after = position.apply(move, revealed=revealed)
        except (ValueError, IndexError, ObservationError):
            continue
        if after.board == tuple(labels):
            matches.append((move, revealed))
    return matches[0] if len(matches) == 1 else None
