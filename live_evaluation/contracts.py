"""Small shared contracts. Importing this module never touches a desktop."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any

MOVE_PATTERN = re.compile(r'^[a-i][0-9][a-i][0-9]$')
PIECES = frozenset('RNBAKCP rnbakcp'.replace(' ', ''))
BOARD_LABELS = PIECES | frozenset('.Xx')
# Glyph acceptance is distinct from player-side/orientation certainty and from
# the higher threshold used to retain unassisted OCR in the successful cache.
BOARD_CONFIDENCE_THRESHOLD = .70


def require_move(move: str) -> str:
    if not isinstance(move, str) or not MOVE_PATTERN.fullmatch(move):
        raise ValueError('Move must be four coordinates, for example a3a4')
    if move[:2] == move[2:]:
        raise ValueError('Source and destination must differ')
    return move


@dataclass(frozen=True)
class MoveSuggestion:
    move: str
    position_hash: str
    candidate_id: str
    elapsed_ms: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        require_move(self.move)
        if not self.position_hash or not self.candidate_id:
            raise ValueError('Suggestion requires a position and a candidate')
        if not math.isfinite(self.elapsed_ms) or self.elapsed_ms < 0:
            raise ValueError('Elapsed time must be finite and nonnegative')

    def to_dict(self) -> dict:
        return {'move': self.move, 'position_hash': self.position_hash,
                'candidate_id': self.candidate_id, 'elapsed_ms': self.elapsed_ms,
                'info': dict(self.info)}
