"""Nine-file/ten-rank geometry in physical capture-client pixels."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class BoardGeometry:
    """The first and last intersection, not the wooden board's outside edge."""

    left: float
    top: float
    right: float
    bottom: float
    red_bottom: bool = True

    def __post_init__(self) -> None:
        for name in ("left", "top", "right", "bottom"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite physical-pixel coordinate")
        if self.right <= self.left or self.bottom <= self.top:
            raise ValueError("board intersections require right > left and bottom > top")
        if not isinstance(self.red_bottom, bool):
            raise ValueError("red_bottom must be a boolean")

    @property
    def file_spacing(self) -> float:
        return (self.right - self.left) / 8

    @property
    def rank_spacing(self) -> float:
        return (self.bottom - self.top) / 9

    def point(self, square: str) -> tuple[int, int]:
        if not isinstance(square, str) or len(square) != 2 or square[0] not in "abcdefghi" or square[1] not in "0123456789":
            raise ValueError(f"invalid board square {square!r}")
        file_index = ord(square[0]) - ord("a")
        rank = int(square[1])
        column, row = (file_index, 9 - rank) if self.red_bottom else (8 - file_index, rank)
        return round(self.left + column * self.file_spacing), round(self.top + row * self.rank_spacing)

    def square_at(self, x: float, y: float) -> str | None:
        if not math.isfinite(x) or not math.isfinite(y):
            return None
        # point() rounds to actual screen pixels, so accept that same rounded
        # perimeter even for fractional calibration coordinates.
        if not round(self.left) <= x <= round(self.right) or not round(self.top) <= y <= round(self.bottom):
            return None
        column = max(0, min(8, round((x - self.left) / self.file_spacing)))
        row = max(0, min(9, round((y - self.top) / self.rank_spacing)))
        file_index, rank = (column, 9 - row) if self.red_bottom else (8 - column, row)
        return f"{chr(ord('a') + file_index)}{rank}"

    def to_dict(self) -> dict[str, float | bool]:
        return {"left": self.left, "top": self.top, "right": self.right, "bottom": self.bottom, "red_bottom": self.red_bottom}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BoardGeometry":
        try:
            return cls(data["left"], data["top"], data["right"], data["bottom"], data.get("red_bottom", True))
        except (KeyError, TypeError) as exc:
            raise ValueError("incomplete board geometry") from exc
