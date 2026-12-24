"""Public Jieqi board geometry and standard inventory constants.

Dark squares move according to the fixed initial template piece on that square;
their true identity remains hidden until revealed. Kings start visible.
"""

from __future__ import annotations

# 90-character map matching Position::DarkPieces, rank 0 first, file a to i.
DARK_TEMPLATE = (
    "RNBAKABNR"
    "........."
    ".C.....C."
    "P.P.P.P.P"
    "........."
    "........."
    "p.p.p.p.p"
    ".c.....c."
    "........."
    "rnbakabnr"
)

PIECE_ORDER = ("R", "A", "C", "P", "N", "B")
PIECE_COUNTS = {"R": 2, "A": 2, "C": 2, "P": 5, "N": 2, "B": 2}
START_FEN = (
    "xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX "
    "w R2A2C2P5N2B2r2a2c2p5n2b2 0 1"
)


def square_name(square: int) -> str:
    return chr(ord("a") + square % 9) + str(square // 9)


def square_index(name: str) -> int:
    if len(name) != 2 or name[0] < "a" or name[0] > "i" or name[1] < "0" or name[1] > "9":
        raise ValueError(f"bad square {name}")
    return (ord(name[0]) - ord("a")) + 9 * int(name[1])
