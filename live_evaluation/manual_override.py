"""Manual selection of visible board labels on unread intersections."""
from __future__ import annotations

from dataclasses import replace
import math

from . import jieqi_layout
from .contracts import BOARD_LABELS


RED_MENU_ITEMS = (
    ('红 车 (R)', 'R'), ('红 马 (N)', 'N'), ('红 相 (B)', 'B'), ('红 仕 (A)', 'A'),
    ('红 帅 (K)', 'K'), ('红 炮 (C)', 'C'), ('红 兵 (P)', 'P'), ('红 暗子 (X)', 'X'),
)
BLACK_MENU_ITEMS = (
    ('黑 车 (r)', 'r'), ('黑 马 (n)', 'n'), ('黑 象 (b)', 'b'), ('黑 士 (a)', 'a'),
    ('黑 将 (k)', 'k'), ('黑 炮 (c)', 'c'), ('黑 卒 (p)', 'p'), ('黑 暗子 (x)', 'x'),
)
EMPTY_MENU_ITEM = ('空格 (.)', '.')


def square_index(square: str) -> int:
    if not isinstance(square, str):
        raise ValueError(f'Invalid board square {square!r}')
    return jieqi_layout.square_index(square)


def index_square(index: int) -> str:
    if type(index) is not int or not 0 <= index < 90:
        raise ValueError(f'Invalid square index {index!r}')
    return jieqi_layout.square_name(index)


def validate_manual_label(label: str) -> str:
    if not isinstance(label, str) or label not in BOARD_LABELS:
        raise ValueError(f'Invalid manual board label {label!r}')
    return label


def build_piece_menu_items(square: str, *, prefer_red: bool | None = None) -> list[dict]:
    square_index(square)
    groups = (BLACK_MENU_ITEMS, RED_MENU_ITEMS) if prefer_red is False else (RED_MENU_ITEMS, BLACK_MENU_ITEMS)
    items = []
    for group in (*groups, (EMPTY_MENU_ITEM,)):
        if items:
            items.append({'type': 'separator'})
        items.extend({'type': 'item', 'label': display, 'code': code} for display, code in group)
    return items


def unread_square_color_hint(observation, square: str) -> bool | None:
    if observation is None:
        return None
    readings = observation.evidence.get('glyph_readings', {})
    red = readings.get(str(square_index(square)), {}).get('red')
    return red if isinstance(red, bool) else None


def find_clickable_unread_square(geometry, unread_squares, image_x: float, image_y: float,
                                *, radius_ratio: float = 0.48) -> str | None:
    if geometry is None or not unread_squares:
        return None
    max_dist = min(geometry.file_spacing, geometry.rank_spacing) * radius_ratio
    closest = None
    best_distance = math.inf
    for square in unread_squares:
        center_x, center_y = geometry.point(square)
        distance = math.hypot(image_x - center_x, image_y - center_y)
        if distance < best_distance:
            closest, best_distance = square, distance
    return closest if best_distance <= max_dist else None


def manual_square_evidence(square: str, label: str, pixel_hash: str | None) -> dict:
    entry = {'square': square, 'label': label, 'source': 'manual_board_select'}
    if pixel_hash:
        entry['pixel_hash'] = pixel_hash
    return entry


def apply_manual_square_to_observation(observation, square: str, label: str, *, pixel_hash: str | None = None):
    index = square_index(square)
    validate_manual_label(label)
    if observation is None or observation.scene != 'board' or observation.geometry is None:
        raise ValueError('Manual selection requires a board with geometry')
    board = list(observation.board)
    confidence = list(observation.confidence)
    board[index] = label
    confidence[index] = 1.0
    evidence = dict(observation.evidence)
    overrides = dict(evidence.get('manual_overrides', {}))
    overrides[str(index)] = manual_square_evidence(square, label, pixel_hash)
    evidence['manual_overrides'] = overrides
    return replace(observation, board=tuple(board), confidence=tuple(confidence), evidence=evidence)
