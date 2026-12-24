"""Authorized observations, without any initial hidden-piece assignment."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from typing import Mapping

from .jieqi_layout import DARK_TEMPLATE, START_FEN, PIECE_COUNTS, PIECE_ORDER, square_index
from .contracts import BOARD_LABELS, require_move


class ObservationError(ValueError):
    """Observation needs correction before another model query."""


def _snapshot_fen(board, side):
    """Public prior: missing identities may be on-board or already captured."""
    if len(board) != 90 or any(p not in BOARD_LABELS for p in board):
        raise ObservationError('当前棋盘尚未读全')
    if side not in ('w', 'b'):
        raise ObservationError('Side must be w or b')
    for king in 'Kk':
        if board.count(king) != 1:
            raise ObservationError('当前棋盘须各有一个将/帅')
        rank, file = divmod(board.index(king), 9)
        if file not in (3, 4, 5) or rank not in ((0, 1, 2) if king == 'K' else (7, 8, 9)):
            raise ObservationError('将/帅须在各自九宫内，请复核棋盘朝向与字形')
    red_king, black_king = board.index('K'), board.index('k')
    if red_king % 9 == black_king % 9 and all(board[i] == '.' for i in range(red_king + 9, black_king, 9)):
        raise ObservationError('将帅照面，请等待动画结束或复核棋盘')
    for i, p in enumerate(board):
        if p in 'Xx' and (DARK_TEMPLATE[i] in '.Kk' or DARK_TEMPLATE[i].isupper() != p.isupper()):
            square=chr(97+i%9)+str(i//9);color='红方' if p=='X' else '黑方'
            raise ObservationError(f'{square} 被识别为{color}暗子，请复核该格的占位或颜色')
    pool = ''
    for upper, dark in ((True, 'X'), (False, 'x')):
        if sum(p != '.' and p.isupper() == upper for p in board) > 16:
            raise ObservationError('当前棋盘单方棋子超过 16 枚')
        remaining = 0
        for kind in PIECE_ORDER:
            piece = kind if upper else kind.lower()
            count = PIECE_COUNTS[kind] - board.count(piece)
            if count < 0:
                raise ObservationError('可见棋子超过标准库存')
            remaining += count
            if count and dark in board:
                pool += piece + str(count)
        if remaining < board.count(dark):
            raise ObservationError('剩余身份不足以分配给暗子')
    ranks = []
    for rank in range(9, -1, -1):
        row = ''; empty = 0
        for p in board[rank * 9:rank * 9 + 9]:
            if p == '.': empty += 1
            else:
                if empty: row += str(empty); empty = 0
                row += p
        if empty: row += str(empty)
        ranks.append(row)
    return '/'.join(ranks) + f' {side} {pool or "-"} 0 1'


def _root_board(fen):
    try:
        ranks = fen.split()[0].split('/')
        if len(ranks) != 10: raise ValueError()
        rows = [tuple(c for p in row for c in ('.' * int(p) if p in '123456789' else p)) for row in ranks]
        if any(len(row) != 9 for row in rows): raise ValueError()
        return tuple(c for row in reversed(rows) for c in row)
    except (AttributeError, IndexError, ValueError, TypeError) as error:
        raise ObservationError('Invalid snapshot FEN') from error


@dataclass(frozen=True)
class ObservedPosition:
    board: tuple[str, ...]
    side_to_move: str
    viewer: str
    history: tuple[str, ...] = ()
    revision: int = 0
    base_fen: str | None = None

    def __post_init__(self):
        if len(self.board) != 90 or any(p not in BOARD_LABELS for p in self.board):
            raise ObservationError('Confirmed board needs 90 known visible labels; dark identities stay X/x')
        if self.side_to_move not in ('w', 'b') or self.viewer not in ('w', 'b'):
            raise ObservationError('Side must be w (red) or b (black)')
        if type(self.revision) is not int or self.revision < 0:
            raise ObservationError('Revision must be a nonnegative integer')
        if not isinstance(self.board, tuple) or not isinstance(self.history, tuple):
            raise ObservationError('Position containers must be immutable tuples')

    @classmethod
    def initial(cls, viewer: str = 'w') -> 'ObservedPosition':
        board = tuple(p if p in '.Kk' else ('X' if p.isupper() else 'x') for p in DARK_TEMPLATE)
        return cls(board, 'w', viewer)

    @classmethod
    def from_snapshot(cls, board, side_to_move: str, viewer: str, revision: int = 0):
        board = tuple(board)
        return cls(board, side_to_move, viewer, revision=revision,
                   base_fen=_snapshot_fen(board, side_to_move))

    def base_position(self):
        if self.base_fen is None:
            return self.initial(self.viewer)
        board = _root_board(self.base_fen)
        fields = self.base_fen.split()
        if len(fields) != 5 or _snapshot_fen(board, fields[1]) != self.base_fen:
            raise ObservationError('Snapshot root disagrees with public candidate inventory')
        return ObservedPosition(board, fields[1], self.viewer, base_fen=self.base_fen)

    @property
    def position_hash(self) -> str:
        payload = {**self.to_model_input(), 'revision': self.revision, 'rules': 'skyrule_Jieqi'}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    def to_model_input(self) -> dict:
        # Explicit whitelist: never feed event IDs, opponent profiles, or file paths.
        result = {'board': ''.join(self.board), 'side_to_move': self.side_to_move,
                  'viewer': self.viewer, 'history': list(self.history)}
        if self.base_fen is not None: result['base_fen'] = self.base_fen
        return result

    def to_dict(self) -> dict:
        return {**self.to_model_input(), 'revision': self.revision}

    def position_command(self) -> str:
        return 'position fen ' + (self.base_fen or START_FEN) + (' moves ' + ' '.join(self.history) if self.history else '')

    def oracle_command(self) -> str:
        return 'query ' + (self.base_fen or START_FEN) + ' | ' + ' '.join(self.history)

    def apply(self, move: str, revealed: str | None = None,
              captured: str | None = None) -> 'ObservedPosition':
        try:
            require_move(move)
        except ValueError as error:
            raise ObservationError(str(error)) from error
        origin, target = square_index(move[:2]), square_index(move[2:])
        mover, victim = self.board[origin], self.board[target]
        if mover == '.' or mover.isupper() != (self.side_to_move == 'w'):
            raise ObservationError('Source is not a piece of the side to move')
        if victim != '.' and mover.isupper() == victim.isupper():
            raise ObservationError('Destination contains a friendly piece')
        token = move
        if mover in 'Xx':
            if (not isinstance(revealed, str) or len(revealed) != 1
                    or revealed.upper() not in PIECE_COUNTS
                    or revealed.isupper() != mover.isupper()):
                raise ObservationError('Read and confirm the revealed piece identity (R/N/B/A/C/P)')
            mover = revealed
            token += revealed
        elif revealed is not None:
            raise ObservationError('A visible mover must not have a reveal suffix')
        if captured is not None:
            if victim not in 'Xx' or self.side_to_move != self.viewer:
                raise ObservationError('Only our observed capture of a dark piece may add a private identity')
            if (not isinstance(captured, str) or len(captured) != 1
                    or captured.upper() not in PIECE_COUNTS
                    or captured.isupper() != victim.isupper()):
                raise ObservationError('Captured identity has the wrong color or type')
            token += captured
        history = self.history + (token,)
        known = ''.join(t[4:] for t in history)
        root_board = self.base_position().board if self.base_fen else ()
        for kind, limit in PIECE_COUNTS.items():
            for piece in (kind, kind.lower()):
                if known.count(piece) + root_board.count(piece) > limit:
                    raise ObservationError('Observed identities exceed the initial material inventory')
        board = list(self.board)
        board[origin], board[target] = '.', mover
        return ObservedPosition(tuple(board), 'b' if self.side_to_move == 'w' else 'w',
                                self.viewer, history, self.revision + 1, self.base_fen)

    def apply_token(self, token: str) -> 'ObservedPosition':
        if not isinstance(token, str) or len(token) not in (4, 5, 6):
            raise ObservationError('Bad observed-history token')
        try:
            require_move(token[:4])
            dark_mover = self.board[square_index(token[:2])] in 'Xx'
        except ValueError as error:
            raise ObservationError(str(error)) from error
        suffix = token[4:]
        revealed = suffix[0] if dark_mover and suffix else None
        private = suffix[1:] if dark_mover else suffix
        return self.apply(token[:4], revealed, private or None)

    @classmethod
    def from_dict(cls, data: Mapping) -> 'ObservedPosition':
        if not isinstance(data, Mapping):
            raise ObservationError('Checkpoint must be a JSON object')
        viewer = data.get('viewer', 'w')
        position = cls(tuple('.' * 90), 'w', viewer, base_fen=data.get('base_fen')).base_position()
        tokens = data.get('history', [])
        if not isinstance(tokens, (list, tuple)):
            raise ObservationError('Checkpoint history must be a list')
        for token in tokens:
            position = position.apply_token(token)
        if tuple(data.get('board', ())) != position.board or data.get('side_to_move') != position.side_to_move:
            raise ObservationError('Checkpoint board disagrees with its observed history')
        revision = data.get('revision', len(tokens))
        if type(revision) is not int or revision < len(tokens):
            raise ObservationError('Checkpoint revision precedes its history')
        return replace(position, revision=revision)
