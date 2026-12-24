"""Turn synchronization from complete public observations and authorized history."""
from dataclasses import dataclass

from .observed_state import ObservedPosition
from .perception import infer_transition
from .recognition import ScreenObservation


@dataclass(frozen=True)
class SyncDecision:
    action: str
    reason: str
    move: str | None = None
    revealed: str | None = None


def plan_sync(position: ObservedPosition, observation: ScreenObservation, legal_moves,
              *, initial_verified: bool) -> SyncDecision:
    if not observation.complete:
        return SyncDecision('wait', observation.reason or '等待棋盘清晰、棋子身份读全')
    if observation.viewer is not None and observation.viewer_confidence >= .90 and observation.viewer != position.viewer:
        return SyncDecision('conflict', '平台阵营标记与本局已确认阵营不同，请核对')
    if observation.board == position.board:
        return SyncDecision('current' if initial_verified else 'initial', '当前棋盘已同步')
    found = infer_transition(position, observation.board, legal_moves, observation.confidence)
    if found:
        return SyncDecision('move' if initial_verified else 'opening', '已核对唯一合法着法', *found)
    return SyncDecision('snapshot', '棋盘与记录无法衔接，将以当前棋盘建立新分析起点')
