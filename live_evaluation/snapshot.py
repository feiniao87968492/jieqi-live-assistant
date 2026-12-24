"""Public snapshot analysis while the acting side or player is unresolved."""
from dataclasses import dataclass, replace

from .observed_state import ObservedPosition, ObservationError
from .perception import infer_transition


@dataclass(frozen=True)
class PendingAnalysis:
    position: ObservedPosition
    turn: str | None = None

    @classmethod
    def start(cls, board, revision=0):
        return cls(ObservedPosition.from_snapshot(board, 'w', 'w', revision))

    def for_side(self, side):
        # No private capture identities are stored in this public tracker.
        if self.turn == side:
            return replace(self.position, viewer=side)
        return ObservedPosition.from_snapshot(self.position.board, side, side, self.position.revision)

    def resolve(self, viewer, turn):
        return replace(self.for_side(turn), viewer=viewer)

    def find_transition(self, board, legal_by_side, confidence):
        found = []
        for side in ((self.turn,) if self.turn else ('w', 'b')):
            move = infer_transition(self.for_side(side), board, legal_by_side.get(side, ()), confidence)
            if move: found.append((side, *move))
        return found[0] if len(found) == 1 else None

    def advance(self, side, move, reveal):
        after = self.for_side(side).apply(move, reveal)
        return PendingAnalysis(replace(after, viewer=after.side_to_move), after.side_to_move)

    def to_dict(self):
        return {'position': self.position.to_dict(), 'turn': self.turn}

    @classmethod
    def from_dict(cls, data):
        position = ObservedPosition.from_dict(data['position'])
        turn = data.get('turn')
        if turn not in (None, 'w', 'b') or (turn is not None and turn != position.side_to_move):
            raise ObservationError('Analysis turn disagrees with its position')
        return cls(position, turn)


def restore_analysis_state(events, viewer, mode):
    """Replay saved roots as well as moves; old sessions default to the opening."""
    position = ObservedPosition.initial(viewer) if viewer in {'w', 'b'} else None
    pending = None
    for event in events:
        kind, payload = event['type'], event['payload']
        if kind in {'analysis_started', 'analysis_turn_selected', 'analysis_move_observed'}:
            pending = PendingAnalysis.from_dict(payload['analysis'])
            position = None; mode = 'manual'
        elif kind == 'analysis_resolved':
            position = ObservedPosition.from_dict(payload['position'])
            pending = None; mode = 'manual'
        elif kind in {'move_executed', 'correction'} and 'after' in payload:
            position = ObservedPosition.from_dict(payload['after'])
            pending = None
        elif kind == 'execution_mode_changed':
            mode = payload['mode']
    return position, pending, mode
