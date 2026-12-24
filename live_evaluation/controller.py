"""Single-game state machine and guarded source/destination click transactions."""
from __future__ import annotations

from dataclasses import replace
import threading
from typing import Iterable

from .contracts import MoveSuggestion
from .observed_state import ObservedPosition


class ControllerError(RuntimeError):
    pass


class LiveController:
    def __init__(self, position: ObservedPosition, candidate_id: str,
                 mode: str = 'manual', recorder=None):
        if mode not in ('manual', 'auto'):
            raise ControllerError('Mode must be manual or auto')
        self.position = position
        self.candidate_id = candidate_id
        self.mode = mode
        self.recorder = recorder
        self.suggestion: MoveSuggestion | None = None
        self.phase = self._turn_phase()
        self.reason = ''
        self._attempted: set[str] = set()
        self._stop = threading.Event()
        self._lock = threading.RLock()

    def _turn_phase(self):
        return 'waiting_our_turn' if self.position.side_to_move == self.position.viewer else 'waiting_opponent'

    def _record(self, event_type: str, payload: dict):
        if self.recorder:
            self.recorder.append(event_type, payload)

    @property
    def requires_reconciliation(self) -> bool:
        return self.position.position_hash in self._attempted

    def set_suggestion(self, suggestion: MoveSuggestion, legal_moves: Iterable[str]):
        with self._lock:
            if self.phase in ('paused', 'finished', 'awaiting_confirmation', 'suggestion_ready'):
                raise ControllerError('Controller is paused, finished, or awaiting actual move confirmation')
            if self.position.side_to_move != self.position.viewer:
                raise ControllerError('It is the opponent turn')
            if suggestion.position_hash != self.position.position_hash or suggestion.candidate_id != self.candidate_id:
                raise ControllerError('Stale position or wrong candidate')
            if self.position.position_hash in self._attempted:
                raise ControllerError('An action was already attempted here; confirm or correct the actual position')
            if suggestion.move not in legal_moves:
                raise ControllerError('Model suggestion is not an oracle-legal move')
            self._record('recommendation', suggestion.to_dict())
            self.suggestion = suggestion
            self.phase = 'suggestion_ready'

    def execute(self, geometry, click_port, cancel_event=None, *,
                expected_position_hash=None, expected_move=None):
        with self._lock:
            if self.mode != 'auto' or self.phase != 'suggestion_ready' or self.suggestion is None:
                raise ControllerError('No automatic move is ready')
            if self.suggestion.position_hash != self.position.position_hash:
                raise ControllerError('Suggestion is stale')
            if ((expected_position_hash is not None and expected_position_hash != self.position.position_hash)
                    or (expected_move is not None and expected_move != self.suggestion.move)):
                raise ControllerError('The asynchronous execution request is stale')
            if self.position.side_to_move != self.position.viewer:
                raise ControllerError('It is the opponent turn')
            if self.position.position_hash in self._attempted:
                raise ControllerError('This position already has an attempted action')
            if self._stop.is_set() or (cancel_event is not None and cancel_event.is_set()):
                raise ControllerError('Execution was cancelled')
            self._attempted.add(self.position.position_hash)
            move = self.suggestion.move
            clicks_sent = 0
            try:
                self._record('execution_started', {'move': move, 'position_hash': self.position.position_hash})
                for square in (move[:2], move[2:]):
                    if self._stop.is_set() or (cancel_event is not None and cancel_event.is_set()):
                        raise ControllerError('Paused before destination click')
                    x, y = geometry.point(square)
                    click_port.guard(x, y)
                    if self._stop.is_set() or (cancel_event is not None and cancel_event.is_set()):
                        raise ControllerError('Paused after window verification')
                    click_port.click(x, y)
                    clicks_sent += 1
                    self._record('click_sent', {'move': move, 'square': square, 'click_number': clicks_sent})
                self._record('execution_sent', {'move': move, 'clicks_sent': clicks_sent,
                                                'confirmed': False})
                self.phase = 'awaiting_confirmation'
            except Exception as error:
                self.phase, self.reason = 'paused', str(error)
                self._stop.set()
                self._record('failure', {'kind': 'execution', 'detail': str(error),
                                         'clicks_sent': clicks_sent, 'move': move})
                raise ControllerError(str(error)) from error

    def confirm_move(self, move: str, *, legal_moves: Iterable[str],
                     revealed: str | None = None, captured: str | None = None,
                     evidence: dict | None = None):
        with self._lock:
            if self.phase == 'finished':
                raise ControllerError('Session is finished')
            if move not in legal_moves:
                raise ControllerError('Observed move is not legal under the authorized history')
            before = self.position
            after = before.apply(move, revealed, captured)
            own = before.side_to_move == before.viewer
            suggested = self.suggestion.move if self.suggestion else None
            if own and suggested is not None and move != suggested:
                self._record('human_override', {'recommended_move': suggested, 'actual_move': move,
                                               'position_hash': before.position_hash})
            self._record('move_executed', {'move': move, 'token': after.history[-1],
                'execution_mode': self.mode, 'confirmed': True,
                'side': before.side_to_move, 'own_move': own,
                'recommended_move': suggested, 'position_hash': before.position_hash,
                'before': before.to_dict(), 'after': after.to_dict(), 'evidence': evidence})
            self.position = after
            self.suggestion = None
            if self.phase != 'paused':
                self.reason = ''
                self._stop.clear()
                self.phase = self._turn_phase()

    def pause(self, reason: str = 'User pause'):
        self._stop.set()  # Immediate even while execute owns the lock.
        with self._lock:
            if self.phase == 'finished':
                return
            self.phase, self.reason = 'paused', reason
            self._record('paused', {'reason': reason})

    def resume(self):
        with self._lock:
            if self.phase == 'finished':
                raise ControllerError('Session is finished')
            self._stop.clear()
            self.suggestion = None
            self.phase = self._turn_phase()
            self.reason = ''
            self._record('resumed', {'position_hash': self.position.position_hash,
                                     'requires_confirmation': self.position.position_hash in self._attempted})

    def correct_history(self, tokens: Iterable[str], *, reason: str):
        """Explicit correction invalidates every old suggestion and never resumes clicks."""
        self._stop.set()
        with self._lock:
            if self.phase == 'finished':
                raise ControllerError('Session is finished')
            after = self.position.base_position()
            for token in tokens:
                after = after.apply_token(token)
            after = replace(after, revision=max(self.position.revision + 1, after.revision))
            self._record('correction', {'reason': reason, 'before': self.position.to_dict(),
                                         'after': after.to_dict()})
            self.position, self.suggestion = after, None
            self.phase, self.reason = 'paused', 'History corrected; verify platform before resuming'

    def restore_attempts(self, events: Iterable[dict]):
        """Crash recovery must preserve the once-only execution barrier."""
        with self._lock:
            for event in events:
                if event.get('type') == 'execution_started':
                    value = event.get('payload', {}).get('position_hash')
                    if isinstance(value, str):
                        self._attempted.add(value)
            self._stop.set()
            self.phase, self.reason = 'paused', 'Restored; confirm any outstanding click before continuing'

    def finish(self):
        self._stop.set()
        with self._lock:
            self.phase, self.suggestion = 'finished', None
