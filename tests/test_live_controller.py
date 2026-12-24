"""Behavior tests for screen-only information and two-click transactions."""
from __future__ import annotations

import threading
import unittest

from live_evaluation.contracts import MoveSuggestion
from live_evaluation.observed_state import ObservedPosition, ObservationError
from live_evaluation.controller import LiveController, ControllerError


class EventSink:
    def __init__(self):
        self.events = []

    def append(self, event_type, payload):
        self.events.append((event_type, payload))


class Grid:
    def point(self, square):
        return (ord(square[0]) - 97, int(square[1]))


class ClickPort:
    def __init__(self, fail_guard=0, cancel=None):
        self.clicks = []
        self.guards = 0
        self.fail_guard = fail_guard
        self.cancel = cancel

    def guard(self, x, y):
        self.guards += 1
        if self.guards == self.fail_guard:
            raise RuntimeError('window moved')

    def click(self, x, y):
        self.clicks.append((x, y))
        if self.cancel:
            self.cancel.set()


class ObservationTests(unittest.TestCase):
    def test_initial_state_has_no_hidden_assignments(self):
        position = ObservedPosition.initial()
        self.assertEqual(len(position.board), 90)
        self.assertEqual(position.board.count('X'), 15)
        self.assertEqual(position.board.count('x'), 15)
        self.assertEqual(position.board[4], 'K')
        self.assertNotIn('true_layout', position.to_model_input())
        self.assertNotIn('seed', position.to_model_input())

    def test_dark_move_requires_observed_reveal(self):
        position = ObservedPosition.initial()
        with self.assertRaises(ObservationError):
            position.apply('a3a4')
        after = position.apply('a3a4', revealed='R')
        self.assertEqual(after.history, ('a3a4R',))
        self.assertEqual(after.board[36], 'R')
        self.assertEqual(position.board[27], 'X')
        self.assertIn('a3a4R', after.position_command())

    def test_wrong_color_or_spurious_private_suffix_rejected(self):
        position = ObservedPosition.initial()
        for revealed in ('r', 'K', 'X', 'R\nisready'):
            with self.assertRaises(ObservationError):
                position.apply('a3a4', revealed=revealed)
        with self.assertRaises(ObservationError):
            position.apply('a3a4', revealed='R', captured='p')

    def test_unknown_dark_capture_stays_unknown(self):
        p = ObservedPosition.initial().apply('a3a4', revealed='R')
        p = p.apply('a6a5', revealed='p')
        # State transitions validate observations; full move legality is the oracle's job.
        p = p.apply('a4a9')
        self.assertEqual(p.history[-1], 'a4a9')
        self.assertEqual(p.board[81], 'R')
        self.assertEqual(p.board.count('x'), 13)

    def test_opponent_private_capture_never_added(self):
        p = ObservedPosition.initial().apply('a3a4', revealed='P')
        with self.assertRaises(ObservationError):
            p.apply('a9a0', revealed='r', captured='R')

    def test_checkpoint_rebuilds_history_and_rejects_fabricated_board(self):
        p = ObservedPosition.initial('b').apply('a3a4', revealed='P')
        saved = p.to_dict()
        self.assertEqual(ObservedPosition.from_dict(saved), p)
        saved['board'] = '.' * 90
        with self.assertRaises(ObservationError):
            ObservedPosition.from_dict(saved)

    def test_same_board_with_different_history_has_different_hash(self):
        p = ObservedPosition.initial()
        q = ObservedPosition(p.board, p.side_to_move, p.viewer, ('a0a1R',), 1)
        self.assertNotEqual(p.position_hash, q.position_hash)


class ControllerTests(unittest.TestCase):
    def make_controller(self, mode='auto', viewer='w'):
        sink = EventSink()
        controller = LiveController(ObservedPosition.initial(viewer), 'default', mode, sink)
        return controller, sink

    def recommend(self, controller, move='a3a4'):
        suggestion = MoveSuggestion(move, controller.position.position_hash, 'default')
        controller.set_suggestion(suggestion, legal_moves=['a3a4', 'c3c4'])
        return suggestion

    def test_auto_sends_two_clicks_without_advancing_observation(self):
        controller, sink = self.make_controller()
        self.recommend(controller)
        port = ClickPort()
        controller.execute(Grid(), port)
        self.assertEqual(port.clicks, [(0, 3), (0, 4)])
        self.assertEqual(port.guards, 2)
        self.assertEqual(controller.phase, 'awaiting_confirmation')
        self.assertEqual(controller.position.history, ())
        with self.assertRaises(ControllerError):
            controller.execute(Grid(), port)
        self.assertEqual(len(port.clicks), 2)

    def test_opponent_turn_and_manual_mode_never_click(self):
        for mode, viewer in [('auto', 'b'), ('manual', 'w')]:
            controller, _ = self.make_controller(mode, viewer)
            port = ClickPort()
            if viewer == 'w':
                self.recommend(controller)
            with self.assertRaises(ControllerError):
                controller.execute(Grid(), port)
            self.assertEqual(port.clicks, [])

    def test_window_change_between_clicks_pauses(self):
        controller, sink = self.make_controller()
        self.recommend(controller)
        port = ClickPort(fail_guard=2)
        with self.assertRaises(ControllerError):
            controller.execute(Grid(), port)
        self.assertEqual(port.clicks, [(0, 3)])
        self.assertEqual(controller.phase, 'paused')
        self.assertTrue(any(t == 'failure' for t, _ in sink.events))

    def test_pause_after_source_stops_destination(self):
        controller, _ = self.make_controller()
        self.recommend(controller)
        cancel = threading.Event()
        port = ClickPort(cancel=cancel)
        with self.assertRaises(ControllerError):
            controller.execute(Grid(), port, cancel)
        self.assertEqual(len(port.clicks), 1)

    def test_stale_or_illegal_suggestion_rejected(self):
        controller, _ = self.make_controller()
        with self.assertRaises(ControllerError):
            controller.set_suggestion(MoveSuggestion('a3a4', 'old', 'default'), ['a3a4'])
        with self.assertRaises(ControllerError):
            controller.set_suggestion(MoveSuggestion('a0a9', controller.position.position_hash, 'default'), ['a3a4'])

    def test_suggestion_cannot_be_replaced_before_current_move_is_resolved(self):
        controller,sink=self.make_controller()
        first=self.recommend(controller,'a3a4')
        with self.assertRaises(ControllerError):
            controller.set_suggestion(MoveSuggestion('c3c4',controller.position.position_hash,'default'),
                                      ['a3a4','c3c4'])
        self.assertIs(controller.suggestion,first)
        self.assertEqual(sum(name=='recommendation' for name,_ in sink.events),1)

    def test_missing_reveal_does_not_advance_and_manual_override_logged(self):
        controller, sink = self.make_controller('manual')
        self.recommend(controller)
        with self.assertRaises(ObservationError):
            controller.confirm_move('c3c4', legal_moves=['c3c4'])
        self.assertEqual(controller.position.history, ())
        controller.confirm_move('c3c4', revealed='P', legal_moves=['c3c4'])
        self.assertEqual(controller.position.history, ('c3c4P',))
        self.assertIsNone(controller.suggestion)
        self.assertTrue(any(t == 'human_override' for t, _ in sink.events))

    def test_confirm_requires_oracle_legal_moves(self):
        controller, _ = self.make_controller('manual')
        with self.assertRaises(ControllerError):
            controller.confirm_move('a3a4', revealed='P', legal_moves=['c3c4'])

    def test_pending_auto_action_cannot_be_rearmed_on_same_position(self):
        controller, _ = self.make_controller()
        self.recommend(controller)
        controller.execute(Grid(), ClickPort())
        controller.pause('ack timeout')
        controller.resume()
        with self.assertRaises(ControllerError):
            self.recommend(controller)

    def test_confirmation_of_actual_move_clears_pending_transaction(self):
        controller, _ = self.make_controller()
        self.recommend(controller)
        controller.execute(Grid(), ClickPort())
        controller.confirm_move('a3a4', revealed='P', legal_moves=['a3a4'])
        self.assertEqual(controller.phase, 'waiting_opponent')
        self.assertIsNone(controller.suggestion)

    def test_actual_move_confirmation_while_paused_requires_explicit_resume(self):
        controller, _ = self.make_controller()
        self.recommend(controller)
        controller.execute(Grid(), ClickPort())
        controller.pause('User checking screen')
        controller.confirm_move('a3a4', revealed='P', legal_moves=['a3a4'])
        self.assertEqual(controller.position.history, ('a3a4P',))
        self.assertFalse(controller.requires_reconciliation)
        self.assertEqual(controller.phase, 'paused')
        self.assertEqual(controller.reason, 'User checking screen')
        self.assertTrue(controller._stop.is_set())
        controller.resume()
        self.assertEqual(controller.phase, 'waiting_opponent')

    def test_resume_keeps_unconfirmed_attempt_blocked(self):
        controller, _ = self.make_controller()
        h = controller.position.position_hash
        controller.restore_attempts([{'type':'execution_started', 'payload':{'position_hash':h}}])
        controller.resume()
        self.assertTrue(controller.requires_reconciliation)
        with self.assertRaises(ControllerError):
            self.recommend(controller)

    def test_worker_bound_to_old_suggestion_cannot_execute_new_one(self):
        controller, _ = self.make_controller()
        self.recommend(controller)
        port = ClickPort()
        with self.assertRaises(ControllerError):
            controller.execute(Grid(), port, expected_position_hash='old', expected_move='a3a4')
        self.assertEqual(port.clicks, [])


if __name__ == '__main__':
    unittest.main()
