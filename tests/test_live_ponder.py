"""Speculative searches never become observations or delay a real turn."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

from live_evaluation.contracts import MoveSuggestion
from live_evaluation.engine_adapter import EngineCancelled, EngineTerminalPosition
from live_evaluation.observed_state import ObservedPosition


def opponent_root():
    return ObservedPosition.initial('w').apply('a3a4', 'P')


class BranchTests(unittest.TestCase):
    def test_dark_moves_interleave_reveals_by_remaining_inventory(self):
        from live_evaluation.ponder import reply_positions
        root = opponent_root()
        branches = list(reply_positions(root, ['a6a5', 'c6c5']))
        self.assertEqual([p.history[-1] for p in branches[:4]],
                         ['a6a5p', 'c6c5p', 'a6a5r', 'c6c5r'])
        self.assertEqual(len(branches), 12)
        self.assertTrue(all(p.viewer == 'w' and p.side_to_move == 'w' for p in branches))
        self.assertEqual(root.history, ('a3a4P',))

    def test_visible_move_has_one_branch_and_exhausted_reveals_are_omitted(self):
        from live_evaluation.ponder import reply_positions
        root = opponent_root().apply('a6a5', 'r').apply('c3c4', 'P')
        branches = list(reply_positions(root, ['a5a4', 'c6c5']))
        self.assertEqual(sum(p.history[-1] == 'a5a4' for p in branches), 1)
        # Both black rooks have been publicly revealed, leaving no rook outcome.
        root = root.apply('c6c5', 'r').apply('e3e4', 'P')
        branches = list(reply_positions(root, ['e6e5']))
        self.assertNotIn('r', [p.history[-1][4:] for p in branches])

    def test_snapshot_inventory_excludes_already_visible_identities(self):
        from live_evaluation.ponder import reply_positions
        known = opponent_root().apply('a6a5', 'r').apply('c3c4', 'P').apply('c6c5', 'r').apply('e3e4', 'P')
        root = ObservedPosition.from_snapshot(known.board, 'b', 'w', revision=20)
        branches = list(reply_positions(root, ['e6e5']))
        self.assertEqual(len(branches), 5)
        self.assertNotIn('r', [p.history[-1][4:] for p in branches])
        self.assertTrue(all(p.base_fen == root.base_fen and p.revision == 21 for p in branches))

    def test_known_piece_replies_precede_reveal_lottery(self):
        from live_evaluation.ponder import reply_positions
        root = opponent_root().apply('a6a5', 'r').apply('c3c4', 'P')
        branches = list(reply_positions(root, ['c6c5', 'a5a4', 'e6e5']))
        self.assertEqual([p.history[-1] for p in branches[:3]], ['a5a4', 'c6c5p', 'e6e5p'])


class FakeAdapter:
    block = False
    ignore_cancel = False
    error = None

    def __init__(self, spec, root, cancel_event=None, reuse_on_cancel=False):
        self.spec = spec
        self.positions = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self.closed = False

    @property
    def can_reuse(self):
        return not self.closed

    def rank_opponent_moves(self, position, **kwargs):
        self.ranked = position
        self.ranking = kwargs
        return ['a6a5' if position.board[54] != '.' else 'c6c5']

    def suggest(self, position, budget_ms=None, cancel_event=None):
        self.entered.set()
        if self.block:
            self.release.wait(2)
        if cancel_event.is_set() and not self.ignore_cancel:
            raise EngineCancelled('cancelled')
        if self.error:
            raise self.error
        self.positions.append(position)
        return MoveSuggestion('c3c4', position.position_hash, self.spec.id, 2990,
            {'legal_moves': ['c3c4'], 'budget_ms': budget_ms,
             'candidate_fingerprint': 'fingerprint'})

    def close(self):
        self.closed = True


class PonderTests(unittest.TestCase):
    def setUp(self):
        from live_evaluation.ponder import ReplyPrecomputer
        self.spec = SimpleNamespace(id='test', budget_ms=3000)
        self.instances = []
        self.created = threading.Event()
        def factory(*args, **kwargs):
            adapter = FakeAdapter(*args, **kwargs)
            self.instances.append(adapter)
            self.created.set()
            return adapter
        self.service = ReplyPrecomputer(factory)
        self.root = opponent_root()

    def tearDown(self):
        self.service.stop('test_end', clear=True, release=True)
        for adapter in self.instances:
            adapter.release.set()
        if self.service._thread:
            self.service._thread.join(3)

    def start(self):
        self.service.start(self.root, self.spec, Path('.'), 'fingerprint')

    def finish(self):
        self.service._thread.join(3)
        self.assertFalse(self.service._thread.is_alive())

    def test_completed_full_budget_result_hits_only_exact_reveal_and_context(self):
        self.start(); self.finish()
        adapter = self.instances[0]
        self.assertIs(adapter.ranked, self.root)
        self.assertEqual(len(adapter.positions), 6)
        actual = self.root.apply('a6a5', 'r')
        result = self.service.take(actual, 'fingerprint', 3000)
        self.assertEqual(result.position_hash, actual.position_hash)
        self.assertEqual(result.info['budget_ms'], 3000)
        self.assertIsNone(self.service.take(actual, 'fingerprint', 3000))
        self.assertFalse(adapter.closed)
        self.assertEqual(adapter.ranking['limit'], 6)
        self.assertEqual(adapter.ranking['budget_ms'], 800)

    def test_unpredicted_move_or_wrong_fingerprint_budget_revision_misses(self):
        actual = self.root.apply('a6a5', 'r')
        for position, fingerprint, budget in (
                (self.root.apply('c6c5', 'r'), 'fingerprint', 3000),
                (replace(actual, revision=99), 'fingerprint', 3000),
                (actual, 'different', 3000), (actual, 'fingerprint', 1000)):
            with self.subTest(position=position.history, fingerprint=fingerprint, budget=budget):
                self.start(); self.finish()
                self.assertIsNone(self.service.take(position, fingerprint, budget))

    def test_incomplete_and_late_cancelled_results_are_never_cached(self):
        with patch.object(FakeAdapter, 'block', True), patch.object(FakeAdapter, 'ignore_cancel', True):
            self.start()
            # Wait for the worker to enter the search, without relying on sleep.
            self.assertTrue(self.created.wait(1))
            adapter = self.instances[0]
            self.assertTrue(adapter.entered.wait(1))
            self.assertIsNone(self.service.take(self.root.apply('a6a5', 'p'), 'fingerprint', 3000))
            adapter.release.set(); self.finish()
            self.assertIsNone(self.service.take(self.root.apply('a6a5', 'p'), 'fingerprint', 3000))

    def test_changed_frame_preserves_completed_cache_but_pause_clears_it(self):
        self.start(); self.finish()
        self.service.stop('board_changed', clear=False)
        self.assertIsNotNone(self.service.take(self.root.apply('a6a5', 'p'), 'fingerprint', 3000))
        self.start(); self.finish()
        self.service.stop('pause', clear=True)
        self.assertIsNone(self.service.take(self.root.apply('a6a5', 'p'), 'fingerprint', 3000))

    def test_terminal_branches_and_background_errors_do_not_produce_suggestions(self):
        for error in (EngineTerminalPosition('draw', 'w', []), RuntimeError('broken engine')):
            with self.subTest(error=error), patch.object(FakeAdapter, 'error', error):
                self.start(); self.finish()
                self.assertIsNone(self.service.take(self.root.apply('a6a5', 'p'), 'fingerprint', 3000))
                if not isinstance(error, EngineTerminalPosition):
                    self.assertTrue(self.instances[-1].closed)

    def test_finished_round_is_not_repeated_on_each_poll(self):
        self.start(); self.finish()
        self.start()
        self.assertEqual(len(self.instances), 1)

    def test_close_cancels_and_joins_the_engine_worker(self):
        self.start()
        self.service.close()
        self.assertFalse(self.service._thread.is_alive())

    def test_engine_is_reused_across_completed_opponent_turns(self):
        self.start(); self.finish()
        self.service.take(self.root.apply('a6a5', 'r'), 'fingerprint', 3000)
        self.root = self.root.apply('a6a5', 'r').apply('c3c4', 'P')
        self.start(); self.finish()
        self.assertEqual(len(self.instances), 1)
        self.assertFalse(any(e['status'] == 'failed' for e in self.service.drain_events()))

    def test_cancelled_worker_returns_idle_engine_for_the_next_round(self):
        with patch.object(FakeAdapter, 'block', True):
            self.start()
            self.assertTrue(self.created.wait(1))
            adapter = self.instances[0]
            self.assertTrue(adapter.entered.wait(1))
            self.service.stop('board_changed', clear=False)
            adapter.release.set(); self.finish()
        self.service.take(self.root.apply('a6a5', 'r'), 'fingerprint', 3000)
        self.start(); self.finish()
        self.assertEqual(len(self.instances), 1)

    def test_generation_or_candidate_change_replaces_the_warm_engine(self):
        self.start(); self.finish()
        old = self.instances[0]
        self.service.stop('new_session', clear=True, release=True)
        self.finish()
        self.assertTrue(old.closed)
        self.service.start(self.root, self.spec, Path('.'), 'new-fingerprint', generation=2)
        self.finish()
        self.assertEqual(len(self.instances), 2)

    def test_same_position_in_new_generation_drops_cached_replies(self):
        self.service.start(self.root, self.spec, Path('.'), 'fingerprint', generation=1)
        self.finish()
        old = self.instances[0]
        self.service.start(self.root, self.spec, Path('.'), 'fingerprint', generation=2)
        self.finish()
        self.assertEqual(len(self.instances), 2)
        self.assertTrue(old.closed)
        self.assertEqual(self.service._generation, 2)

    def test_immediate_restart_cannot_undo_an_explicit_engine_release(self):
        with patch.object(FakeAdapter, 'block', True):
            self.start()
            self.assertTrue(self.created.wait(1))
            old = self.instances[0]
            self.assertTrue(old.entered.wait(1))
            self.service.stop('pause', clear=True, release=True)
            self.start()  # Resume before the old worker acknowledges cancellation.
            old.release.set(); self.finish()
        self.assertTrue(old.closed)
        self.start(); self.finish()
        self.assertEqual(len(self.instances), 2)


class WorkflowTests(unittest.TestCase):
    def app(self):
        from tests.test_live_app import AppBoundaryTests, Var
        from live_evaluation.ponder import ReplyPrecomputer
        app = AppBoundaryTests().async_app()
        app._precomputer = ReplyPrecomputer(FakeAdapter)
        app.precompute_var = Var(True)
        app._precompute_context = None
        app.initial_verified = True
        app._finish_pending = False
        app._session_viewer = 'w'
        app._stable_count = 2
        app._assist_notice = ''
        app.move_var = Var()
        app.project_root = Path('.')
        app.recorder = Mock()
        app._hint_timing = lambda *_: {}
        spec = SimpleNamespace(id='default', budget_ms=3000,
                               fingerprint=Mock(return_value={'fingerprint': 'fingerprint'}))
        app.adapter = SimpleNamespace(spec=spec, frozen_fingerprint={'fingerprint': 'fingerprint'},
                                      suggest=Mock(), legal_moves=Mock(return_value=['c3c4']))
        self.addCleanup(app._precomputer.stop, 'test_end', clear=True)
        return app

    def warm(self, app):
        from tests.test_live_assistance import observed
        app.controller.position = opponent_root()
        app.controller.phase = 'waiting_opponent'
        app._observation = observed(app.controller.position)
        app._update_precompute()
        self.assertIsNotNone(app._precomputer._thread)
        app._precomputer._thread.join(3)

    def complete_hint(self, app):
        name, _, done, value, error, _, current = app._results.get(timeout=2)
        self.assertEqual(name, 'hint')
        self.assertIsNone(error)
        self.assertTrue(current())
        app._jobs.discard(name)
        done(value)

    def test_hit_uses_existing_recommendation_and_auto_execution_path(self):
        app = self.app(); self.warm(app)
        app.controller.position = opponent_root().apply('a6a5', 'r')
        app.controller.phase = 'waiting_our_turn'
        app.controller.mode = 'auto'
        app._execute = Mock()
        app._request_hint(); self.complete_hint(app)
        self.assertEqual(app.controller.suggestion.move, 'c3c4')
        app.adapter.suggest.assert_not_called()
        app.adapter.spec.fingerprint.assert_called_once()
        app.adapter.legal_moves.assert_called_once_with(app.controller.position)
        app._execute.assert_called_once()

    def test_miss_falls_back_without_waiting_for_background(self):
        app = self.app()
        with patch.object(FakeAdapter, 'block', True):
            app.controller.position = opponent_root()
            app.controller.phase = 'waiting_opponent'
            from tests.test_live_assistance import observed
            app._observation = observed(app.controller.position)
            app._update_precompute()
            actual = opponent_root().apply('c6c5', 'r')
            app.controller.position = actual
            app.controller.phase = 'waiting_our_turn'
            app.adapter.suggest.return_value = MoveSuggestion('c3c4', actual.position_hash, 'default',
                                                            info={'legal_moves': ['c3c4']})
            app._request_hint(); self.complete_hint(app)
            self.assertEqual(app.controller.phase, 'suggestion_ready')
            app.adapter.suggest.assert_called_once()
        app._precomputer._thread.join(3)

    def test_pause_or_disabled_precompute_drops_cache(self):
        for disabled in (False, True):
            app = self.app(); self.warm(app)
            if disabled:
                app.precompute_var.set(False)
                app._update_precompute()
            else:
                app._pause()
            self.assertIsNone(app._precomputer.take(opponent_root().apply('a6a5', 'r'), 'fingerprint', 3000))

    def test_unknown_turn_does_not_start_speculation(self):
        app = self.app()
        app.controller = None
        app._update_precompute()
        self.assertIsNone(app._precomputer._thread)

    def test_first_changed_frame_stops_worker_before_move_confirmation(self):
        from tests.test_live_assistance import WorkflowTests as AssistanceTests, observed
        from live_evaluation.controller import LiveController
        from live_evaluation.ponder import ReplyPrecomputer
        app = AssistanceTests().app()
        app._precomputer = ReplyPrecomputer(FakeAdapter)
        self.addCleanup(app._precomputer.stop, 'test_end', clear=True)
        app.controller = LiveController(opponent_root(), 'default')
        app.initial_verified = True
        app._precomputer.start(opponent_root(), SimpleNamespace(id='default', budget_ms=3000), Path('.'),
                               'fingerprint')
        app._precomputer._thread.join(3)
        changed = observed(opponent_root().apply('a6a5', 'r'))
        app._assistance_observed(changed)
        self.assertTrue(app._precomputer._cancel.is_set())
        self.assertEqual(app.controller.position, opponent_root())
        self.assertIsNotNone(app._precomputer.take(opponent_root().apply('a6a5', 'r'), 'fingerprint', 3000))

    def test_stale_session_diagnostics_are_not_written_to_new_recording(self):
        app = self.app(); self.warm(app)
        app._generation += 1
        app._drain_precompute()
        app.recorder.append.assert_not_called()


if __name__ == '__main__':
    unittest.main()
