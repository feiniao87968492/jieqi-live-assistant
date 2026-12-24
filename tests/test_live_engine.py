"""Candidate provenance and bounded real-process UCI adapter checks."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from live_evaluation.jieqi_layout import START_FEN
from live_evaluation.candidates import CandidateChangedError, CandidateError, CandidateSpec, load_candidates
from live_evaluation.engine_adapter import (EngineAdapter, EngineAdapterError, EngineCancelled,
    EngineTerminalPosition, EngineTimeout)


ROOT = Path(__file__).resolve().parents[1]


def _board(fen=START_FEN):
    ranks = []
    for rank in fen.split()[0].split("/"):
        ranks.append(tuple(char for token in rank for char in ("." * int(token) if token.isdigit() else token)))
    return tuple(char for rank in reversed(ranks) for char in rank)


class Position:
    board = _board()
    side_to_move = "w"
    viewer = "w"
    history = ()
    position_hash = "current-position"

    def position_command(self):
        return "position fen " + START_FEN

    def to_model_input(self):
        return {"board": self.board, "side_to_move": self.side_to_move, "viewer": self.viewer, "history": self.history}


FAKE_PROCESS = r'''
import sys, time
mode = sys.argv[1] if len(sys.argv) > 1 else "engine"
position_line = ''
search_count = 0
for raw in sys.stdin:
    line = raw.strip()
    if line.startswith('position fen '):
        position_line = line
    if line == "quit":
        break
    if line == "uci":
        print("id name bounded-fixture")
        for name, kind, suffix in [("Threads", "spin", "default 1 min 1 max 16"), ("Hash", "spin", "default 64 min 1 max 1024"), ("ChasingRule", "string", "default skyrule_Jieqi"), ("EvalFile", "string", "default none"), ("AggressiveLevel", "spin", "default 3 min 0 max 10"), ("MultiPV", "spin", "default 1 min 1 max 128")]:
            print("option name " + name + " type " + kind + " " + suffix)
        print("uciok", flush=True)
    elif line == "isready":
        print("readyok", flush=True)
    elif line == 'stop' and mode == 'stoppable':
        print('info depth 2 multipv 1 score cp 5 nodes 20 time 1 pv c3c4')
        print('bestmove c3c4', flush=True)
    elif line.startswith("go "):
        if line != 'go movetime 1':
            search_count += 1
        if mode == 'stoppable' and line != 'go movetime 1' and search_count % 2:
            continue
        if mode == "slow" and line != "go movetime 1":
            time.sleep(20)
        elif mode == "crash" and line != "go movetime 1":
            sys.exit(7)
        print("info depth 2 score cp 18 nodes 32 time 2 pv a3a4 a6a5")
        if mode == 'multipv' and line != 'go movetime 1':
            print('info depth 2 multipv 2 score cp 10 nodes 64 time 3 pv c3c4')
            print('info depth 3 multipv 1 score cp 20 nodes 96 time 4 pv a3a4')
            print('info depth 3 multipv 3 score cp 5 nodes 100 time 4 pv i9i8')
        move = 'g4g5' if mode == 'snapshot' and '6R2' in position_line else 'i9i8' if mode in ('illegal', 'snapshot') else 'a3a4'
        print("bestmove " + move, flush=True)
    elif line.startswith("query "):
        if mode == "oracle-slow":
            time.sleep(20)
        print("fen " + line[6:].split(" |", 1)[0])
        print("side w")
        print("legal " + ('g4g5' if mode == 'snapshot' else 'a3a4 c3c4'))
        print("judge " + ("draw" if mode == "terminal-draw" else "stm_loss" if mode == "terminal-loss" else "stm_win" if mode == "terminal-win" else "none"))
        print(".", flush=True)
'''


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.engine = self.root / "engine.exe"
        self.engine.write_bytes(b"test engine")
        self.nnue = self.root / "network.nnue"
        self.nnue.write_bytes(b"test network")

    def tearDown(self):
        self.temp.cleanup()

    def registry(self, candidates):
        path = self.root / "candidates.json"
        path.write_text(json.dumps({"schema": "jieqi-live-candidates-v1", "candidates": candidates}), encoding="utf-8")
        return path

    def test_custom_candidate_resolves_assets_and_freezes_fingerprint(self):
        path = self.registry([{"id": "trial", "label": "Trial", "engine": "engine.exe", "nnue": "network.nnue", "options": {"AggressiveLevel": 10}, "budget_ms": 500}])
        spec, = load_candidates(path, root=self.root)
        fingerprint = spec.fingerprint()
        self.assertEqual(spec.engine, self.engine.resolve())
        self.assertEqual(spec.options["AggressiveLevel"], "10")
        self.assertEqual(fingerprint["engine_sha256"], hashlib.sha256(b"test engine").hexdigest())
        self.assertEqual(fingerprint, spec.fingerprint())
        self.engine.write_bytes(b"updated engine")
        with self.assertRaises(CandidateChangedError):
            spec.fingerprint()

    def test_default_reads_config_and_rejects_hash_mismatch(self):
        config = self.root / "baseline.yaml"
        config.write_text("\n".join(["engine: engine.exe", "nnue: network.nnue", "engine_sha256: " + hashlib.sha256(b"test engine").hexdigest(), "nnue_sha256: " + hashlib.sha256(b"test network").hexdigest(), "threads: 2", "hash_mb: 32", "movetime_ms: 700", "chasing_rule: skyrule_Jieqi"]), encoding="utf-8")
        path = self.registry([{"id": "default", "label": "Default", "from_config": "baseline.yaml"}])
        spec, = load_candidates(path, root=self.root)
        self.assertEqual(spec.budget_ms, 700)
        self.assertEqual(spec.options["Threads"], "2")
        self.nnue.write_bytes(b"different network")
        with self.assertRaises(CandidateError):
            load_candidates(path, root=self.root)

    def test_duplicate_ids_bad_budget_and_newline_options_rejected(self):
        valid = {"id": "same", "engine": "engine.exe", "nnue": "network.nnue"}
        for items in ([valid, valid], [{**valid, "budget_ms": 0}], [{**valid, "options": {"Hash": "64\nquit"}}]):
            with self.subTest(items=items), self.assertRaises(CandidateError):
                load_candidates(self.registry(items), root=self.root)

    def test_evalfile_override_cannot_bypass_network_provenance(self):
        with self.assertRaises(CandidateError):
            load_candidates(self.registry([{"id": "x", "engine": "engine.exe", "nnue": "network.nnue", "options": {"EvalFile": "other.nnue"}}]), root=self.root)


class EngineAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.script = self.root / "fake_engine.py"
        self.script.write_text(FAKE_PROCESS, encoding="utf-8")
        self.nnue = self.root / "test.nnue"
        self.nnue.write_bytes(b"network")
        self.adapters = []

    def tearDown(self):
        for adapter in self.adapters:
            adapter.close()
        self.temp.cleanup()

    def adapter(self, mode="engine", oracle_mode="oracle", options=None, **kwargs):
        spec = CandidateSpec(id="test", label="Test", engine=Path(sys.executable), nnue=self.nnue, options=options or {}, budget_ms=1000, arguments=(str(self.script), mode), oracle=Path(sys.executable), oracle_arguments=(str(self.script), oracle_mode))
        adapter = EngineAdapter(spec, root=self.root, **kwargs)
        self.adapters.append(adapter)
        return adapter

    def test_legal_search_returns_current_version_and_telemetry(self):
        adapter = self.adapter()
        self.assertEqual(adapter.legal_moves(Position()), ["a3a4", "c3c4"])
        result = adapter.suggest(Position())
        self.assertEqual(result.move, "a3a4")
        self.assertEqual(result.candidate_id, "test")
        self.assertEqual(result.position_hash, Position.position_hash)
        self.assertEqual(result.info["nodes"], 32)
        self.assertEqual(result.info["score_kind"], "cp")
        self.assertEqual(result.info["legal_moves"], ["a3a4", "c3c4"])
        self.assertIn(result.move, result.info["legal_moves"])
        self.assertGreaterEqual(result.elapsed_ms, 0)

    def test_opponent_ranking_uses_multipv_and_preserves_viewer(self):
        from live_evaluation.observed_state import ObservedPosition
        adapter = self.adapter(mode='multipv')
        position = ObservedPosition.initial('b')
        with patch.object(adapter._engine, 'send', wraps=adapter._engine.send) as sent:
            moves = adapter.rank_opponent_moves(position, limit=3)
        self.assertEqual(moves, ['a3a4', 'c3c4'])
        self.assertEqual(position.viewer, 'b')
        commands = [c.args[0] for c in sent.call_args_list]
        self.assertIn('setoption name MultiPV value 2', commands)
        self.assertIn('setoption name MultiPV value 1', commands)
        with self.assertRaises(EngineAdapterError):
            adapter.suggest(position)

    def test_opponent_ranking_does_not_change_private_history_or_viewer(self):
        from live_evaluation.observed_state import ObservedPosition
        position = ObservedPosition.initial('w').apply('a3a4', 'R').apply('c6c5', 'p').apply('a4a6', captured='r')
        adapter = self.adapter(mode='multipv')
        with patch.object(adapter, '_legal_moves', return_value=(['a3a4', 'c3c4'], 'none')) as legal, \
             patch.object(adapter._engine, 'send', wraps=adapter._engine.send) as sent:
            adapter.rank_opponent_moves(position)
        self.assertIs(legal.call_args.args[0], position)
        self.assertIn(position.position_command(), [c.args[0] for c in sent.call_args_list])

    def test_opponent_ranking_is_cancellable_without_affecting_another_adapter(self):
        from live_evaluation.observed_state import ObservedPosition
        adapter = self.adapter(mode='slow')
        foreground = self.adapter()
        cancel = threading.Event()
        timer = threading.Timer(.08, cancel.set)
        timer.start()
        try:
            started = time.monotonic()
            with self.assertRaises(EngineCancelled):
                adapter.rank_opponent_moves(ObservedPosition.initial('b'), cancel_event=cancel)
            self.assertLess(time.monotonic()-started, 1)
            self.assertEqual(foreground.suggest(Position()).move, 'a3a4')
        finally:
            timer.cancel()

    def test_background_cancel_drains_bestmove_and_reuses_process(self):
        from live_evaluation.observed_state import ObservedPosition
        adapter = self.adapter(mode='stoppable', reuse_on_cancel=True)
        process = adapter._engine
        for run in range(2):
            cancel = threading.Event()
            timer = threading.Timer(.1, cancel.set)
            send = process.send
            def send_then_cancel(command):
                send(command)
                if command.startswith('go '):
                    timer.start()
            try:
                with patch.object(process, 'send', side_effect=send_then_cancel) as sent:
                    with self.assertRaises(EngineCancelled):
                        adapter.rank_opponent_moves(ObservedPosition.initial('b'), limit=6, cancel_event=cancel)
                self.assertIn('stop', [c.args[0] for c in sent.call_args_list])
                self.assertIn('setoption name MultiPV value 1', [c.args[0] for c in sent.call_args_list])
                self.assertIs(adapter._engine, process)
                self.assertTrue(adapter.can_reuse)
            finally:
                timer.cancel()
            next_moves = adapter.rank_opponent_moves(ObservedPosition.initial('b'), limit=6)
            self.assertEqual(next_moves[0], 'a3a4')  # Not the cancelled c3c4 bestmove.

    def test_background_cancel_kills_engine_that_ignores_stop(self):
        adapter = self.adapter(mode='slow', reuse_on_cancel=True)
        cancel = threading.Event()
        timer = threading.Timer(.1, cancel.set)
        send = adapter._engine.send
        def send_then_cancel(command):
            send(command)
            if command.startswith('go '):
                timer.start()
        try:
            started = time.monotonic()
            with patch.object(adapter._engine, 'send', side_effect=send_then_cancel):
                with self.assertRaises(EngineCancelled):
                    adapter.suggest(Position(), cancel_event=cancel)
            self.assertLess(time.monotonic()-started, 1)
            self.assertFalse(adapter.can_reuse)
        finally:
            timer.cancel()

    def test_rule_adjudicated_draw_blocks_search_and_exposes_status(self):
        adapter=self.adapter(oracle_mode='terminal-draw')
        state=adapter.adjudicate(Position())
        self.assertEqual(state['judge'],'draw')
        self.assertEqual(state['legal_moves'],['a3a4','c3c4'])
        with self.assertRaises(EngineTerminalPosition) as context:
            adapter.suggest(Position())
        self.assertEqual(context.exception.judge,'draw')
        self.assertEqual(context.exception.side_to_move,'w')

    def test_rule_adjudicated_current_player_loss_blocks_search_even_with_moves(self):
        adapter=self.adapter(oracle_mode='terminal-loss')
        with self.assertRaises(EngineTerminalPosition) as context:
            adapter.suggest(Position())
        self.assertEqual(context.exception.judge,'stm_loss')
        self.assertTrue(context.exception.legal_moves)

    def test_rule_adjudicated_current_player_win_blocks_search_even_with_moves(self):
        adapter=self.adapter(oracle_mode='terminal-win')
        with self.assertRaises(EngineTerminalPosition) as context:
            adapter.suggest(Position())
        self.assertEqual(context.exception.judge,'stm_win')
        self.assertTrue(context.exception.legal_moves)

    def test_unknown_and_out_of_range_uci_options_rejected(self):
        for options in ({"ImaginaryOption": "1"}, {"AggressiveLevel": "11"}):
            with self.subTest(options=options), self.assertRaises(EngineAdapterError):
                self.adapter(options=options)

    def test_timeout_kills_own_engine_and_returns_promptly(self):
        adapter = self.adapter(mode="slow")
        started = time.monotonic()
        with self.assertRaises(EngineTimeout):
            adapter.suggest(Position(), budget_ms=150)
        self.assertLess(time.monotonic() - started, 1.5)

    def test_cancel_kills_search_and_does_not_return_stale_result(self):
        adapter = self.adapter(mode="slow")
        cancel = threading.Event()
        timer = threading.Timer(0.08, cancel.set)
        timer.start()
        started = time.monotonic()
        try:
            with self.assertRaises(EngineCancelled):
                adapter.suggest(Position(), budget_ms=1500, cancel_event=cancel)
        finally:
            timer.cancel()
        self.assertLess(time.monotonic() - started, 1.5)

    def test_oracle_hang_is_bounded_and_cancellable(self):
        adapter = self.adapter(oracle_mode="oracle-slow")
        started = time.monotonic()
        with self.assertRaises(EngineTimeout):
            adapter.legal_moves(Position(), timeout_s=0.1)
        self.assertLess(time.monotonic() - started, 1.5)
        cancel = threading.Event()
        timer = threading.Timer(0.08, cancel.set)
        timer.start()
        try:
            with self.assertRaises(EngineCancelled):
                adapter.suggest(Position(), budget_ms=1500, cancel_event=cancel)
        finally:
            timer.cancel()

    def test_wrong_turn_and_illegal_bestmove_are_rejected(self):
        adapter = self.adapter(mode="illegal")
        with self.assertRaises(EngineAdapterError):
            adapter.suggest(Position())
        position = Position()
        position.viewer = "b"
        with self.assertRaises(EngineAdapterError):
            adapter.suggest(position)

    def test_crashed_search_is_reported_without_default_fallback(self):
        adapter = self.adapter(mode="crash")
        with self.assertRaises(EngineAdapterError):
            adapter.suggest(Position())

    def test_changed_candidate_and_closed_adapter_are_rejected(self):
        adapter = self.adapter()
        self.nnue.write_bytes(b"new network")
        with self.assertRaises(CandidateChangedError):
            adapter.suggest(Position())
        adapter.close()
        with self.assertRaises(EngineAdapterError):
            adapter.legal_moves(Position())

    def test_observed_board_must_agree_with_authorized_history(self):
        adapter = self.adapter()
        position = Position()
        board = list(position.board)
        board[0] = "."
        position.board = tuple(board)
        with self.assertRaises(EngineAdapterError):
            adapter.legal_moves(position)

    def test_unknown_history_root_reaches_rules_and_search_processes(self):
        from live_evaluation.observed_state import ObservedPosition
        board = ObservedPosition.initial().apply('g3g4', 'R').apply('a6a5', 'p').board
        position = ObservedPosition.from_snapshot(board, 'w', 'w')
        adapter = self.adapter(mode='snapshot', oracle_mode='snapshot')
        result = adapter.suggest(position)
        self.assertEqual(result.move, 'g4g5')
        self.assertEqual(result.position_hash, position.position_hash)

    def test_directly_constructed_opponent_private_suffix_rejected_before_spawn(self):
        from live_evaluation.observed_state import ObservedPosition
        position = ObservedPosition.initial()
        for move, reveal in (("a3a4", "R"), ("a6a5", "p"), ("a4a5", None), ("c6c5", "r"), ("a5a6", None), ("c5c4", None), ("a6a7", None), ("c4c3", None)):
            position = position.apply(move, revealed=reveal)
        # Direct dataclass construction must not bypass observation validation.
        poisoned = ObservedPosition(position.board, position.side_to_move, position.viewer,
                                    position.history[:-1] + (position.history[-1] + "P",), position.revision)
        adapter = self.adapter()
        with patch("live_evaluation.engine_adapter._LineProcess", side_effect=AssertionError("Must not send a leaked history")):
            with self.assertRaises(EngineAdapterError):
                adapter.legal_moves(poisoned)


@unittest.skipUnless(os.environ.get("LIVE_ENGINE_SMOKE") == "1", "set LIVE_ENGINE_SMOKE=1 for real default-engine smoke")
class RealEngineSmoke(unittest.TestCase):
    def test_warm_background_engine_survives_cancel_and_next_search(self):
        from live_evaluation.observed_state import ObservedPosition
        spec = load_candidates(ROOT / 'configs/candidates.json', root=ROOT)[0]
        position = ObservedPosition.initial('b')
        with EngineAdapter(spec, root=ROOT, reuse_on_cancel=True) as adapter:
            process = adapter._engine
            cancel = threading.Event()
            timer = threading.Timer(.1, cancel.set)
            send = process.send
            def send_then_cancel(command):
                send(command)
                if command.startswith('go '):
                    timer.start()
            try:
                with patch.object(process, 'send', side_effect=send_then_cancel):
                    with self.assertRaises(EngineCancelled):
                        adapter.rank_opponent_moves(position, limit=6, cancel_event=cancel)
                self.assertIs(adapter._engine, process)
                self.assertTrue(adapter.can_reuse)
            finally:
                timer.cancel()
            moves = adapter.rank_opponent_moves(position, limit=6, budget_ms=800)
            self.assertTrue(moves)
            self.assertTrue(set(moves) <= set(adapter.legal_moves(position)))

    def test_precomputed_reply_matches_real_confirmed_state(self):
        from live_evaluation.observed_state import ObservedPosition
        from live_evaluation.ponder import ReplyPrecomputer
        spec = load_candidates(ROOT / 'configs/candidates.json', root=ROOT)[0]
        position = ObservedPosition.initial('w').apply('a3a4', 'P')
        service = ReplyPrecomputer()
        try:
            service.start(position, spec, ROOT, spec.fingerprint()['fingerprint'])
            deadline = time.monotonic() + 15
            cached = None
            while cached is None and time.monotonic() < deadline:
                for event in service.drain_events():
                    self.assertNotEqual(event['status'], 'failed', event)
                    if event['status'] == 'cached':
                        cached = event
                if cached is None:
                    time.sleep(.01)
            self.assertIsNotNone(cached, 'No completed speculative reply')
            actual = position.apply_token(cached['token'])
            result = service.take(actual, spec.fingerprint()['fingerprint'], spec.budget_ms)
            self.assertIsNotNone(result)
            self.assertEqual(result.position_hash, actual.position_hash)
            self.assertEqual(result.info['budget_ms'], spec.budget_ms)
            with EngineAdapter(spec, root=ROOT) as foreground:
                self.assertIn(result.move, foreground.legal_moves(actual))
        finally:
            service.close()

    def test_opponent_multipv_replies_and_cancellation(self):
        from live_evaluation.observed_state import ObservedPosition
        from live_evaluation.ponder import reply_positions
        spec = load_candidates(ROOT / 'configs/candidates.json', root=ROOT)[0]
        position = ObservedPosition.initial('w').apply('a3a4', 'P')
        with EngineAdapter(spec, root=ROOT) as adapter:
            moves = adapter.rank_opponent_moves(position)
            self.assertEqual(len(moves), 3)
            self.assertTrue(set(moves) <= set(adapter.legal_moves(position)))
            after = next(reply_positions(position, moves))
            result = adapter.suggest(after)
            self.assertEqual(result.info['budget_ms'], spec.budget_ms)
            self.assertIn(result.move, adapter.legal_moves(after))
            cancel = threading.Event()
            timer = threading.Timer(.15, cancel.set)
            timer.start()
            try:
                with self.assertRaises(EngineCancelled):
                    adapter.rank_opponent_moves(position, cancel_event=cancel)
            finally:
                timer.cancel()

    def test_snapshot_midgame_and_endgame_recommendations_are_oracle_legal(self):
        from live_evaluation.observed_state import ObservedPosition
        spec = load_candidates(ROOT / 'configs/candidates.json', root=ROOT)[0]
        board = ObservedPosition.initial().apply('g3g4','R').apply('a6a5','p').board
        endgame = ['.'] * 90
        for square, piece in ((4,'K'),(85,'k'),(31,'P'),(36,'R'),(54,'r')):
            endgame[square] = piece
        with EngineAdapter(spec, root=ROOT) as adapter:
            for name, placement in (('middle',board),('ending',tuple(endgame))):
                for side in ('w','b'):
                    with self.subTest(name=name,side=side):
                        p = ObservedPosition.from_snapshot(placement,side,side)
                        legal = adapter.legal_moves(p)
                        suggestion = adapter.suggest(p,budget_ms=1500)
                        self.assertIn(suggestion.move,legal)
                        if name=='middle':
                            q=p.apply('a3a4','P') if side=='w' else p.apply('c6c5','r')
                            self.assertTrue(adapter.legal_moves(q))

    def test_default_candidate_legal_initial_recommendation(self):
        from live_evaluation.observed_state import ObservedPosition
        spec = load_candidates(ROOT / "configs/candidates.json", root=ROOT)[0]
        with EngineAdapter(spec, root=ROOT) as adapter:
            position = ObservedPosition.initial()
            legal = adapter.legal_moves(position)
            result = adapter.suggest(position, budget_ms=1200)
            self.assertIn(result.move, legal)
            self.assertEqual(result.position_hash, position.position_hash)
            self.assertEqual(result.candidate_id, spec.id)

    def test_black_view_after_observed_red_reveal(self):
        from live_evaluation.observed_state import ObservedPosition
        spec = load_candidates(ROOT / "configs/candidates.json", root=ROOT)[0]
        with EngineAdapter(spec, root=ROOT) as adapter:
            position = ObservedPosition.initial("b").apply("a3a4", revealed="R")
            legal = adapter.legal_moves(position)
            result = adapter.suggest(position, budget_ms=1200)
            self.assertIn(result.move, legal)
            self.assertEqual(result.position_hash, position.position_hash)


if __name__ == "__main__":
    unittest.main()
