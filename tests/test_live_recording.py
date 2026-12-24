"""Real filesystem tests for observation-only live session records."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import threading
import unittest
from unittest import mock
from pathlib import Path

from PIL import Image


def api():
    from live_evaluation.recording import RecordingError, SessionRecorder, read_session
    from live_evaluation.reporting import export_summary, summarize_sessions
    return RecordingError, SessionRecorder, read_session, summarize_sessions, export_summary


class RecordingTests(unittest.TestCase):
    def test_snapshot_segments_preserve_earlier_moves_when_current_history_is_corrected(self):
        from live_evaluation.observed_state import ObservedPosition
        from live_evaluation.snapshot import PendingAnalysis
        from live_evaluation.controller import LiveController
        _, Recorder, read, _, _ = api()
        recorder = Recorder(self.root,self.metadata,'segments'); self.addCleanup(recorder.close)
        c = LiveController(ObservedPosition.initial(),'baseline',recorder=recorder)
        c.confirm_move('g3g4',legal_moves=['g3g4'],revealed='R')
        board=c.position.apply('a6a5','p').board
        state=PendingAnalysis.start(board)
        recorder.append('analysis_started',{'analysis':state.to_dict(),'history_incomplete':True})
        p=state.resolve('w','w')
        c=LiveController(p,'baseline',recorder=recorder)
        c.confirm_move('a3a4',legal_moves=['a3a4'],revealed='P')
        c.correct_history(['c3c4N'],reason='fix latest segment')
        recorder.finish();recorder.close()
        with (recorder.directory/'moves.csv').open(encoding='utf-8-sig',newline='') as stream:
            rows=list(csv.DictReader(stream))
        self.assertEqual([r['token'] for r in rows],['g3g4R','c3c4N'])
        self.assertEqual([r['segment'] for r in rows],['0','1'])
        self.assertTrue(read(recorder.directory)['history_incomplete'])

    def test_snapshot_results_are_separate_from_full_game_score(self):
        from live_evaluation.snapshot import PendingAnalysis
        from live_evaluation.observed_state import ObservedPosition
        _, Recorder, _, summarize, export = api()
        with Recorder(self.root,self.metadata,'full') as recorder:recorder.finish('loss',source='human')
        with Recorder(self.root,self.metadata,'partial') as recorder:
            state=PendingAnalysis.start(ObservedPosition.initial().board)
            recorder.append('analysis_started',{'analysis':state.to_dict(),'history_incomplete':True})
            recorder.finish('win',source='human')
        result=summarize(self.root)
        self.assertEqual(result['sessions'],1)
        self.assertEqual(result['wins'],0)
        self.assertEqual(result['analysis_sessions'],1)
        self.assertEqual(result['total_sessions'],2)
        self.assertEqual(result['analysis_summary']['wins'],1)
        path=export(self.root,self.root/'summary.csv')
        with path.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
        self.assertEqual({r['history_incomplete'] for r in rows},{'True','False'})

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.metadata = {"candidate": {"id": "baseline", "sha256": "original"},
                         "mode": "manual", "viewer": "w", "time_control": {"step": 60}}

    def test_metadata_and_returned_events_are_defensive_copies(self):
        _, Recorder, read, _, _ = api()
        recorder = Recorder(self.root, self.metadata, "copies")
        self.metadata["candidate"]["id"] = "changed"
        payload = {"move": "a3a4", "nested": [1]}
        event = recorder.append("recommendation", payload)
        payload["nested"].append(2)
        event["payload"]["nested"].append(3)
        recorder.finish("win", source="human")
        recorder.close()
        state = read(self.root / "copies")
        self.assertEqual(state["metadata"]["candidate"]["id"], "baseline")
        self.assertEqual(state["events"][1]["payload"]["nested"], [1])
        self.assertEqual(state["schema"], "jieqi-external-session-v1")
        self.assertNotIn("true_layout", state)

    def test_live_accessors_are_copies_and_manifest_contains_no_board(self):
        _, Recorder, _, _, _ = api()
        recorder = Recorder(self.root, self.metadata, "accessors")
        self.addCleanup(recorder.close)
        recorder.append("observation", {"board": "X" * 90})
        events = recorder.events
        events[-1]["payload"]["board"] = "changed"
        recorder.metadata["candidate"]["id"] = "changed"
        self.assertEqual(recorder.events[-1]["payload"]["board"], "X" * 90)
        self.assertEqual(recorder.metadata["candidate"]["id"], "baseline")
        manifest = json.loads((recorder.directory / "session.json").read_text(encoding="utf-8"))
        self.assertNotIn("board", manifest)
        self.assertNotIn("events", manifest)
        recorder.close()

    def test_chain_and_sequence_are_verified_on_read(self):
        Error, Recorder, read, _, _ = api()
        recorder = Recorder(self.root, self.metadata, "chain")
        recorder.append("correction", {"before": "?", "after": "P", "square": "a4"})
        recorder.close()
        path = recorder.directory / "events.jsonl"
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([e["seq"] for e in events], list(range(1, len(events) + 1)))
        self.assertEqual(events[1]["prev_sha256"], events[0]["sha256"])
        events[1]["payload"]["after"] = "R"
        path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
        with self.assertRaisesRegex(Error, "hash"):
            read(recorder.directory)

    def test_nonfinite_and_non_json_payloads_are_rejected_before_append(self):
        Error, Recorder, _, _, _ = api()
        recorder = Recorder(self.root, self.metadata, "finite")
        before = (recorder.directory / "events.jsonl").read_bytes()
        for value in (float("nan"), float("inf"), object()):
            with self.assertRaises(Error):
                recorder.append("observation", {"confidence": value})
        self.assertEqual((recorder.directory / "events.jsonl").read_bytes(), before)
        recorder.close()

    def test_close_preserves_confirmed_result_and_does_not_double_finish(self):
        _, Recorder, read, _, _ = api()
        recorder = Recorder(self.root, self.metadata, "result")
        recorder.append("failure", {"kind": "recognition"})
        recorder.append("failure", {"kind": "execution"})
        evidence = recorder.save_frame(Image.new("RGB", (4, 4), "green"), "result")
        recorder.finish("loss", source="platform", evidence=evidence)
        recorder.close()
        recorder.close()
        state = read(recorder.directory)
        self.assertEqual(state["platform_outcome"], "loss")
        self.assertEqual(state["session_status"], "completed")
        self.assertEqual(state["failure_kinds"], ["execution", "recognition"])
        self.assertEqual(sum(e["type"] == "session_finished" for e in state["events"]), 1)

    def test_outcome_confirmed_event_survives_unknown_finish(self):
        _, Recorder, read, _, _ = api()
        recorder = Recorder(self.root, self.metadata, "confirmed")
        recorder.append("outcome_confirmed", {"outcome": "draw", "source": "human"})
        recorder.finish()
        recorder.close()
        self.assertEqual(read(recorder.directory)["platform_outcome"], "draw")

    def test_invalid_outcome_is_rejected_before_it_can_damage_the_log(self):
        Error, Recorder, read, _, _ = api()
        invalid = [
            {"outcome": result, "source": "platform"}
            for result in ("win", "draw", "loss")
        ] + [
            {"outcome": "win", "source": "model"},
            {"outcome": "draw"},
            {"outcome": "loss", "source": "human", "evidence": "not an image"},
            {"outcome": "draw", "source": "platform", "evidence": {"note": "guessed"}},
            {"outcome": "win", "source": "platform", "evidence": {
                "path": "frames/missing.png", "sha256": "0" * 64}},
        ]
        for index, payload in enumerate(invalid):
            with self.subTest(payload=payload):
                recorder = Recorder(self.root, self.metadata, f"invalid{index}")
                self.addCleanup(recorder.close)
                path = recorder.directory / "events.jsonl"
                original = path.read_bytes()
                with self.assertRaises(Error):
                    recorder.append("outcome_confirmed", payload)
                self.assertEqual(path.read_bytes(), original)
                self.assertEqual(read(recorder.directory)["platform_outcome"], "unknown")
                recorder.finish("draw", source="human")
                recorder.close()
                self.assertEqual(read(recorder.directory)["platform_outcome"], "draw")

    def test_finish_rejects_invalid_source_and_evidence_before_append(self):
        Error, Recorder, read, _, _ = api()
        for index, arguments in enumerate((
            {"source": "model"},
            {"source": "platform", "evidence": {"note": "guessed"}},
            {"source": "platform", "evidence": {
                "path": "frames/missing.png", "sha256": "0" * 64}},
        )):
            with self.subTest(arguments=arguments):
                recorder = Recorder(self.root, self.metadata, f"invalidfinish{index}")
                self.addCleanup(recorder.close)
                path = recorder.directory / "events.jsonl"
                original = path.read_bytes()
                with self.assertRaises(Error):
                    recorder.finish("draw", **arguments)
                self.assertEqual(path.read_bytes(), original)
                self.assertEqual(read(recorder.directory)["platform_outcome"], "unknown")

    def test_platform_draw_with_real_evidence_round_trips(self):
        _, Recorder, read, _, _ = api()
        recorder = Recorder(self.root, self.metadata, "platformdraw")
        self.addCleanup(recorder.close)
        evidence = recorder.save_frame(Image.new("RGB", (8, 8), "green"), "result")
        recorder.append("outcome_confirmed", {
            "outcome": "draw", "source": "platform", "evidence": evidence})
        recorder.finish()
        recorder.close()
        state = read(recorder.directory)
        self.assertEqual(state["platform_outcome"], "draw")
        self.assertEqual(state["outcome_evidence"], evidence)

    def test_legacy_platform_draw_without_evidence_is_not_counted_as_a_result(self):
        _, Recorder, _, summarize, _ = api()
        recorder = Recorder(self.root, self.metadata, "legacydraw")
        recorder.append("outcome_confirmed", {"outcome": "draw", "source": "human"})
        recorder.finish()
        recorder.close()
        path = recorder.directory / "events.jsonl"
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        # A valid hash chain can still contain an unsupported legacy claim.
        events[1]["payload"]["source"] = "platform"
        previous = "0" * 64
        for event in events:
            event["prev_sha256"] = previous
            unsigned = {key: value for key, value in event.items() if key != "sha256"}
            event["sha256"] = hashlib.sha256(json.dumps(
                unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")).hexdigest()
            previous = event["sha256"]
        path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
        summary = summarize(self.root)
        self.assertEqual(summary["draws"], 0)
        self.assertEqual(summary["unknown"], 1)
        self.assertEqual(summary["failures"]["storage_integrity"], 1)

    def test_conflicting_result_cannot_replace_confirmed_finish(self):
        Error, Recorder, _, _, _ = api()
        recorder = Recorder(self.root, self.metadata, "conflict")
        recorder.finish("win")
        with self.assertRaises(Error):
            recorder.finish("loss")
        recorder.close()

    def test_session_path_cannot_escape_root_and_existing_session_not_overwritten(self):
        Error, Recorder, _, _, _ = api()
        for name in ("../escape", "..", "x/y", "x\\y", ""):
            with self.assertRaises(Error):
                Recorder(self.root, self.metadata, name)
        recorder = Recorder(self.root, self.metadata, "existing")
        with self.assertRaises(Error):
            Recorder(self.root, self.metadata, "existing")
        recorder.close()

    def test_session_metadata_cannot_store_board_or_hidden_truth(self):
        Error, Recorder, _, _, _ = api()
        for unsafe in ({"board": "X" * 90}, {"candidate": {"true_layout": "R" * 90}},
                       {"opponent_private_history": ["secret"]}):
            with self.assertRaises(Error):
                Recorder(self.root, unsafe)

    def test_save_frame_uses_relative_path_and_actual_png_hash(self):
        _, Recorder, _, _, _ = api()
        recorder = Recorder(self.root, self.metadata, "frame")
        evidence = recorder.save_frame(Image.new("RGB", (13, 17), "red"), "board")
        target = recorder.directory / evidence["path"]
        self.assertFalse(Path(evidence["path"]).is_absolute())
        self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), evidence["sha256"])
        with Image.open(target) as saved:
            self.assertEqual(saved.size, (13, 17))
        recorder.close()

    def test_referenced_frame_hash_is_checked_when_reading_evidence(self):
        Error, Recorder, read, _, _ = api()
        recorder = Recorder(self.root, self.metadata, "evidence")
        evidence = recorder.save_frame(Image.new("RGB", (8, 9), "red"), "result")
        recorder.finish("win", source="platform", evidence=evidence)
        recorder.close()
        (recorder.directory / evidence["path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(Error, "evidence.*hash"):
            read(recorder.directory)

    def test_concurrent_appends_have_one_unbroken_sequence(self):
        _, Recorder, read, _, _ = api()
        recorder = Recorder(self.root, self.metadata, "threads")
        errors = []
        def write(index):
            try:
                for n in range(5):
                    recorder.append("observation", {"worker": index, "n": n})
            except Exception as error:
                errors.append(error)
        threads = [threading.Thread(target=write, args=(i,)) for i in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        recorder.close()
        self.assertEqual(errors, [])
        self.assertEqual(sum(e["type"] == "observation" for e in read(recorder.directory)["events"]), 20)

    def test_resume_preserves_truncated_bytes_and_pauses(self):
        _, Recorder, read, _, _ = api()
        recorder = Recorder(self.root, self.metadata, "resume")
        recorder.append("recommendation", {"move": "a3a4", "position_hash": "old"})
        recorder.close()
        tail = b'{"seq":4,"payload":'
        with (recorder.directory / "events.jsonl").open("ab") as stream:
            stream.write(tail)
        resumed = Recorder.resume(recorder.directory)
        state = read(recorder.directory)
        self.assertEqual(state["session_status"], "paused")
        self.assertTrue(state["requires_reconfirmation"])
        recovery = next(e for e in state["events"] if e["type"] == "recovery")
        self.assertEqual((recorder.directory / recovery["payload"]["discarded_tail"]["path"]).read_bytes(), tail)
        self.assertFalse(any(e["type"] == "click" for e in state["events"]))
        resumed.close()

    def test_resume_rejects_tampered_complete_line_without_modifying_it(self):
        Error, Recorder, _, _, _ = api()
        recorder = Recorder(self.root, self.metadata, "tampered")
        recorder.close()
        path = recorder.directory / "events.jsonl"
        original = path.read_bytes().replace(b'"type":"session_started"', b'"type":"changed"')
        path.write_bytes(original)
        with self.assertRaises(Error):
            Recorder.resume(recorder.directory)
        self.assertEqual(path.read_bytes(), original)

    def test_resume_refuses_second_writer_and_completed_session(self):
        Error, Recorder, _, _, _ = api()
        recorder = Recorder(self.root, self.metadata, "locked")
        with self.assertRaises(Error):
            Recorder.resume(recorder.directory)
        recorder.finish("win")
        recorder.close()
        with self.assertRaisesRegex(Error, "completed"):
            Recorder.resume(recorder.directory)

    def test_storage_failure_freezes_writer_until_verified_resume(self):
        Error, Recorder, read, _, _ = api()
        recorder = Recorder(self.root, self.metadata, "diskfailure")
        with mock.patch("live_evaluation.recording.os.fsync", side_effect=OSError("disk error")):
            with self.assertRaises(Error):
                recorder.append("observation", {"square": "a3"})
        with self.assertRaisesRegex(Error, "frozen"):
            recorder.append("failure", {"kind": "storage"})
        recorder.close()
        resumed = Recorder.resume(recorder.directory)
        self.assertEqual(read(recorder.directory)["session_status"], "paused")
        resumed.close()

    def test_summary_and_move_export_keep_recommendation_and_actual_separate(self):
        _, Recorder, _, _, _ = api()
        recorder = Recorder(self.root, self.metadata, "moves")
        recorder.append("recommendation", {"move": "a3a4", "position_hash": "p0", "elapsed_ms": 12})
        recorder.append("human_override", {"recommended": "a3a4", "actual": "c3c4"})
        recorder.append("move_executed", {"move": "c3c4", "position_hash": "p0", "confirmed": True, "execution_mode": "manual"})
        recorder.finish("unknown", status="aborted")
        recorder.close()
        summary = json.loads((recorder.directory / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["human_overrides"], 1)
        self.assertEqual(summary["recommendation_actual_matches"], 0)
        self.assertEqual(summary["recommendation_actual_comparisons"], 1)
        with (recorder.directory / "moves.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[0]["recommended_move"], "a3a4")
        self.assertEqual(rows[0]["actual_move"], "c3c4")

    def test_auto_success_counts_only_matching_own_attempt_not_opponent_moves(self):
        _, Recorder, read, _, _ = api()
        recorder = Recorder(self.root, self.metadata, "auto")
        recorder.append("recommendation", {"move": "a3a4", "position_hash": "p0"})
        recorder.append("execution_started", {"move": "a3a4", "position_hash": "p0"})
        recorder.append("move_executed", {"move": "a3a4", "position_hash": "p0", "own_move": True,
                                          "execution_mode": "auto", "confirmed": True})
        recorder.append("move_executed", {"move": "a6a5", "position_hash": "p1", "own_move": False,
                                          "execution_mode": "auto", "confirmed": True})
        recorder.append("move_executed", {"move": "c3c4", "position_hash": "p2", "own_move": True,
                                          "execution_mode": "auto", "confirmed": True})
        recorder.finish("draw")
        recorder.close()
        summary = json.loads((recorder.directory / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["auto_execution_confirmed"], 1)
        self.assertEqual(summary["auto_execution_success"], 1.0)

    def test_controller_pause_and_resume_events_update_lifecycle(self):
        _, Recorder, read, _, _ = api()
        recorder = Recorder(self.root, self.metadata, "paused")
        self.addCleanup(recorder.close)
        recorder.append("paused", {"reason": "window moved"})
        self.assertEqual(read(recorder.directory)["session_status"], "paused")
        recorder.append("resumed", {"requires_confirmation": False})
        self.assertEqual(read(recorder.directory)["session_status"], "running")
        recorder.close()

    def test_mutable_summary_cannot_override_hashed_events(self):
        _, Recorder, _, summarize, _ = api()
        recorder = Recorder(self.root, self.metadata, "projection")
        recorder.finish("loss")
        recorder.close()
        (recorder.directory / "summary.json").write_text('{"platform_outcome":"win"}', encoding="utf-8")
        self.assertEqual(summarize(self.root)["losses"], 1)

    def test_correction_and_resume_revoke_previous_recommendation_alignment(self):
        _, Recorder, _, _, _ = api()
        recorder = Recorder(self.root, self.metadata, "revoked")
        recorder.append("recommendation", {"move": "a3a4", "position_hash": "p0"})
        recorder.append("resumed", {"requires_confirmation": False})
        recorder.append("move_executed", {"move": "a3a4", "position_hash": "p0", "own_move": True,
                                          "execution_mode": "manual"})
        recorder.finish("draw")
        recorder.close()
        summary = json.loads((recorder.directory / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["recommendation_actual_comparisons"], 0)

    def test_history_correction_replaces_exported_moves_but_preserves_audit_events(self):
        from live_evaluation.controller import LiveController
        from live_evaluation.contracts import MoveSuggestion
        from live_evaluation.observed_state import ObservedPosition
        _, Recorder, read, _, _ = api()
        recorder = Recorder(self.root, self.metadata, "correctedhistory")
        self.addCleanup(recorder.close)
        controller = LiveController(ObservedPosition.initial(), "baseline", "auto", recorder)
        controller.set_suggestion(MoveSuggestion('a3a4', controller.position.position_hash, 'baseline'), ['a3a4'])
        recorder.append("execution_started", {"move": "a3a4", "position_hash": controller.position.position_hash})
        controller.confirm_move('a3a4', revealed='P', legal_moves=['a3a4'])
        controller.correct_history(['c3c4R', 'a6a5p'], reason='Correct screen observations')
        controller.resume()
        controller.confirm_move('e3e4', revealed='N', legal_moves=['e3e4'])
        recorder.finish()
        recorder.close()
        with (recorder.directory / "moves.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row['actual_move'] for row in rows], ['c3c4', 'a6a5', 'e3e4'])
        self.assertEqual([row['token'] for row in rows], ['c3c4R', 'a6a5p', 'e3e4N'])
        self.assertEqual([row['ply'] for row in rows], ['1', '2', '3'])
        self.assertEqual([row['own_move'] for row in rows], ['True', 'False', 'True'])
        self.assertEqual(rows[0]['execution_mode'], 'correction')
        summary = json.loads((recorder.directory / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary['confirmed_moves'], 3)
        self.assertEqual(summary['recommendation_actual_comparisons'], 0)
        self.assertEqual(summary['auto_execution_attempts'], 1)
        self.assertEqual(summary['auto_execution_confirmed'], 0)
        events = read(recorder.directory)['events']
        self.assertTrue(any(e['type']=='move_executed' and e['payload']['move']=='a3a4' for e in events))

    def test_history_correction_retains_unchanged_prefix_alignment_and_allows_truncation(self):
        from live_evaluation.controller import LiveController
        from live_evaluation.contracts import MoveSuggestion
        from live_evaluation.observed_state import ObservedPosition
        _, Recorder, _, _, _ = api()
        recorder = Recorder(self.root, self.metadata, "correctedprefix")
        self.addCleanup(recorder.close)
        controller = LiveController(ObservedPosition.initial(), "baseline", "manual", recorder)
        controller.set_suggestion(MoveSuggestion('a3a4', controller.position.position_hash, 'baseline'), ['a3a4'])
        controller.confirm_move('a3a4', revealed='P', legal_moves=['a3a4'])
        controller.confirm_move('a6a5', revealed='p', legal_moves=['a6a5'])
        controller.correct_history(['a3a4P'], reason='Remove mistakenly confirmed opponent move')
        recorder.finish()
        recorder.close()
        with (recorder.directory / "moves.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row['actual_move'] for row in rows], ['a3a4'])
        self.assertEqual(rows[0]['recommended_move'], 'a3a4')
        summary = json.loads((recorder.directory / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary['recommendation_actual_comparisons'], 1)
        self.assertEqual(summary['recommendation_actual_matches'], 1)


class ReportingTests(unittest.TestCase):
    def test_candidate_fingerprint_shape_and_changed_versions_group_separately(self):
        _, Recorder, _, summarize, export = api()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, digest in enumerate(("first-weights", "second-weights")):
                metadata = {"candidate": {"candidate_id": "candidate-A", "fingerprint": digest,
                                          "engine_sha256": "engine", "nnue_sha256": digest},
                            "mode": "manual", "viewer": "w"}
                recorder = Recorder(root, metadata, f"v{index}")
                recorder.finish("win" if index == 0 else "loss")
                recorder.close()
            summary = summarize(root)
            self.assertEqual(len(summary["groups"]), 2)
            self.assertEqual({group["candidate_id"] for group in summary["groups"]}, {"candidate-A"})
            self.assertEqual({group["candidate_fingerprint"] for group in summary["groups"]},
                             {"first-weights", "second-weights"})

    def test_all_started_sessions_remain_denominator_and_groups_are_separate(self):
        _, Recorder, _, summarize, export = api()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, (outcome, mode, status) in enumerate((
                ("win", "manual", "completed"), ("draw", "manual", "completed"),
                ("loss", "auto", "completed"), ("unknown", "auto", "interrupted"))):
                recorder = Recorder(root, {"candidate": {"id": "A"}, "mode": mode, "viewer": "w"}, f"s{index}")
                if index == 3:
                    recorder.append("failure", {"kind": "recognition"})
                    recorder.append("failure", {"kind": "recognition"})
                    recorder.append("failure", {"kind": "model"})
                recorder.finish(outcome, status=status)
                recorder.close()
            summary = summarize(root)
            self.assertEqual((summary["sessions"], summary["confirmed"], summary["unknown"]), (4, 3, 1))
            self.assertEqual((summary["wins"], summary["draws"], summary["losses"]), (1, 1, 1))
            self.assertEqual(summary["completion_rate"], .75)
            self.assertEqual(summary["score_rate"], .5)
            self.assertAlmostEqual(summary["win_rate"], 1 / 3)
            self.assertEqual(summary["failures"]["recognition"], 2)
            self.assertEqual(summary["failure_sessions"]["recognition"], 1)
            self.assertEqual(len(summary["groups"]), 2)
            output = export(root, root / "summary.csv")
            with output.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)

    def test_empty_or_unknown_only_score_is_none_not_draw(self):
        _, Recorder, _, summarize, _ = api()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertIsNone(summarize(root)["score_rate"])
            recorder = Recorder(root, {"candidate": {"id": "A"}, "mode": "manual"}, "unknown")
            recorder.close()
            self.assertIsNone(summarize(root)["score_rate"])
            self.assertEqual(summarize(root)["draws"], 0)

    def test_platform_outcome_requires_evidence_and_unknown_is_allowed(self):
        Error, Recorder, _, _, _ = api()
        with tempfile.TemporaryDirectory() as directory:
            recorder = Recorder(Path(directory), {"candidate": {"id": "A"}}, "result")
            self.addCleanup(recorder.close)
            with self.assertRaisesRegex(Error, "evidence"):
                recorder.finish("win", source="platform")
            recorder.finish("win", source="human")
            recorder.close()

    def test_viewer_identified_event_is_validated_and_restored_as_final_side(self):
        Error, Recorder, read, _, _ = api()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recorder = Recorder(root, {"candidate": {"id": "A"}, "viewer": "unknown"}, "viewer")
            from PIL import Image
            frame = recorder.save_frame(Image.new('RGB',(10,10),'black'),'viewer')
            recorder.append("viewer_identified", {"viewer": "b", "confidence": .98,
                                                    "source": "platform", "evidence": {"frame":frame,"box": [1, 2, 3, 4]}})
            recorder.finish("unknown")
            recorder.close()
            state = read(root / "viewer")
            self.assertEqual(state["viewer"], "b")
            self.assertEqual(state["viewer_source"], "platform")
            with self.assertRaisesRegex(Error, "viewer"):
                bad = Recorder(root, {"candidate": {"id": "A"}}, "invalid-viewer")
                try:
                    bad.append("viewer_identified", {"viewer": "unknown", "confidence": 1.0,
                                                       "source": "platform", "evidence": {}})
                finally:
                    bad.close()

    def test_reporting_groups_unknown_metadata_by_final_identified_viewer(self):
        _, Recorder, _, summarize, _ = api()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, viewer in enumerate(("w", "b")):
                recorder = Recorder(root, {"candidate": {"id": "A"}, "viewer": "unknown"}, f"side-{index}")
                recorder.append("viewer_identified", {"viewer": viewer, "confidence": 1.0,
                    "source": "manual", "evidence": {}})
                recorder.finish("unknown")
                recorder.close()
            groups = summarize(root)["groups"]
            self.assertEqual({(row["viewer"], row["viewer_source"]) for row in groups},
                             {("w", "manual"), ("b", "manual")})

    def test_platform_viewer_requires_verified_frame_before_event_is_appended(self):
        Error, Recorder, read, _, _ = api()
        with tempfile.TemporaryDirectory() as directory:
            recorder=Recorder(Path(directory),{'viewer':'unknown'},'missing-side-frame')
            try:
                before=len(recorder.events)
                for evidence in ({},{'frame':{'path':'frames/missing.png','sha256':'0'*64}}):
                    with self.subTest(evidence=evidence):
                        with self.assertRaises(Error):
                            recorder.append('viewer_identified',{'viewer':'b','confidence':1.0,
                                'source':'platform','evidence':evidence})
                        self.assertEqual(len(recorder.events),before)
                        self.assertEqual(read(recorder.directory)['viewer'],'unknown')
            finally:
                recorder.close()

    def test_diagnostic_trace_event_is_readable_and_keeps_board_evidence(self):
        Error, Recorder, read, _, _ = api()
        with tempfile.TemporaryDirectory() as directory:
            recorder=Recorder(Path(directory),{'viewer':'b'},'trace')
            from PIL import Image
            frame=recorder.save_frame(Image.new('RGB',(10,10),'black'),'trace')
            recorder.append('diagnostic_trace',{'source':'visible_desktop','viewer':'b',
                'side_to_move':'w','controller_phase':'waiting_opponent','position_hash':'hash',
                'history_length':0,'recommended_move':None,'recognized_board':'X'*90,
                'confidence':[1.0]*90,'geometry':None,'evidence':frame})
            state=read(recorder.directory)
            self.assertEqual(state['events'][-1]['type'],'diagnostic_trace')
            self.assertEqual(state['events'][-1]['payload']['viewer'],'b')
            recorder.close()

    def test_corrupt_session_is_visible_unknown_integrity_failure(self):
        _, Recorder, _, summarize, _ = api()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recorder = Recorder(root, {"candidate": {"id": "A"}}, "corrupt")
            recorder.finish("win")
            recorder.close()
            (recorder.directory / "events.jsonl").write_bytes(b'bad json\n')
            summary = summarize(root)
            self.assertEqual(summary["sessions"], 1)
            self.assertEqual(summary["unknown"], 1)
            self.assertEqual(summary["wins"], 0)
            self.assertEqual(summary["failures"]["storage_integrity"], 1)
            self.assertEqual(len(summary["integrity_errors"]), 1)


if __name__ == "__main__":
    unittest.main()
