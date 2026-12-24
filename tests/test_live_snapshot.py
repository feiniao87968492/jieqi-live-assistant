"""Unknown-history positions keep an explicit public analysis root."""
import unittest

from live_evaluation.observed_state import ObservedPosition, ObservationError
from live_evaluation.controller import LiveController


def middle_board():
    return ObservedPosition.initial().apply('g3g4', 'R').apply('a6a5', 'p').board


class SnapshotPositionTests(unittest.TestCase):
    def test_bad_dark_label_reports_the_square_and_color_to_recheck(self):
        for index,label,square,color in ((7,'x','h0','黑方'),(45,'X','a5','红方')):
            with self.subTest(square=square):
                board=list(ObservedPosition.initial().board);board[index]=label
                with self.assertRaisesRegex(ObservationError,square+'.*'+color+'.*复核'):
                    ObservedPosition.from_snapshot(board,'w','w')

    def test_snapshot_commands_use_current_board_and_remaining_candidate_pool(self):
        p = ObservedPosition.from_snapshot(middle_board(), 'b', 'b')
        self.assertEqual(p.history, ())
        self.assertIn('R1', p.base_fen)
        self.assertIn('p4', p.base_fen)
        self.assertNotEqual(p.position_command(), ObservedPosition.initial().position_command())
        self.assertEqual(p.oracle_command(), 'query ' + p.base_fen + ' | ')
        q = p.apply('c6c5', 'r')
        self.assertEqual(q.base_fen, p.base_fen)
        self.assertEqual(q.history, ('c6c5r',))
        self.assertEqual(ObservedPosition.from_dict(q.to_dict()), q)

    def test_no_dark_pieces_means_no_candidate_inventory(self):
        board = list(middle_board())
        board = ['.' if c in 'Xx' else c for c in board]
        board[31] = 'P'
        p = ObservedPosition.from_snapshot(board, 'w', 'w')
        self.assertEqual(p.base_fen.split()[2], '-')

    def test_reject_invalid_snapshot_before_sending_to_native_engine(self):
        for change in ('king', 'dark_square', 'inventory', 'unknown'):
            board = list(middle_board())
            if change == 'king': board[4] = '.'
            if change == 'dark_square': board[45] = 'X'
            if change == 'inventory': board[36] = board[37] = board[38] = 'R'
            if change == 'unknown': board[0] = '?'
            with self.subTest(change=change), self.assertRaises(ObservationError):
                ObservedPosition.from_snapshot(tuple(board), 'w', 'w')

    def test_invalid_king_geometry_cannot_become_a_snapshot_root(self):
        board = list(middle_board());board[4]='.';board[13]='.';board[22]='.';board[40]='K'
        with self.assertRaises(ObservationError):ObservedPosition.from_snapshot(board,'w','w')
        board = ['.'] * 90;board[4]='K';board[85]='k'
        with self.assertRaises(ObservationError):ObservedPosition.from_snapshot(board,'w','w')

    def test_existing_visible_identities_reduce_reveal_inventory(self):
        board = list(middle_board()); board[31] = '.'; board[37] = 'R'
        p = ObservedPosition.from_snapshot(tuple(board), 'w', 'w')
        with self.assertRaises(ObservationError): p.apply('a3a4', 'R')

    def test_snapshot_replay_rejects_fabricated_current_board(self):
        p = ObservedPosition.from_snapshot(middle_board(), 'w', 'w')
        saved = p.to_dict(); saved['board'] = '.' * 90
        with self.assertRaises(ObservationError): ObservedPosition.from_dict(saved)
        saved = p.to_dict(); saved['base_fen'] = p.base_fen.replace('R1', 'R2')
        with self.assertRaises(ObservationError): ObservedPosition.from_dict(saved)

    def test_correction_replays_only_current_segment(self):
        p = ObservedPosition.from_snapshot(middle_board(), 'w', 'w')
        c = LiveController(p.apply('a3a4', 'P'), 'default')
        c.correct_history(['c3c4N'], reason='correct segment')
        self.assertEqual(c.position.base_fen, p.base_fen)
        self.assertEqual(c.position.board, p.apply('c3c4', 'N').board)
        self.assertEqual(c.phase, 'paused')


class PendingAnalysisTests(unittest.TestCase):
    def test_both_hypotheses_are_acting_viewpoints_without_claiming_actual_turn(self):
        from live_evaluation.snapshot import PendingAnalysis
        state = PendingAnalysis.start(middle_board())
        self.assertIsNone(state.turn)
        for side in ('w', 'b'):
            p = state.for_side(side)
            self.assertEqual((p.viewer, p.side_to_move), (side, side))
        restored = PendingAnalysis.from_dict(state.to_dict())
        self.assertEqual(restored, state)

    def test_unique_actual_move_resolves_turn_and_preserves_segment_history(self):
        from live_evaluation.snapshot import PendingAnalysis
        state = PendingAnalysis.start(middle_board())
        after = state.for_side('b').apply('c6c5', 'r')
        found = state.find_transition(after.board, {'w': ['g4g5'], 'b': ['c6c5']}, (.95,) * 90)
        self.assertEqual(found, ('b', 'c6c5', 'r'))
        state = state.advance(*found)
        self.assertEqual(state.turn, 'w')
        self.assertEqual(state.position.history, ('c6c5r',))
        self.assertEqual(state.resolve('b', 'w').history, ('c6c5r',))
        self.assertIsNone(state.find_transition(state.position.board, {}, (.95,) * 90))

    def test_restore_retains_unresolved_turn_and_later_resolved_snapshot(self):
        from live_evaluation.snapshot import PendingAnalysis, restore_analysis_state
        pending = PendingAnalysis.start(middle_board())
        events = [{'type':'analysis_started', 'payload':{'analysis':pending.to_dict()}}]
        p, state, mode = restore_analysis_state(events, 'b', 'auto')
        self.assertIsNone(p); self.assertEqual(state,pending); self.assertEqual(mode,'manual')
        resolved = pending.resolve('b', 'w').apply('a3a4','P')
        events.append({'type':'analysis_resolved', 'payload':{'position':resolved.to_dict()}})
        p, state, mode = restore_analysis_state(events, 'b', 'auto')
        self.assertEqual(p, resolved); self.assertIsNone(state);self.assertEqual(mode,'manual')


if __name__ == '__main__': unittest.main()
