"""Visible board changes must match exactly one legal observed successor."""
import unittest

from live_evaluation.observed_state import ObservedPosition
from live_evaluation.perception import infer_transition, is_initial_board


class PerceptionTests(unittest.TestCase):
    def test_moderate_glyph_confidence_can_confirm_a_unique_visible_move(self):
        before=ObservedPosition.initial()
        after=before.apply('a3a4','N')
        for score in (.70,.75,.87):
            with self.subTest(score=score):
                confidence=[.95]*90;confidence[36]=score
                self.assertEqual(infer_transition(before,after.board,['a3a4','c3c4'],confidence),('a3a4','N'))
                self.assertIsNone(infer_transition(before,after.board,['a3a4'],confidence,threshold=.90))

    def test_initial_board_needs_every_square_known(self):
        p = ObservedPosition.initial()
        self.assertTrue(is_initial_board(p.board))
        labels = list(p.board); labels[0] = '?'
        self.assertFalse(is_initial_board(labels))

    def test_reveal_is_taken_from_visible_destination(self):
        p = ObservedPosition.initial()
        after = p.apply('a3a4', revealed='N')
        self.assertEqual(infer_transition(p, after.board, ['a3a4','c3c4']), ('a3a4', 'N'))

    def test_unknown_cells_and_low_confidence_never_confirm(self):
        p = ObservedPosition.initial()
        after = list(p.apply('a3a4', revealed='N').board)
        after[80] = '?'
        self.assertIsNone(infer_transition(p, after, ['a3a4']))
        after[80] = p.board[80]
        self.assertIsNone(infer_transition(p, after, ['a3a4'], [0.1]*90))

    def test_illegal_transition_and_unchanged_board_never_confirm(self):
        p = ObservedPosition.initial()
        self.assertIsNone(infer_transition(p, p.board, ['a3a4']))
        after = p.apply('a3a4', revealed='N')
        self.assertIsNone(infer_transition(p, after.board, ['c3c4']))

    def test_missed_two_plies_not_misread_as_single_move(self):
        p = ObservedPosition.initial()
        after = p.apply('a3a4', revealed='N').apply('a6a5', revealed='p')
        self.assertIsNone(infer_transition(p, after.board, ['a3a4']))

    def test_no_captured_hidden_identity_is_manufactured(self):
        p = ObservedPosition.initial().apply('a3a4', revealed='R').apply('a6a5', revealed='p')
        after = p.apply('a4a9')
        self.assertEqual(infer_transition(p, after.board, ['a4a9']), ('a4a9', None))


if __name__ == '__main__': unittest.main()
