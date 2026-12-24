"""Actual Tk canvas checks for both sides' live board suggestions."""
from dataclasses import replace
import tkinter as tk
import unittest

from PIL import Image

from live_evaluation.app import EvaluationApp
from live_evaluation.contracts import MoveSuggestion
from live_evaluation.controller import LiveController
from live_evaluation.geometry import BoardGeometry
from live_evaluation.observed_state import ObservedPosition
from live_evaluation.recognition import ScreenObservation
from live_evaluation.snapshot import PendingAnalysis


class BoardArrowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.window = tk.Tk(); cls.window.withdraw()

    @classmethod
    def tearDownClass(cls):
        cls.window.destroy()

    def setUp(self):
        app = self.app = EvaluationApp.__new__(EvaluationApp)
        app.canvas = tk.Canvas(self.window, width=640, height=760)
        self.addCleanup(app.canvas.destroy)
        app.canvas.winfo_width = lambda: 640
        app.canvas.winfo_height = lambda: 760
        app.image = Image.new('RGB', (800, 1000), '#d5af7b')
        app.geometry = BoardGeometry(40, 50, 760, 860)
        app._selected_square = None
        app.controller = None; app.monitoring = True
        app.recognizer = object(); app._image_live = True
        app._image_time = 1; app._observation_time = 2
        app._snapshot = PendingAnalysis.start(ObservedPosition.initial().board)
        app._observation = ScreenObservation('board', app.geometry, app._snapshot.position.board, (.95,) * 90)
        app._analysis_results = {}
        self.suggest('w', 'a3a4'); self.suggest('b', 'a6a5')

    def tearDown(self):
        self.app._photo = None

    def suggest(self, side, move):
        self.app._analysis_results[side] = {'suggestion': MoveSuggestion(
            move, self.app._snapshot.for_side(side).position_hash, 'default')}

    def arrows(self, side=None):
        return self.app.canvas.find_withtag('hint-arrow' if side is None else 'hint-' + side)

    def test_both_hypotheses_have_distinct_arrows_without_obstructing_labels(self):
        app = self.app; app._render()
        self.assertEqual(len(self.arrows()), 2)
        red, black = self.arrows('w')[0], self.arrows('b')[0]
        self.assertNotEqual(app.canvas.itemcget(red, 'fill'), app.canvas.itemcget(black, 'fill'))
        self.assertEqual(app.canvas.itemcget(red, 'arrow'), 'last')
        self.assertEqual(app.canvas.itemcget(black, 'arrow'), 'last')
        self.assertEqual(app.canvas.find_withtag('hint-label'), ())
        self.assertEqual(app.canvas.find_withtag('hint-label-background'), ())

    def test_both_arrows_follow_scaled_and_flipped_board_coordinates(self):
        app = self.app
        for bottom in (True, False):
            with self.subTest(red_bottom=bottom):
                app.geometry = replace(app.geometry, red_bottom=bottom)
                app._observation = replace(app._observation, geometry=app.geometry)
                app._render(); scale, ox, oy = app._image_transform
                for side, move in (('w', 'a3a4'), ('b', 'a6a5')):
                    start, end = app.geometry.point(move[:2]), app.geometry.point(move[2:])
                    expected = [ox+start[0]*scale, oy+start[1]*scale,
                                ox+end[0]*scale, oy+end[1]*scale]
                    self.assertEqual(app.canvas.coords(self.arrows(side)[0]), expected)

    def test_partial_or_failed_result_only_draws_available_side(self):
        self.app._analysis_results['b'] = {'status': '无合法着法'}
        self.app._render()
        self.assertEqual(len(self.arrows('w')), 1)
        self.assertEqual(self.arrows('b'), ())

    def test_confirmed_viewer_only_sees_their_own_hypothesis(self):
        for viewer in ('w','b'):
            with self.subTest(viewer=viewer):
                self.app._session_viewer=viewer
                self.app._render()
                self.assertEqual(len(self.arrows(viewer)),1)
                self.assertEqual(self.arrows('b' if viewer=='w' else 'w'),())
                text=self.app._analysis_hint_text()
                self.assertIn('假设红方走' if viewer=='w' else '假设黑方走',text)
                self.assertNotIn('假设黑方走' if viewer=='w' else '假设红方走',text)

    def test_stale_hypothesis_is_not_drawn(self):
        entry = self.app._analysis_results['b']
        entry['suggestion'] = replace(entry['suggestion'], position_hash='old-board')
        self.app._render()
        self.assertEqual(len(self.arrows('w')), 1)
        self.assertEqual(self.arrows('b'), ())

    def test_new_capture_id_hides_old_arrows_even_when_clock_ticks_are_equal(self):
        app=self.app;app._image_capture_id=2
        app._image_time=app._observation_time=10
        app._observation=replace(app._observation,evidence={'capture':{'id':1}})
        app._render()
        self.assertEqual(self.arrows(),())
        app._observation=replace(app._observation,evidence={'capture':{'id':2}})
        app._render()
        self.assertEqual(len(self.arrows()),2)

    def test_unclear_changed_paused_or_not_yet_recognized_frame_has_no_arrows(self):
        app = self.app; original = app._observation
        for condition in ('unknown', 'changed', 'paused', 'new_frame', 'offline'):
            with self.subTest(condition=condition):
                app._observation = original; app.monitoring = True; app._image_time = 1; app._image_live = True
                if condition == 'unknown': app._observation = ScreenObservation()
                if condition == 'changed': app._observation = replace(original, board=ObservedPosition.initial().apply('a3a4','P').board)
                if condition == 'paused': app.monitoring = False
                if condition == 'new_frame': app._image_time = 3
                if condition == 'offline': app._image_live = False
                app._render()
                self.assertEqual(self.arrows(), ())

    def test_redraw_removes_previous_arrows_when_results_are_cleared(self):
        app = self.app; app._render()
        self.assertEqual(len(self.arrows()), 2)
        app._analysis_results = {}; app._render()
        self.assertEqual(self.arrows(), ())

    def test_opposite_arrows_on_same_route_are_both_visible(self):
        self.suggest('w', 'a3a6'); self.suggest('b', 'a6a3')
        self.app._render()
        red = self.app.canvas.coords(self.arrows('w')[0])
        black = self.app.canvas.coords(self.arrows('b')[0])
        self.assertNotEqual(red, black[2:] + black[:2])

    def test_existing_single_controller_suggestion_still_draws(self):
        app = self.app; app._snapshot = None
        p = ObservedPosition.initial()
        app.controller = LiveController(p, 'default')
        app.controller.set_suggestion(MoveSuggestion('a3a4', p.position_hash, 'default'), ['a3a4'])
        app._render()
        self.assertEqual(len(self.arrows()), 1)


if __name__ == '__main__': unittest.main()
