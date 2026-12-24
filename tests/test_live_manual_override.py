"""Manual board corrections, pixel reuse and the live Tk selection workflow."""
from dataclasses import replace
import gc
from pathlib import Path
import time
import tkinter as tk
from tkinter import ttk
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from live_evaluation.app import EvaluationApp
from live_evaluation.contracts import BOARD_LABELS, MoveSuggestion
from live_evaluation.geometry import BoardGeometry
from live_evaluation.manual_override import (
    BLACK_MENU_ITEMS, EMPTY_MENU_ITEM, RED_MENU_ITEMS, apply_manual_square_to_observation,
    build_piece_menu_items, find_clickable_unread_square, index_square, square_index,
    unread_square_color_hint, validate_manual_label,
)
from live_evaluation.observed_state import ObservedPosition
from live_evaluation.recognition import LocalRecognizer, ScreenObservation
from live_evaluation.vision import BoardOrientationDetection, ViewerDetection


GEOMETRY = BoardGeometry(50, 50, 850, 950)


def board_image():
    image = Image.new('RGB', (900, 1000), '#d5af7b')
    image.putpixel(GEOMETRY.point('a0'), (190, 30, 20))
    image.putpixel(GEOMETRY.point('i9'), (25, 35, 45))
    return image


def fixed_recognizer():
    recognizer = LocalRecognizer()
    recognizer.locator.validate = Mock(return_value=(GEOMETRY, ()))
    recognizer.orientation.detect = Mock(return_value=BoardOrientationDetection(True, .99, {}))
    recognizer.viewer.detect = Mock(return_value=ViewerDetection(None, 0, 'unknown', {}))
    return recognizer


class ManualOverrideTests(unittest.TestCase):
    def test_coordinates_are_rank_major_and_strict(self):
        squares = [file + rank for rank in '0123456789' for file in 'abcdefghi']
        for index, square in enumerate(squares):
            self.assertEqual(square_index(square), index)
            self.assertEqual(index_square(index), square)
        for invalid in ('', 'a', 'a10', 'j0', 'A0', 'a９', 'a0 ', None, 0):
            with self.subTest(square=invalid):
                self.assertRaises(ValueError, square_index, invalid)
                self.assertRaises(ValueError, build_piece_menu_items, invalid)
        for invalid in (-1, 90, 1.5, True, None, '0'):
            with self.subTest(index=invalid):
                self.assertRaises(ValueError, index_square, invalid)

    def test_only_visible_labels_are_allowed(self):
        for code in BOARD_LABELS:
            self.assertEqual(validate_manual_label(code), code)
        for invalid in ('?', '', 'RR', '车', ' R', None, [], 0):
            with self.subTest(label=invalid):
                self.assertRaises(ValueError, validate_manual_label, invalid)

    def test_menu_orders_both_colors_then_empty_once(self):
        self.assertEqual(''.join(code for _, code in RED_MENU_ITEMS), 'RNBAKCPX')
        self.assertEqual(''.join(code for _, code in BLACK_MENU_ITEMS), 'rnbakcpx')
        self.assertEqual(EMPTY_MENU_ITEM, ('空格 (.)', '.'))
        for prefer_red in (True, False, None):
            with self.subTest(prefer_red=prefer_red):
                items = build_piece_menu_items('e5', prefer_red=prefer_red)
                self.assertEqual([index for index, item in enumerate(items)
                                  if item == {'type': 'separator'}], [8, 17])
                choices = [(item['label'], item['code']) for item in items if item['type'] == 'item']
                colors = (BLACK_MENU_ITEMS + RED_MENU_ITEMS if prefer_red is False
                          else RED_MENU_ITEMS + BLACK_MENU_ITEMS)
                self.assertEqual(choices, [*colors, EMPTY_MENU_ITEM])
                self.assertCountEqual([code for _, code in choices], BOARD_LABELS)

    def test_color_hint_only_uses_boolean_reading_for_requested_square(self):
        self.assertIsNone(unread_square_color_hint(None, 'g9'))
        self.assertIsNone(unread_square_color_hint(ScreenObservation(), 'g9'))
        for hint in (True, False, None, 0, 1, 'red'):
            with self.subTest(hint=hint):
                observation = ScreenObservation(evidence={'glyph_readings': {'87': {'red': hint}}})
                expected = hint if isinstance(hint, bool) else None
                self.assertIs(unread_square_color_hint(observation, 'g9'), expected)
                self.assertIsNone(unread_square_color_hint(observation, 'a0'))

    def test_click_uses_nearest_unread_center_and_smaller_spacing(self):
        for bottom in (True, False):
            with self.subTest(red_bottom=bottom):
                geometry = BoardGeometry(50, 50, 850, 1175, red_bottom=bottom)
                center_x, center_y = geometry.point('b2')
                unread = ('a2', 'b2')
                self.assertEqual(find_clickable_unread_square(
                    geometry, unread, center_x + 48, center_y), 'b2')
                self.assertIsNone(find_clickable_unread_square(
                    geometry, unread, center_x, center_y + 49))
                self.assertIsNone(find_clickable_unread_square(
                    geometry, unread, center_x + 35, center_y + 35))
                self.assertEqual(find_clickable_unread_square(
                    geometry, unread, center_x, center_y, radius_ratio=1.1), 'b2')
                self.assertIsNone(find_clickable_unread_square(geometry, unread, *geometry.point('c2')))
        self.assertIsNone(find_clickable_unread_square(None, ('a0',), 0, 0))
        self.assertIsNone(find_clickable_unread_square(GEOMETRY, (), 50, 50))

    def test_selection_preserves_prior_observation_and_its_evidence(self):
        original = ScreenObservation('board', GEOMETRY, evidence={'capture': {'id': 7}})
        first = apply_manual_square_to_observation(original, 'a0', '.')
        second = apply_manual_square_to_observation(first, 'i9', 'k', pixel_hash='pixels')
        self.assertEqual(original.evidence, {'capture': {'id': 7}})
        self.assertEqual(original.board, ('?',) * 90)
        self.assertEqual(first.board[-1], '?')
        self.assertEqual(first.confidence[-1], 0)
        self.assertEqual(first.evidence['manual_overrides'], {
            '0': {'square': 'a0', 'label': '.', 'source': 'manual_board_select'}})
        self.assertEqual(second.board, ('.',) + ('?',) * 88 + ('k',))
        self.assertEqual(second.confidence, (1.,) + (0.,) * 88 + (1.,))
        self.assertEqual(second.evidence['capture'], {'id': 7})
        self.assertEqual(second.evidence['manual_overrides'], {
            **first.evidence['manual_overrides'],
            '89': {'square': 'i9', 'label': 'k', 'source': 'manual_board_select', 'pixel_hash': 'pixels'}})

    def test_invalid_selection_never_enters_cache(self):
        recognizer = fixed_recognizer()
        board = ScreenObservation('board', GEOMETRY)
        image = board_image()
        for observation, square, label in (
            (board, 'z0', 'N'), (board, 'a0', '?'), (None, 'a0', 'N'),
            (replace(board, scene='ready'), 'a0', 'N'), (replace(board, geometry=None), 'a0', 'N'),
        ):
            with self.subTest(scene=getattr(observation, 'scene', None), square=square, label=label):
                self.assertRaises(ValueError, apply_manual_square_to_observation, observation, square, label)
                self.assertRaises(ValueError, recognizer.register_manual_square, image, observation, square, label)
        self.assertFalse(recognizer._manual_square_cache)


class ManualCacheTests(unittest.TestCase):
    def test_same_pixels_override_previous_reading_and_fresh_check_until_changed_or_reset(self):
        recognizer = fixed_recognizer()
        image = board_image()

        def read(frame, previous=None):
            return recognizer.observe(frame, geometry=GEOMETRY, previous=previous, allow_vlm=False)

        previous = read(image)
        self.assertEqual(previous.board[0], '.')
        with patch.object(recognizer, 'square_pixels', side_effect=AssertionError('unexpected recrop')):
            selected, digest = recognizer.register_manual_square(image, previous, 'a0', 'R')
        self.assertEqual(digest, previous.evidence['square_pixels']['0'])
        changed = image.copy()
        changed.putpixel(GEOMETRY.point('a0'), (190, 30, 21))
        for prior in (previous, None):
            with self.subTest(fresh=prior is None):
                observed = read(image, previous=prior)
                self.assertEqual(observed.board, selected.board)
                self.assertEqual(observed.confidence[0], 1.0)
                self.assertEqual(observed.evidence['manual_overrides'], selected.evidence['manual_overrides'])
                reread = read(changed, previous=observed if prior else None)
                self.assertEqual(reread.board[0], '.')
                self.assertNotIn('0', reread.evidence.get('manual_overrides', {}))
        recognizer.reset_cache()
        self.assertEqual(read(image).board, previous.board)
        self.assertFalse(recognizer._manual_square_cache)

    def test_registration_falls_back_to_frame_or_leaves_selection_uncached(self):
        recognizer = fixed_recognizer()
        image = board_image()
        original = ScreenObservation('board', GEOMETRY)
        local, missing = recognizer.register_manual_square(None, original, 'i9', '.')
        self.assertIsNone(missing)
        self.assertEqual(local.board[89], '.')
        self.assertNotIn('pixel_hash', local.evidence['manual_overrides']['89'])
        self.assertFalse(recognizer._manual_square_cache)
        recognizer._manual_square_cache.update({str(index): 'X' for index in range(201)})
        updated, digest = recognizer.register_manual_square(image, original, 'i9', 'n')
        self.assertEqual(digest, recognizer.square_pixels(image, GEOMETRY, 89))
        self.assertEqual(updated.board[89], 'n')
        self.assertEqual(recognizer._manual_square_cache, {digest: 'n'})


class ManualBoardPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tk.Tk()
        cls.root.withdraw()

    @classmethod
    def tearDownClass(cls):
        cls.root.destroy()
        del cls.root
        gc.collect()

    def setUp(self):
        window = tk.Toplevel(self.root)
        window.withdraw()
        self.addCleanup(window.destroy)
        window.after = Mock()
        with patch('live_evaluation.app.windows.list_windows', return_value=[]), \
             patch('live_evaluation.app.load_candidates', return_value=[SimpleNamespace(label='default')]), \
             patch.object(LocalRecognizer, 'from_file', return_value=fixed_recognizer()):
            app = self.app = EvaluationApp(window, Path('.'))
        self.addCleanup(app._close_piece_menu)
        window.after.reset_mock()
        app.canvas.winfo_width = lambda: 640
        app.canvas.winfo_height = lambda: 760
        app.image = board_image()
        app.info = SimpleNamespace(hwnd=4, left=0, top=0, width=900, height=1000)
        app._image_live = True
        app.geometry = GEOMETRY
        app._capture_sequence = 1
        board = list(ObservedPosition.initial().board)
        board[0] = '?'
        scores = [1.] * 90
        scores[0], scores[89] = 0., .5
        evidence = {
            'image_size': list(app.image.size),
            'capture': {'id': 1, 'at': time.monotonic(), 'bounds': [0, 0, 900, 1000]},
            'glyph_readings': {'0': {'red': True}, '89': {'red': False}},
            'square_pixels': {str(index): app.recognizer.square_pixels(app.image, GEOMETRY, index)
                              for index in range(90)},
        }
        app._assistance_observed(ScreenObservation('board', GEOMETRY, tuple(board), tuple(scores),
                                                    evidence=evidence))
        popup = patch.object(tk.Menu, 'tk_popup', autospec=True)
        self.popup = popup.start()
        self.addCleanup(popup.stop)

    def event(self, square):
        scale, offset_x, offset_y = self.app._image_transform
        image_x, image_y = self.app.geometry.point(square)
        return SimpleNamespace(x=round(offset_x + scale * image_x), y=round(offset_y + scale * image_y),
                               x_root=300, y_root=400)

    def choose(self, square, label):
        self.app._canvas_click(self.event(square))
        menu = self.app._piece_menu
        self.assertIsInstance(menu, tk.Menu)
        menu.invoke(menu.index(label))
        self.assertIsNone(self.app._piece_menu)

    def test_panel_has_no_advanced_tabs_or_deleted_commands(self):
        children = self.app.root.winfo_children()
        texts = []
        while children:
            widget = children.pop()
            self.assertNotIsInstance(widget, ttk.Notebook)
            if 'text' in widget.keys():
                texts.append(str(widget.cget('text')))
            children.extend(widget.winfo_children())
        self.assertIn('刷新识别', texts)
        for title in ('高级：识别与窗口', '高级：修复与导出'):
            self.assertNotIn(title, ''.join(texts))
        for name in ('_correct', '_restore', '_export', '_begin_calibrate', '_place', '_sample',
                     '_open_image', '_verify_initial', '_start_platform', '_confirm_manual',
                     '_captured', '_accept_capture_for_context'):
            self.assertFalse(hasattr(self.app, name), name)

    def test_scaled_highlights_banner_and_hover_follow_only_unread_squares(self):
        app = self.app
        canvas = app.canvas
        self.assertIn('请点击左侧棋盘高亮 "?" 格子手动选择棋子', app.hint_var.get())
        self.assertTrue(canvas.bind('<Motion>'))
        self.assertTrue(canvas.bind('<Button-1>'))
        self.assertEqual(len(canvas.find_withtag('unread-ring')), 2)
        self.assertEqual(len(canvas.find_withtag('unread-halo')), 2)
        for square in ('a0', 'i9'):
            tagged = set(canvas.find_withtag('unread-' + square))
            for tag in ('unread-ring', 'unread-halo'):
                self.assertEqual(len(tagged.intersection(canvas.find_withtag(tag))), 1)
            badges = tagged.intersection(canvas.find_withtag('unread-badge'))
            self.assertEqual([canvas.itemcget(item, 'text') for item in badges if canvas.type(item) == 'text'],
                             ['?'])
            app._canvas_motion(self.event(square))
            self.assertEqual(str(canvas.cget('cursor')), 'hand2')
            app._canvas_motion(self.event('e4'))
            self.assertEqual(str(canvas.cget('cursor')), '')
        banner = canvas.find_withtag('unread-banner')
        self.assertTrue(any('未识别 2 格' in canvas.itemcget(item, 'text')
                            for item in banner if canvas.type(item) == 'text'))
        self.assertLess(canvas.bbox('unread-banner')[3], app._image_transform[2])
        self.assertFalse(canvas.find_withtag('unread-e4'))

    def test_popup_header_and_all_selectable_entries_follow_color_hint(self):
        app = self.app
        for square, colors in (('a0', RED_MENU_ITEMS + BLACK_MENU_ITEMS),
                               ('i9', BLACK_MENU_ITEMS + RED_MENU_ITEMS)):
            with self.subTest(square=square):
                self.popup.reset_mock()
                app._canvas_click(self.event(square))
                menu = app._piece_menu
                self.assertIsInstance(menu, tk.Menu)
                self.popup.assert_called_once_with(menu, 300, 400)
                self.assertEqual(menu.entrycget(0, 'state'), 'disabled')
                self.assertIn(square, menu.entrycget(0, 'label'))
                commands = [index for index in range(1, menu.index('end') + 1)
                            if menu.type(index) == 'command']
                self.assertEqual([menu.entrycget(index, 'label') for index in commands],
                                 [display for display, _ in (*colors, EMPTY_MENU_ITEM)])
                for index in commands:
                    self.assertEqual(menu.entrycget(index, 'state'), 'normal')
                    self.assertTrue(menu.entrycget(index, 'command'))
        self.popup.reset_mock()
        app._canvas_click(self.event('e4'))
        self.popup.assert_not_called()
        self.assertIsNone(app._piece_menu)

    def test_last_choice_waits_for_matching_capture_before_sync_and_hint(self):
        app = self.app
        app._launch = lambda name, work, done, kind: done(work())
        app.recorder = Mock(finished=False)
        app.adapter = Mock()
        app.adapter.legal_moves.return_value = ['a3a4']
        position = ObservedPosition.initial()
        suggestion = MoveSuggestion('a3a4', position.position_hash, 'default', info={'legal_moves': ['a3a4']})
        app.adapter.suggest.return_value = suggestion
        app._session_mode, app._session_candidate_id = 'manual', 'default'
        app.monitoring = True
        app.precompute_var.set(False)
        app.viewer_var.set('w')
        hashes = app._observation.evidence['square_pixels']
        self.choose('a0', '红 暗子 (X)')
        self.assertEqual(app._observation.unread_squares, ('i9',))
        self.assertEqual(app._observation.board[0], 'X')
        self.assertFalse(app.canvas.find_withtag('unread-a0'))
        self.assertTrue(app.canvas.find_withtag('unread-i9'))
        self.assertTrue(app.canvas.find_withtag('unread-banner'))
        self.assertIn('还有 1 格未识别', app.hint_var.get())
        app.root.after.assert_not_called()
        self.choose('i9', '黑 暗子 (x)')
        self.assertTrue(app._observation.complete)
        self.assertEqual(app._observation.board, position.board)
        self.assertFalse(app.canvas.find_withtag('unread-guide'))
        self.assertFalse(app.canvas.find_withtag('unread-banner'))
        self.assertEqual(app.recognizer._manual_square_cache, {hashes['0']: 'X', hashes['89']: 'x'})
        selections = [entry.args[1] for entry in app.recorder.append.call_args_list
                      if entry.args[0] == 'manual_square_selected']
        self.assertEqual(selections, [
            {'square': 'a0', 'label': 'X', 'pixel_hash': hashes['0'], 'source': 'manual_board_select'},
            {'square': 'i9', 'label': 'x', 'pixel_hash': hashes['89'], 'source': 'manual_board_select'},
        ])
        app.root.after.assert_called_once_with(120, app.capture)
        self.assertFalse(app.initial_verified)
        app.adapter.legal_moves.assert_not_called()
        app.adapter.suggest.assert_not_called()
        with patch('live_evaluation.assistant_flow.windows.get_window', return_value=app.info), \
             patch('live_evaluation.assistant_flow.windows.capture_window', return_value=app.image.copy()) as capture:
            app.root.after.call_args.args[1]()
        capture.assert_called_once_with(app.info.hwnd)
        self.assertTrue(app.initial_verified)
        self.assertEqual(app._observation.evidence['capture']['id'], 2)
        self.assertEqual(set(app._observation.evidence['manual_overrides']), {'0', '89'})
        app.adapter.suggest.assert_called_once()
        self.assertEqual(app.controller.suggestion, suggestion)
        self.assertEqual(app.controller.phase, 'suggestion_ready')
        self.assertTrue(app.canvas.find_withtag('hint-arrow'))

    def test_refresh_destroys_open_menu_clears_cache_and_requests_capture(self):
        app = self.app
        self.choose('a0', '红 车 (R)')
        self.assertTrue(app.recognizer._manual_square_cache)
        app._canvas_click(self.event('i9'))
        menu = app._piece_menu
        self.assertTrue(menu.winfo_exists())
        app.capture = Mock()
        with patch.object(app.recognizer, 'reset_cache', wraps=app.recognizer.reset_cache) as reset:
            app._refresh_recognition()
        reset.assert_called_once_with()
        self.assertFalse(app.recognizer._manual_square_cache)
        self.assertIsNone(app._piece_menu)
        self.assertFalse(menu.winfo_exists())
        self.assertIsNone(app._observation)
        app.capture.assert_called_once_with()

    def test_recognition_started_before_click_cannot_replace_manual_observation(self):
        app = self.app
        original_image = app.image
        app._launch = Mock()
        app._assistance_frame((app.info, original_image.copy(), ''))
        name, work, done, _ = app._launch.call_args.args
        self.assertEqual(name, 'recognize')
        with patch('live_evaluation.assistant_flow.windows.get_window', return_value=app.info):
            stale, valid = work()
        self.assertTrue(valid)
        self.assertNotEqual(stale.board[0], 'N')
        self.choose('a0', '红 马 (N)')
        selected = app._observation
        done((stale, valid))
        self.assertIs(app._observation, selected)
        self.assertIs(app.image, original_image)
        self.assertEqual(app.labels[0], 'N')
        self.assertEqual(app._observation.unread_squares, ('i9',))
