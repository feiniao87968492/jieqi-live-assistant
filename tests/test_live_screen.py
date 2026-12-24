"""Platform-independent tests for screen geometry and conservative vision."""

from __future__ import annotations

import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from live_evaluation.geometry import BoardGeometry
from live_evaluation.vision import PieceTemplateBank, ReadyDetector
from live_evaluation.windows import WindowInfo, WindowError, assert_clickable, click_point


ROOT = Path(__file__).resolve().parents[1]
READY_FIXTURE = ROOT / "live_evaluation" / "assets" / "ready_panel.png"


class BoardGeometryTests(unittest.TestCase):
    def test_red_bottom_maps_natural_files_and_reversed_ranks(self):
        board = BoardGeometry(40, 30, 840, 930, red_bottom=True)

        self.assertEqual(board.point("a9"), (40, 30))
        self.assertEqual(board.point("i0"), (840, 930))
        self.assertEqual(board.point("e4"), (440, 530))
        self.assertEqual(board.square_at(40, 30), "a9")
        self.assertEqual(board.square_at(840, 930), "i0")

    def test_black_bottom_rotates_both_axes(self):
        board = BoardGeometry(40, 30, 840, 930, red_bottom=False)

        self.assertEqual(board.point("i0"), (40, 30))
        self.assertEqual(board.point("a9"), (840, 930))
        self.assertEqual(board.square_at(40, 30), "i0")
        self.assertEqual(board.square_at(840, 930), "a9")

    def test_all_ninety_squares_round_trip_on_integer_and_fractional_grids(self):
        for board in (
            BoardGeometry(13, 27, 813, 927),
            BoardGeometry(0.25, 10.5, 799.75, 901.5, red_bottom=False),
        ):
            for rank in range(10):
                for file_index in range(9):
                    square = f"{chr(ord('a') + file_index)}{rank}"
                    self.assertEqual(board.square_at(*board.point(square)), square)

    def test_outside_click_and_invalid_square_fail_closed(self):
        board = BoardGeometry(10, 20, 810, 920)

        self.assertIsNone(board.square_at(9, 20))
        self.assertIsNone(board.square_at(810, 921))
        with self.assertRaises(ValueError):
            board.point("j0")
        with self.assertRaises(ValueError):
            board.point("a10")

    def test_serialization_keeps_float_bounds_and_orientation(self):
        board = BoardGeometry(-12.5, 7, 787.5, 907, red_bottom=False)

        self.assertEqual(BoardGeometry.from_dict(board.to_dict()), board)

    def test_geometry_round_trips_at_supported_display_scales(self):
        for scale in (1.0, 1.25, 1.5):
            for red_bottom in (True, False):
                board = BoardGeometry(50 * scale, 48 * scale, 620 * scale, 685 * scale, red_bottom)
                for rank in range(10):
                    for file_index in range(9):
                        square = f"{chr(ord('a') + file_index)}{rank}"
                        self.assertEqual(board.square_at(*board.point(square)), square)

    def test_geometry_rejects_nonfinite_or_inverted_calibration(self):
        for bounds in ((0, 0, 0, 9), (0, 0, 8, -1), (0, 0, float("nan"), 9)):
            with self.assertRaises(ValueError):
                BoardGeometry(*bounds)


class ReadyDetectorTests(unittest.TestCase):
    def test_bundled_template_detects_only_the_supplied_preparation_screen(self):
        self.assertTrue(READY_FIXTURE.is_file(), "the redacted preparation-panel fixture is required")
        detector = ReadyDetector()
        preparation = Image.open(READY_FIXTURE).convert("RGB")

        self.assertGreaterEqual(detector.detect(preparation), 0.99)
        self.assertLess(detector.detect(Image.new("RGB", preparation.size, (30, 30, 30))), 0.5)

    def test_preparation_detector_handles_display_scaling(self):
        detector = ReadyDetector()
        preparation = Image.open(READY_FIXTURE).convert("RGB")
        half_size = preparation.resize((preparation.width // 2, preparation.height // 2))

        self.assertGreaterEqual(detector.detect(half_size), 0.8)

    def test_start_point_is_relative_to_the_matched_panel(self):
        detector = ReadyDetector()
        preparation = Image.open(READY_FIXTURE).convert("RGB")
        canvas = Image.new("RGB", (800, 900), (80, 50, 22))
        canvas.paste(preparation, (73, 99))

        self.assertEqual(detector.start_point(canvas), (336, 498))
        self.assertIsNone(detector.start_point(Image.new("RGB", (800, 900), "white")))

    def test_start_point_is_scaled_with_the_panel(self):
        detector = ReadyDetector()
        preparation = Image.open(READY_FIXTURE).convert("RGB")
        for scale in (0.5, 1.25, 1.5):
            scaled = preparation.resize((int(preparation.width * scale), int(preparation.height * scale)), Image.Resampling.BILINEAR)
            point = detector.start_point(scaled)
            self.assertIsNotNone(point)
            self.assertLessEqual(abs(point[0] - 263 * scale), 1)
            self.assertLessEqual(abs(point[1] - 399 * scale), 1)

    def test_preparation_matches_between_preset_display_scales(self):
        detector = ReadyDetector()
        preparation = Image.open(READY_FIXTURE).convert("RGB")
        for scale in (0.72, 0.965, 1.216, 1.4):
            with self.subTest(scale=scale):
                scaled = preparation.resize((round(preparation.width * scale),
                    round(preparation.height * scale)), Image.Resampling.BILINEAR)
                canvas = Image.new("RGB", (scaled.width + 120, scaled.height + 160), (80, 50, 22))
                canvas.paste(scaled, (47, 83))
                self.assertGreaterEqual(detector.detect(canvas), 0.92)
                point = detector.start_point(canvas)
                self.assertIsNotNone(point)
                self.assertLessEqual(abs(point[0] - (47 + 263 * scale)), 2)
                self.assertLessEqual(abs(point[1] - (83 + 399 * scale)), 2)


class PieceTemplateBankTests(unittest.TestCase):
    @staticmethod
    def _piece(color: tuple[int, int, int], radius: int = 10) -> Image.Image:
        image = Image.new("RGB", (32, 32), (214, 181, 139))
        draw = ImageDraw.Draw(image)
        draw.ellipse((16 - radius, 16 - radius, 16 + radius, 16 + radius), fill=color)
        draw.line((16 - radius // 2, 16, 16 + radius // 2, 16), fill=(30, 24, 22), width=2)
        return image

    def test_missing_templates_and_unmatched_squares_are_unknown(self):
        bank = PieceTemplateBank()

        self.assertEqual(bank.classify(self._piece((190, 30, 35)))[0], "?")
        bank.add("R", self._piece((190, 30, 35)))
        self.assertEqual(bank.classify(self._piece((35, 45, 52), radius=4))[0], "?")

    def test_only_valid_piece_labels_can_be_added(self):
        bank = PieceTemplateBank()
        with self.assertRaises(ValueError):
            bank.add("hidden_truth", self._piece((190, 30, 35)))

    def test_observation_contains_all_ninety_squares_and_preserves_unknowns(self):
        geometry = BoardGeometry(16, 16, 272, 304)
        image = Image.new("RGB", (289, 321), (214, 181, 139))
        draw = ImageDraw.Draw(image)
        centers = [geometry.point(f"{chr(ord('a') + file_index)}{rank}") for rank in range(10) for file_index in range(9)]
        red = self._piece((190, 30, 35), radius=8).resize((20, 20))
        for x, y in centers:
            draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(120, 74, 42))
        image.paste(red, (geometry.point("a0")[0] - 10, geometry.point("a0")[1] - 10))

        bank = PieceTemplateBank()
        bank.add("R", bank.crop_square(image, geometry, "a0"))
        labels, confidence = bank.observe(image, geometry)

        self.assertEqual(len(labels), 90)
        self.assertEqual(len(confidence), 90)
        self.assertEqual(labels[0], "R")  # a0 is the first row-major screen-independent square.
        self.assertEqual(labels[1], "?")
        self.assertEqual(confidence[1], 0.0)

    def test_square_crop_is_centered_at_the_configured_intersection(self):
        geometry = BoardGeometry(16, 16, 272, 304)
        image = Image.new("RGB", (289, 321), "white")
        draw = ImageDraw.Draw(image)
        draw.ellipse((6, 6, 26, 26), fill="red")

        cropped = PieceTemplateBank.crop_square(image, geometry, "a9")

        self.assertEqual(cropped.getpixel((cropped.width // 2, cropped.height // 2)), (255, 0, 0))

    def test_persisted_templates_keep_red_and_black_labels_distinct_on_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            bank = PieceTemplateBank(directory)
            red = self._piece((190, 30, 35))
            black = self._piece((35, 45, 52))
            bank.add("R", red)
            bank.add("r", black)
            reloaded = PieceTemplateBank(directory)

            self.assertEqual(reloaded.classify(red)[0], "R")
            self.assertEqual(reloaded.classify(black)[0], "r")

    def test_mid_observation_sampling_takes_effect_on_next_frame_only(self):
        geometry = BoardGeometry(16, 16, 272, 304)
        image = Image.new("RGB", (289, 321), (214, 181, 139))
        bank = PieceTemplateBank()
        crop = bank.crop_square
        sampled = False

        def crop_and_sample(frame, board, square):
            nonlocal sampled
            patch_image = crop(frame, board, square)
            if not sampled:
                sampled = True
                bank.add(".", patch_image)
            return patch_image

        with patch.object(bank, "crop_square", side_effect=crop_and_sample):
            labels, _ = bank.observe(image, geometry)

        self.assertEqual(set(labels), {"?"})
        self.assertEqual(set(bank.observe(image, geometry)[0]), {"."})


class ViewerDetectorTests(unittest.TestCase):
    @staticmethod
    def detector_type(test):
        from live_evaluation import vision
        detector_type = getattr(vision, "ViewerDetector", None)
        test.assertIsNotNone(detector_type, "explicit side evidence detector is missing")
        return detector_type

    def test_without_explicit_side_marker_detection_stays_unknown(self):
        detector_type = self.detector_type(self)
        if detector_type is None:
            return
        image = Image.new("RGB", (120, 120), (210, 180, 140))

        result = detector_type().detect(image)

        self.assertIsNone(result.viewer)
        self.assertEqual(result.source, "none")
        self.assertLess(result.confidence, 0.90)

    def test_explicit_marker_identifies_side_without_using_board_orientation(self):
        detector_type = self.detector_type(self)
        if detector_type is None:
            return
        image = Image.new("RGB", (120, 60), (210, 180, 140))
        draw = ImageDraw.Draw(image)
        draw.rectangle((8, 8, 27, 27), fill=(220, 30, 35))
        detector = detector_type(markers=(
            {"viewer": "w", "box": [8, 8, 28, 28], "rgb": [220, 30, 35], "tolerance": 8,
             "source": "red_side_label"},
            {"viewer": "b", "box": [92, 8, 112, 28], "rgb": [35, 40, 45], "tolerance": 8,
             "source": "black_side_label"},
        ))

        result = detector.detect(image)

        self.assertEqual(result.viewer, "w")
        self.assertGreaterEqual(result.confidence, 0.90)
        self.assertEqual(result.source, "red_side_label")
        self.assertEqual(result.evidence["box"], [8, 8, 28, 28])

    def test_conflicting_explicit_markers_are_ambiguous(self):
        detector_type = self.detector_type(self)
        if detector_type is None:
            return
        image = Image.new("RGB", (80, 40), (210, 180, 140))
        draw = ImageDraw.Draw(image)
        draw.rectangle((8, 8, 27, 27), fill=(220, 30, 35))
        draw.rectangle((52, 8, 71, 27), fill=(35, 40, 45))
        detector = detector_type(markers=(
            {"viewer": "w", "box": [8, 8, 28, 28], "rgb": [220, 30, 35], "tolerance": 8},
            {"viewer": "b", "box": [52, 8, 72, 28], "rgb": [35, 40, 45], "tolerance": 8},
        ))

        result = detector.detect(image)

        self.assertIsNone(result.viewer)
        self.assertEqual(result.source, "ambiguous")

    def test_tiantian_avatar_borders_identify_black_from_both_player_badges(self):
        from live_evaluation.vision import ViewerDetector
        fixture = ROOT / 'live_evaluation/assets/side_borders_black.png'
        self.assertTrue(fixture.is_file(), 'redacted real avatar border fixture is required')
        with Image.open(fixture) as source:
            image = source.convert('RGB')
        for scale in (1.0, .5, 1.25):
            with self.subTest(scale=scale):
                result = ViewerDetector().detect(image.resize((round(image.width*scale),round(image.height*scale))))
                self.assertEqual(result.viewer, 'b')
                self.assertGreaterEqual(result.confidence, .90)
                self.assertEqual(result.source, 'tiantian_avatar_borders')
                self.assertEqual(result.evidence['opponent_viewer'], 'w')

    def test_swapped_avatar_borders_identify_red_and_missing_or_conflicting_borders_reject(self):
        from live_evaluation.vision import ViewerDetector
        fixture = ROOT / 'live_evaluation/assets/side_borders_black.png'
        self.assertTrue(fixture.is_file(), 'redacted real avatar border fixture is required')
        with Image.open(fixture) as source:
            image = source.convert('RGB')
        top=(23,90,135,202);bottom=(683,1384,795,1496)
        red,black=image.crop(top),image.crop(bottom)
        swapped=image.copy();swapped.paste(black,top[:2]);swapped.paste(red,bottom[:2])
        self.assertEqual(ViewerDetector().detect(swapped).viewer, 'w')
        conflict=image.copy();conflict.paste(red,bottom[:2])
        self.assertIsNone(ViewerDetector().detect(conflict).viewer)
        missing=image.copy();ImageDraw.Draw(missing).rectangle(top,fill=(100,75,43))
        self.assertIsNone(ViewerDetector().detect(missing).viewer)
        self.assertIsNone(ViewerDetector().detect(Image.open(READY_FIXTURE).convert('RGB')).viewer)

    def test_color_marker_rejects_a_different_pattern_with_the_same_mean_color(self):
        from live_evaluation.vision import ViewerDetector
        detector=ViewerDetector(markers=({'viewer':'w','box':[0,0,20,20],
            'rgb':[120,120,120],'tolerance':8},))
        image=Image.new('RGB',(20,20),(0,0,0))
        ImageDraw.Draw(image).rectangle((0,0,9,19),fill=(240,240,240))
        self.assertIsNone(detector.detect(image).viewer)


class BoardOrientationDetectorTests(unittest.TestCase):
    def test_visible_king_glyphs_determine_orientation_independently_of_viewer(self):
        from live_evaluation import vision
        detector_type=getattr(vision,'BoardOrientationDetector',None)
        self.assertIsNotNone(detector_type, 'independent board orientation detector is missing')
        red=ROOT/'live_evaluation/assets/king-red-glyph.png'
        black=ROOT/'live_evaluation/assets/king-black-glyph.png'
        self.assertTrue(red.is_file() and black.is_file())
        board=BoardGeometry(50,80,850,980)
        for red_bottom in (True,False):
            with self.subTest(red_bottom=red_bottom):
                image=Image.new('RGB',(900,1060),(210,180,140))
                for glyph,center in ((black if red_bottom else red,(450,80)),
                                     (red if red_bottom else black,(450,980))):
                    with Image.open(glyph) as source:
                        patch_image=source.convert('RGB').resize((55,55))
                    image.paste(patch_image,(center[0]-27,center[1]-27))
                result=detector_type().detect(image,board)
                self.assertEqual(result.red_bottom,red_bottom)
                self.assertGreaterEqual(result.confidence,.90)

    def test_missing_or_conflicting_king_glyphs_leave_orientation_unknown(self):
        from live_evaluation import vision
        detector_type=getattr(vision,'BoardOrientationDetector',None)
        self.assertIsNotNone(detector_type)
        image=Image.new('RGB',(300,400),(210,180,140))
        self.assertIsNone(detector_type().detect(image,BoardGeometry(20,50,280,350)).red_bottom)


class _FakeGui:
    def IsWindow(self, hwnd):
        return hwnd == 17

    def IsWindowVisible(self, hwnd):
        return True

    def IsIconic(self, hwnd):
        return False

    def ClientToScreen(self, hwnd, point):
        return (-800, 25)

    def GetClientRect(self, hwnd):
        return (0, 0, 640, 900)

    def GetWindowText(self, hwnd):
        return "chosen chess window"

    def GetAncestor(self, hwnd, flag):
        return hwnd

    def GetForegroundWindow(self):
        return 17

    def WindowFromPoint(self, point):
        return 17


class WindowGuardTests(unittest.TestCase):
    def test_guard_accepts_same_client_and_foreground_on_negative_monitor(self):
        expected = WindowInfo(17, "chosen chess window", -800, 25, 640, 900)
        with patch("live_evaluation.windows._win32", return_value=(_FakeGui(), None, None)):
            assert_clickable(17, -500, 200, expected)

    def test_guard_rejects_stale_geometry_and_occluded_click(self):
        expected = WindowInfo(17, "chosen chess window", -799, 25, 640, 900)
        gui = _FakeGui()
        with patch("live_evaluation.windows._win32", return_value=(gui, None, None)):
            with self.assertRaises(WindowError):
                assert_clickable(17, -500, 200, expected)
            gui.WindowFromPoint = lambda point: 99
            expected = WindowInfo(17, "chosen chess window", -800, 25, 640, 900)
            with self.assertRaises(WindowError):
                assert_clickable(17, -500, 200, expected)

    def test_guard_rejects_wrong_foreground_and_outside_the_client_area(self):
        expected = WindowInfo(17, "chosen chess window", -800, 25, 640, 900)
        gui = _FakeGui()
        with patch("live_evaluation.windows._win32", return_value=(gui, None, None)):
            with self.assertRaises(WindowError):
                assert_clickable(17, -159, 200, expected)
            gui.GetForegroundWindow = lambda: 99
            with self.assertRaises(WindowError):
                assert_clickable(17, -500, 200, expected)

    def test_click_function_emits_one_down_and_up_without_dragging(self):
        events = []

        class FakeApi:
            def SetCursorPos(self, point):
                events.append(("position", point))

            def mouse_event(self, *args):
                events.append(("mouse", args[0]))

        class FakeCon:
            MOUSEEVENTF_LEFTDOWN = 2
            MOUSEEVENTF_LEFTUP = 4

        with patch("live_evaluation.windows._win32", return_value=(None, FakeCon(), FakeApi())):
            click_point(-500, 200)

        self.assertEqual(events, [("position", (-500, 200)), ("mouse", 2), ("mouse", 4)])


if __name__ == "__main__":
    unittest.main()
