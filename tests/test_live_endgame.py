"""Sparse-board regressions from the October 29 local game recordings."""
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from live_evaluation.geometry import BoardGeometry
from live_evaluation.recognition import GridLocator, LocalRecognizer
from live_evaluation.vision import BoardOrientationDetector


ASSETS = Path(__file__).resolve().parents[1] / 'live_evaluation' / 'assets'


def sparse_board():
    image = Image.new('RGB', (730, 840), '#d5af7b')
    draw = ImageDraw.Draw(image)
    for col in range(9):
        x = 70 + col * 70
        draw.line((x, 60, x, 690), fill='#926938', width=2)
    for row in range(10):
        y = 60 + row * 70
        draw.line((70, y, 630, y), fill='#926938', width=2)
    # Two pieces sharing a file cannot determine the lattice by themselves.
    for row in (1, 8):
        x, y = 350, 60 + row * 70
        draw.ellipse((x-26, y-26, x+26, y+26), fill='#e8bc72', outline='#75481d', width=3)
    return image


class EndgameGridTests(unittest.TestCase):
    def test_real_sixteen_piece_board_can_be_located_without_previous_geometry(self):
        with Image.open(ASSETS / 'sparse-wooden-endgame.png') as source:
            for scale in (.8, 1, 1.25, 1.5):
                with self.subTest(scale=scale):
                    image = source.resize((round(source.width*scale), round(source.height*scale)), Image.Resampling.BICUBIC)
                    geometry, circles = GridLocator().locate(image)
                    self.assertIsNotNone(geometry)
                    self.assertEqual(len(circles), 16)
                    for key, value in (('left', 38), ('top', 34), ('right', 540), ('bottom', 600)):
                        self.assertAlmostEqual(getattr(geometry, key), value*scale, delta=5*scale)

    def test_two_piece_board_uses_the_full_grid_at_different_scales_and_margins(self):
        source = sparse_board()
        for scale in (.7, 1.15):
            with self.subTest(scale=scale):
                scaled = source.resize((round(source.width*scale), round(source.height*scale)), Image.Resampling.BICUBIC)
                image = Image.new('RGB', (scaled.width+120, scaled.height+190), '#493017')
                image.paste(scaled, (47, 83))
                geometry, circles = GridLocator().locate(image)
                self.assertIsNotNone(geometry)
                self.assertEqual(len(circles), 2)
                for key, value, margin in (('left', 70, 47), ('top', 60, 83), ('right', 630, 47), ('bottom', 690, 83)):
                    self.assertAlmostEqual(getattr(geometry, key), value*scale+margin, delta=3)

    def test_sparse_previous_grid_is_validated_but_shifted_or_occluded_grid_is_rejected(self):
        image = sparse_board()
        geometry = BoardGeometry(70, 60, 630, 690, False)
        locator = GridLocator()
        checked, circles = locator.validate(image, geometry)
        self.assertIsNotNone(checked)
        self.assertFalse(checked.red_bottom)
        self.assertEqual(len(circles), 2)
        self.assertIsNone(locator.validate(image, replace(geometry, left=95, right=655))[0])
        draw = ImageDraw.Draw(image)
        draw.rectangle((60, 100, 640, 650), fill='#493017')
        self.assertIsNone(locator.validate(image, geometry)[0])
        self.assertIsNone(locator.locate(image)[0])


class EndgameOrientationTests(unittest.TestCase):
    def test_localized_king_glyphs_remain_readable_when_ocr_cannot_read_them(self):
        with Image.open(ASSETS / 'sparse-wooden-endgame.png') as image:
            reader = LocalRecognizer()
            with patch.object(reader, 'glyphs', side_effect=lambda patches, **kw: [{'text': '', 'confidence': 0} for _ in patches]):
                observation = reader.observe(image.convert('RGB'), allow_vlm=False, need_viewer=False)
        self.assertEqual(observation.board[5], 'K')  # f0, away from the home square
        self.assertEqual(observation.board[85], 'k')
        self.assertGreaterEqual(min(observation.confidence[i] for i in (5, 85)), .90)

    def test_empty_board_corners_exclude_the_outer_wooden_frame(self):
        with Image.open(ASSETS / 'sparse-wooden-endgame.png') as image:
            reader = LocalRecognizer()
            # This checks empty-square classification independently of the OCR service.
            with patch.object(reader, 'glyphs', side_effect=lambda patches, **kw: [{'text': '', 'confidence': 0} for _ in patches]):
                observation = reader.observe(image.convert('RGB'), allow_vlm=False, need_viewer=False)
        for index in (81, 89):
            self.assertEqual(observation.board[index], '.')
        for index in (0, 8):
            self.assertEqual(observation.board[index], 'X')

    def test_moved_kings_are_read_from_both_palaces_in_either_orientation(self):
        with Image.open(ASSETS / 'sparse-wooden-endgame.png') as source:
            for flipped in (False, True):
                with self.subTest(flipped=flipped):
                    image = source.transpose(Image.Transpose.ROTATE_180) if flipped else source.copy()
                    if flipped:
                        # A client flips square positions while keeping glyphs upright.
                        for row in range(10):
                            for col in range(9):
                                x, y = round(38+col*62.75), round(34+row*566/9)
                                crop = source.crop((x-30, y-30, x+30, y+30))
                                image.paste(crop, (source.width-x-30, source.height-y-30))
                    geometry = (BoardGeometry(35, 44, 537, 610) if flipped else BoardGeometry(38, 34, 540, 600))
                    detected = BoardOrientationDetector().detect(image, geometry)
                    self.assertEqual(detected.red_bottom, flipped)
                    self.assertGreaterEqual(detected.confidence, .90)


if __name__ == '__main__':
    unittest.main()
