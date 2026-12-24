"""Repeatable local screen audits distinguish fitted samples from validation."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from live_evaluation.geometry import BoardGeometry
from live_evaluation.vision import PieceTemplateBank


class CalibrationAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.geometry = BoardGeometry(16, 16, 272, 304)
        image = Image.new('RGB', (289, 321), (214, 181, 139))
        image.save(self.root / 'board.png')
        bank = PieceTemplateBank(self.root / 'pieces')
        bank.add('.', bank.crop_square(image, self.geometry, 'a0'))
        self.sample = {'image': 'board.png', 'image_sha256': hashlib.sha256(
            (self.root / 'board.png').read_bytes()).hexdigest(),
            'geometry': self.geometry.to_dict(), 'board': '.' * 90, 'role': 'template_fit'}

    def write_manifest(self, samples):
        (self.root / 'samples.json').write_text(json.dumps({
            'schema': 'jieqi-live-calibration-v1', 'samples': samples}), encoding='utf-8')

    def test_audit_reports_missing_classes_without_claiming_platform_acceptance(self):
        from live_evaluation.calibration import audit_profile
        self.write_manifest([self.sample])
        result = audit_profile(self.root)
        self.assertEqual(result['correct'], 90)
        self.assertEqual(result['unknown'], 0)
        self.assertEqual(result['incorrect'], 0)
        self.assertEqual(result['by_role']['template_fit']['squares'], 90)
        self.assertEqual(len(result['missing_labels']), 16)
        self.assertEqual(result['validation_samples'], 0)
        self.assertEqual(result['scope'], 'labelled_screen_samples_only')

    def test_validation_wrong_and_unknown_are_separate_from_template_fit(self):
        from live_evaluation.calibration import audit_profile
        unknown = Image.new('RGB', (289, 321), 'black')
        unknown.save(self.root / 'unknown.png')
        validation = {**self.sample, 'role': 'validation', 'board': 'X' + '.' * 89}
        blocked = {**self.sample, 'role': 'negative_control', 'image': 'unknown.png',
            'image_sha256': hashlib.sha256((self.root / 'unknown.png').read_bytes()).hexdigest(),
            'board': '?' * 90}
        self.write_manifest([self.sample, validation, blocked])
        result = audit_profile(self.root)
        self.assertEqual(result['by_role']['validation']['incorrect'], 1)
        self.assertEqual(result['by_role']['validation']['unknown'], 0)
        self.assertEqual(result['by_role']['negative_control']['correct'], 90)
        self.assertEqual(result['samples'][1]['mismatches'][0]['square'], 'a0')
        self.assertEqual(result['validation_samples'], 1)

    def test_changed_image_or_escaping_path_is_rejected(self):
        from live_evaluation.calibration import audit_profile
        for sample in ({**self.sample, 'image_sha256': '0' * 64},
                       {**self.sample, 'image': '../board.png'}):
            self.write_manifest([sample])
            with self.assertRaises(ValueError):
                audit_profile(self.root)


if __name__ == '__main__':
    unittest.main()
