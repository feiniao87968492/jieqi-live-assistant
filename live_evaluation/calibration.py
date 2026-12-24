"""Audit explicit, local, labelled screen samples without operating the desktop."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

from PIL import Image

from .geometry import BoardGeometry
from .vision import LABELS, PieceTemplateBank


def audit_profile(directory: Path) -> dict:
    directory = Path(directory).resolve()
    manifest = json.loads((directory / 'samples.json').read_text(encoding='utf-8'))
    if manifest.get('schema') != 'jieqi-live-calibration-v1':
        raise ValueError('Unsupported calibration sample schema')
    samples = manifest.get('samples')
    if not isinstance(samples, list) or not samples:
        raise ValueError('Calibration audit needs at least one labelled sample')
    bank = PieceTemplateBank(directory / 'pieces')
    report = {'schema': 'jieqi-live-calibration-audit-v1', 'scope': 'labelled_screen_samples_only',
              'profile': str(directory), 'available_labels': sorted(bank.labels),
              'missing_labels': sorted(LABELS - bank.labels), 'validation_samples': 0,
              'squares': 0, 'correct': 0, 'incorrect': 0, 'unknown': 0,
              'by_role': {}, 'by_class': {}, 'samples': []}
    for sample in samples:
        role = sample.get('role')
        if role not in {'template_fit', 'validation', 'negative_control'}:
            raise ValueError('Sample role must identify template fit, validation, or a negative control')
        expected = sample.get('board')
        allowed = LABELS | {'?'} if role == 'negative_control' else LABELS
        if not isinstance(expected, str) or len(expected) != 90 or set(expected) - allowed:
            raise ValueError('Sample must label all 90 squares')
        path = (directory / sample['image']).resolve()
        try:
            path.relative_to(directory)
        except ValueError as error:
            raise ValueError('Sample image path escapes the profile directory') from error
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != sample.get('image_sha256'):
            raise ValueError(f'Sample image hash mismatch: {sample["image"]}')
        geometry = BoardGeometry.from_dict(sample['geometry'])
        with Image.open(io.BytesIO(data)) as image:
            labels, confidence = bank.observe(image.convert('RGB'), geometry)
        counts = {'squares': 90, 'correct': 0, 'incorrect': 0, 'unknown': 0}
        mismatches = []
        for index, (actual, wanted) in enumerate(zip(labels, expected)):
            status = 'correct' if actual == wanted else ('unknown' if actual == '?' else 'incorrect')
            counts[status] += 1
            class_counts = report['by_class'].setdefault(wanted,
                {'squares': 0, 'correct': 0, 'incorrect': 0, 'unknown': 0})
            class_counts['squares'] += 1
            class_counts[status] += 1
            if actual != wanted:
                mismatches.append({'square': f'{chr(97 + index % 9)}{index // 9}',
                    'expected': wanted, 'actual': actual, 'confidence': confidence[index]})
        group = report['by_role'].setdefault(role, dict.fromkeys(counts, 0))
        for key, value in counts.items():
            report[key] += value
            group[key] += value
        report['validation_samples'] += int(role == 'validation')
        report['samples'].append({'image': sample['image'], 'image_sha256': sample['image_sha256'],
            'role': role, **counts, 'mismatches': mismatches})
    return report
