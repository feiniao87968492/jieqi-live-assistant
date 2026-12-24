"""Conservative platform indicators, board orientation and square recognition.

Bundled crops cover preparation, avatar borders and visible king glyphs.
General piece templates come from labelled local theme/scale samples.
"""

from __future__ import annotations

import hashlib
import math
import threading
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .geometry import BoardGeometry


ASSETS = Path(__file__).resolve().parent / "assets"
LABELS = frozenset(".XxRNBAKCPrnbakcp")


def _arrays():
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Install opencv-python and numpy for screenshot recognition") from exc
    return cv2, np


class ReadyDetector:
    def __init__(self, template_path: str | Path | None = None):
        self.template_path = Path(template_path) if template_path is not None else ASSETS / "ready_panel.png"
        # This is relative to the redacted bundled panel, not to the screen.
        # Unknown custom templates must never inherit this button location.
        self._start_anchor = (263, 399) if template_path is None else None
        try:
            with Image.open(self.template_path) as source:
                self.template = source.convert("RGB")
        except OSError as exc:
            raise ValueError(f"Cannot load preparation template: {self.template_path}") from exc

    def detect(self, image: Image.Image) -> float:
        """Return best scale-aware correlation; a blank image has zero confidence."""
        return self._match(image)[0]

    def start_point(self, image: Image.Image) -> tuple[int, int] | None:
        """Locate the bundled preparation button; never start a game itself."""
        if self._start_anchor is None:
            return None
        confidence, location, scale = self._match(image)
        if confidence < 0.90 or location is None:
            return None
        return round(location[0] + self._start_anchor[0] * scale), round(location[1] + self._start_anchor[1] * scale)

    def _match(self, image: Image.Image) -> tuple[float, tuple[int, int] | None, float]:
        cv2, np = _arrays()
        gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
        if gray.size == 0 or float(gray.std()) < 2.0:
            return 0.0, None, 1.0
        base = self.template
        # Windows client scaling is not limited to the display's preset DPI
        # levels. Search densely on a thumbnail, then verify the best region at
        # full resolution so button coordinates still refer to actual pixels.
        factor = min(1.0, 400.0 / max(image.size))
        small = cv2.resize(gray, (round(image.width * factor), round(image.height * factor)),
                           interpolation=cv2.INTER_AREA)
        base_gray = cv2.cvtColor(np.asarray(base), cv2.COLOR_RGB2GRAY)
        coarse_best, coarse_location, coarse_scale = 0.0, None, 1.0
        for scale in np.linspace(0.4, 2.0, 161):
            width, height = round(base.width * scale * factor), round(base.height * scale * factor)
            if width < 8 or height < 8 or width > small.shape[1] or height > small.shape[0]:
                continue
            template = cv2.resize(base_gray, (width, height), interpolation=cv2.INTER_AREA)
            correlation = cv2.matchTemplate(small, template, cv2.TM_CCOEFF_NORMED)
            _, maximum, _, maximum_location = cv2.minMaxLoc(correlation)
            if np.isfinite(maximum) and maximum > coarse_best:
                coarse_best, coarse_location, coarse_scale = float(maximum), maximum_location, float(scale)
        if coarse_location is None:
            return 0.0, None, 1.0
        margin = int(6 / factor + max(base.size) * 0.025)
        left = max(0, round(coarse_location[0] / factor) - margin)
        top = max(0, round(coarse_location[1] / factor) - margin)
        right = min(image.width, round(coarse_location[0] / factor + base.width * (coarse_scale + .025)) + margin)
        bottom = min(image.height, round(coarse_location[1] / factor + base.height * (coarse_scale + .025)) + margin)
        region = gray[top:bottom, left:right]
        best, location, matched_scale = 0.0, None, 1.0
        for scale in np.linspace(max(.4, coarse_scale - .02), min(2.0, coarse_scale + .02), 41):
            width, height = round(base.width * scale), round(base.height * scale)
            if width > region.shape[1] or height > region.shape[0]:
                continue
            scaled = base.resize((width, height), Image.Resampling.BILINEAR)
            template = cv2.cvtColor(np.asarray(scaled), cv2.COLOR_RGB2GRAY)
            correlation = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
            _, maximum, _, point = cv2.minMaxLoc(correlation)
            if np.isfinite(maximum) and maximum > best:
                best = float(maximum)
                location = (left + point[0], top + point[1])
                matched_scale = float(scale)
        return min(1.0, max(0.0, best)), location, matched_scale


@dataclass(frozen=True)
class ViewerDetection:
    viewer: str | None
    confidence: float
    source: str
    evidence: dict


class ViewerDetector:
    """Read paired platform avatar borders, or explicitly calibrated markers."""

    _reference_size = (816, 1516)
    _avatar_boxes = ((23, 90, 135, 202), (683, 1384, 795, 1496))
    _border_strips = ((10, 2, 102, 6), (10, 106, 102, 110),
                      (2, 10, 6, 102), (106, 10, 110, 102))

    def __init__(self, markers=(), *, threshold: float = 0.90):
        if not 0 < threshold <= 1:
            raise ValueError("viewer threshold must be in (0, 1]")
        self.threshold = float(threshold)
        self.markers = tuple(self._validate_marker(marker) for marker in markers)

    @staticmethod
    def _validate_marker(marker: dict) -> dict:
        if (not isinstance(marker, dict) or not isinstance(marker.get('viewer'),str)
                or marker.get("viewer") not in {"w", "b"}):
            raise ValueError("viewer marker must identify w or b")
        box = marker.get("box")
        rgb = marker.get("rgb")
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or any(type(value) is not int for value in box)
                or box[0] < 0 or box[1] < 0 or box[2] <= box[0] or box[3] <= box[1]):
            raise ValueError("viewer marker box must be positive client-area coordinates")
        if (not isinstance(rgb, (list, tuple)) or len(rgb) != 3
                or any(type(value) is not int or not 0 <= value <= 255 for value in rgb)):
            raise ValueError("viewer marker rgb must contain three byte values")
        tolerance = marker.get("tolerance", 8)
        if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or not 0 < tolerance <= 255:
            raise ValueError("viewer marker tolerance must be in (0, 255]")
        source = marker.get("source", "calibrated_platform_marker")
        if not isinstance(source, str) or not source:
            raise ValueError("viewer marker source must be a nonempty string")
        return {"viewer": marker["viewer"], "box": list(box), "rgb": list(rgb),
                "tolerance": float(tolerance), "source": source}

    def detect(self, image: Image.Image) -> ViewerDetection:
        if not self.markers:
            return self._detect_avatar_borders(image)
        _, np = _arrays()
        matches = []
        for marker in self.markers:
            left, top, right, bottom = marker["box"]
            if right > image.width or bottom > image.height:
                continue
            pixels = np.asarray(image.convert("RGB").crop((left, top, right, bottom)), dtype=np.float32)
            within = np.max(np.abs(pixels - np.asarray(marker["rgb"])), axis=2) <= marker["tolerance"]
            confidence = float(within.mean())
            if confidence >= self.threshold:
                matches.append((marker, confidence))
        sides = {marker["viewer"] for marker, _confidence in matches}
        if len(sides) > 1:
            return ViewerDetection(None, max(confidence for _marker, confidence in matches),
                                   "ambiguous", {"matched_sides": sorted(sides)})
        if not matches:
            return ViewerDetection(None, 0.0, "none", {})
        marker, confidence = max(matches, key=lambda item: item[1])
        return ViewerDetection(marker["viewer"], confidence, marker["source"],
                               {"box": marker["box"], "rgb": marker["rgb"]})

    def _detect_avatar_borders(self, image: Image.Image) -> ViewerDetection:
        width, height = self._reference_size
        if image.width < 300 or abs(image.width / image.height - width / height) > .02:
            return ViewerDetection(None, 0.0, "none", {})
        _, np = _arrays()
        # Fixed platform UI regions at the captured client scale; no board,
        # avatar interior, nickname, clock value or move order enters this test.
        normalized = image.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)
        templates = {}
        for side, name in (("w", "red"), ("b", "black")):
            with Image.open(ASSETS / f"avatar-border-{name}.png") as source:
                template = np.asarray(source.convert("RGBA"), dtype=np.float32)
            templates[side] = (template[:, :, :3], template[:, :, 3] > 0)
        detected, confidences = [], []
        for box in self._avatar_boxes:
            pixels = np.asarray(normalized.crop(box), dtype=np.float32)
            scores = sorted(((side, max(0.0, 1.0 - float(np.abs(pixels - rgb)[mask].mean()) / 120.0))
                             for side, (rgb, mask) in templates.items()), key=lambda row: row[1], reverse=True)
            (side, score), (_, second) = scores
            if score < self.threshold or score-second < .10:
                return ViewerDetection(None, 0.0, "none", {})
            detected.append(side);confidences.append(score)
        if detected[0] == detected[1]:
            return ViewerDetection(None, min(confidences), "ambiguous", {"matched_sides": detected})
        def scaled(box):
            return [round(box[0]*image.width/width), round(box[1]*image.height/height),
                    round(box[2]*image.width/width), round(box[3]*image.height/height)]
        regions = []
        for left, top, _right, _bottom in self._avatar_boxes:
            regions.extend(scaled((left+x1, top+y1, left+x2, top+y2))
                           for x1,y1,x2,y2 in self._border_strips)
        return ViewerDetection(detected[1], min(confidences), "tiantian_avatar_borders",
            {"box": scaled(self._avatar_boxes[1]), "opponent_box": scaled(self._avatar_boxes[0]),
             "opponent_viewer": detected[0], "regions": regions,
             "coordinate_space": "client_physical_pixels"})


@dataclass(frozen=True)
class BoardOrientationDetection:
    red_bottom: bool | None
    confidence: float
    evidence: dict


class BoardOrientationDetector:
    """Read both visible kings, including moves inside their palaces."""

    def detect(self, image: Image.Image, geometry: BoardGeometry) -> BoardOrientationDetection:
        home=self._detect_kings(image,geometry,palaces=False)
        return home if home.red_bottom is not None else self._detect_kings(image,geometry,palaces=True)

    def _detect_kings(self, image, geometry, *, palaces):
        cv2, np = _arrays()
        pixels = cv2.cvtColor(np.asarray(image.convert('RGB')),cv2.COLOR_RGB2GRAY)
        spacing = min(geometry.file_spacing,geometry.rank_spacing)
        radius = round(spacing*.60)
        center_x = (geometry.left+geometry.right)/2
        labels, confidences, boxes = [], [], []
        for upper,center_y in ((True,geometry.top),(False,geometry.bottom)):
            left,top=max(0,round(center_x-radius)),max(0,round(center_y-radius))
            right,bottom=min(image.width,round(center_x+radius)),min(image.height,round(center_y+radius))
            if palaces:
                left=max(0,round(geometry.left+3*geometry.file_spacing-radius))
                right=min(image.width,round(geometry.left+5*geometry.file_spacing+radius))
                if upper:bottom=min(image.height,round(geometry.top+2*geometry.rank_spacing+radius))
                else:top=max(0,round(geometry.bottom-2*geometry.rank_spacing-radius))
            region=pixels[top:bottom,left:right]
            if region.size==0 or float(region.std())<2:
                return BoardOrientationDetection(None,0.0,{})
            scores=[]
            for label,name in (('K','red'),('k','black')):
                with Image.open(ASSETS/f'king-{name}-glyph.png') as source:
                    template=source.convert('L')
                best,box=0.0,None
                for factor in (.85,.90,.95,1.0,1.05,1.10,1.15):
                    size=max(8,round(48*spacing/86.8125*factor))
                    if size>region.shape[0] or size>region.shape[1]:continue
                    scaled=np.asarray(template.resize((size,size),Image.Resampling.BILINEAR))
                    _,score,_,point=cv2.minMaxLoc(cv2.matchTemplate(region,scaled,cv2.TM_CCOEFF_NORMED))
                    if math.isfinite(score) and score>best:
                        best=float(score);box=[left+point[0],top+point[1],left+point[0]+size,top+point[1]+size]
                scores.append((label,best,box))
            scores.sort(key=lambda value:value[1],reverse=True)
            label,score,box=scores[0]
            if score<.90 or score-scores[1][1]<.08:
                return BoardOrientationDetection(None,0.0,{})
            labels.append(label);confidences.append(score);boxes.append(box)
        if labels not in (['k','K'],['K','k']):
            return BoardOrientationDetection(None,0.0,{})
        return BoardOrientationDetection(labels==['k','K'],min(confidences),
            {'source':'visible_palace_king_glyphs' if palaces else 'visible_home_king_glyphs',
             'labels':labels,'boxes':boxes})


class PieceTemplateBank:
    """Small explicit labelled sample bank; no unobserved identity inference."""

    def __init__(self, directory: str | Path | None = None, *, threshold: float = 0.90):
        self.directory = Path(directory) if directory is not None else None
        if not 0 < threshold <= 1:
            raise ValueError("template threshold must be in (0, 1]")
        self.threshold = float(threshold)
        self._templates: list[tuple[str, Image.Image]] = []
        self._lock = threading.RLock()
        if self.directory is not None and self.directory.is_dir():
            for path in sorted(self.directory.glob("*.png")):
                try:
                    label = chr(int(path.stem.split("-", 1)[0]))
                    if label not in LABELS:
                        continue
                    with Image.open(path) as source:
                        self._templates.append((label, source.convert("RGB")))
                except (OSError, ValueError, OverflowError):
                    continue

    def add(self, label: str, image: Image.Image) -> None:
        if label not in LABELS or len(label) != 1:
            raise ValueError("piece label must be one of . X x RNBAKCP rnbakcp")
        sample = image.convert("RGB").copy()
        if min(sample.size) < 4:
            raise ValueError("a piece template must contain at least 4×4 pixels")
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(sample.tobytes()).hexdigest()[:16]
            sample.save(self.directory / f"{ord(label):03d}-{digest}.png")
        with self._lock:
            self._templates.append((label, sample))

    @property
    def labels(self) -> frozenset[str]:
        with self._lock:
            return frozenset(label for label, _sample in self._templates)

    def classify(self, image: Image.Image) -> tuple[str, float]:
        with self._lock:
            templates = tuple(self._templates)
        return self._classify(image, templates)

    def _classify(self, image: Image.Image, templates) -> tuple[str, float]:
        if not templates or min(image.size) < 4:
            return "?", 0.0
        _, np = _arrays()

        def normalized(source):
            return np.asarray(source.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

        patch = normalized(image)
        scores: dict[str, float] = {}
        for label, sample in templates:
            distance = float(np.sqrt(np.mean((patch - normalized(sample)) ** 2)))
            score = max(0.0, 1.0 - distance / 0.28)
            scores[label] = max(scores.get(label, 0.0), score)
        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        label, confidence = ordered[0]
        if confidence < self.threshold or len(ordered) > 1 and confidence - ordered[1][1] < 0.025:
            return "?", 0.0
        return label, confidence

    @staticmethod
    def crop_square(image: Image.Image, geometry: BoardGeometry, square: str) -> Image.Image:
        x, y = geometry.point(square)
        radius = max(2, round(min(geometry.file_spacing, geometry.rank_spacing) * 0.44))
        bounds = x - radius, y - radius, x + radius, y + radius
        if bounds[0] < 0 or bounds[1] < 0 or bounds[2] > image.width or bounds[3] > image.height:
            raise ValueError("square crop extends outside the captured client image")
        return image.crop(bounds).convert("RGB")

    def observe(self, image: Image.Image, geometry: BoardGeometry) -> tuple[tuple[str, ...], tuple[float, ...]]:
        # UI may add a labelled sample while a capture worker reads the bank.
        # One frame must use one immutable snapshot of the template inventory.
        with self._lock:
            templates = tuple(self._templates)
        labels: list[str] = []
        confidences: list[float] = []
        for rank in range(10):
            for file_index in range(9):
                square = f"{chr(ord('a') + file_index)}{rank}"
                try:
                    label, confidence = self._classify(self.crop_square(image, geometry, square), templates)
                except ValueError:
                    label, confidence = "?", 0.0
                labels.append(label)
                confidences.append(confidence)
        return tuple(labels), tuple(confidences)


def crop_square(image: Image.Image, geometry: BoardGeometry, square: str) -> Image.Image:
    return PieceTemplateBank.crop_square(image, geometry, square)
