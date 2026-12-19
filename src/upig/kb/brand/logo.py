"""Optional visual logo verification for Grad-CAM regions (OpenCV ORB + RANSAC homography).

Used only to *verify* that a high-attribution screenshot region contains a known brand logo
before any "brand-related visual indicator" claim is made. Logos are trademarks: cached files
under ``{data_dir}/brand/logos/`` are for local verification only and are downloaded only on
explicit opt-in (``scripts/build_brand_kb.py --download-logos``).

Thresholds are deliberately conservative (few false logo claims, many misses). ORB works best
on textured logos; flat single-colour marks often produce too few keypoints and are simply not
matched. File naming: ``<brand_id>__<n>.png``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


@dataclass
class LogoMatch:
    region_id: str
    brand_id: str
    logo_file: str
    good_matches: int
    inliers: int
    inlier_ratio: float
    score: float


class LogoMatcher:
    def __init__(self, logo_dir: str | Path, *, min_good: int = 12, min_inliers: int = 10,
                 min_inlier_ratio: float = 0.4, ratio_test: float = 0.75, n_features: int = 1500):
        self.logo_dir = Path(logo_dir)
        self.min_good = min_good
        self.min_inliers = min_inliers
        self.min_inlier_ratio = min_inlier_ratio
        self.ratio_test = ratio_test
        self.n_features = n_features
        self._templates: list[tuple[str, str, object, object]] | None = None
        try:
            import cv2  # noqa: F401
            self._cv2_ok = True
        except ImportError:
            self._cv2_ok = False

    @property
    def available(self) -> bool:
        return self._cv2_ok and bool(self._load())

    def _orb(self):
        import cv2
        return cv2.ORB_create(nfeatures=self.n_features)

    @staticmethod
    def _gray(image):
        import cv2
        import numpy as np
        from PIL import Image

        if isinstance(image, (str, Path)):
            with Image.open(image) as im:
                im = im.convert("RGBA")
                bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
                im = Image.alpha_composite(bg, im).convert("RGB")
                arr = np.asarray(im)
        else:
            arr = np.asarray(image.convert("RGB"))
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape[:2]
        if max(h, w) < 160:  # upscale tiny crops/logos so ORB finds keypoints
            scale = 160 / max(h, w)
            gray = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_CUBIC)
        return gray

    def _load(self):
        if self._templates is not None:
            return self._templates
        self._templates = []
        if not self._cv2_ok or not self.logo_dir.is_dir():
            return self._templates
        orb = self._orb()
        for path in sorted(self.logo_dir.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTS or "__" not in path.stem:
                continue
            brand_id = path.stem.split("__", 1)[0]
            try:
                kp, des = orb.detectAndCompute(self._gray(path), None)
            except Exception as exc:  # unreadable file
                log.warning("Skipping logo %s (%s)", path.name, type(exc).__name__)
                continue
            if des is not None and len(kp) >= self.min_good:
                self._templates.append((brand_id, path.name, kp, des))
        return self._templates

    def match_image(self, image, region_id: str = "image") -> list[LogoMatch]:
        import cv2
        import numpy as np

        templates = self._load()
        if not templates:
            return []
        orb = self._orb()
        gray = self._gray(image)
        kp2, des2 = orb.detectAndCompute(gray, None)
        if des2 is None or len(kp2) < self.min_good:
            return []
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        results: list[LogoMatch] = []
        for brand_id, name, kp1, des1 in templates:
            pairs = matcher.knnMatch(des1, des2, k=2)
            good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < self.ratio_test * p[1].distance]
            if len(good) < self.min_good:
                continue
            src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
            _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
            if mask is None:
                continue
            inliers = int(mask.sum())
            ratio = inliers / max(len(good), 1)
            if inliers >= self.min_inliers and ratio >= self.min_inlier_ratio:
                results.append(LogoMatch(region_id=region_id, brand_id=brand_id, logo_file=name,
                                         good_matches=len(good), inliers=inliers,
                                         inlier_ratio=round(ratio, 3), score=round(min(1.0, inliers / 30), 3)))
        best: dict[str, LogoMatch] = {}
        for m in results:
            if m.brand_id not in best or m.inliers > best[m.brand_id].inliers:
                best[m.brand_id] = m
        return sorted(best.values(), key=lambda m: m.inliers, reverse=True)

    def match_regions(self, screenshot_path: str | Path, regions: list[dict]) -> list[LogoMatch]:
        """regions: [{"region_id": str, "bbox_xyxy_original": [x0, y0, x1, y1]}] in original pixels."""
        from PIL import Image

        if not self.available or not screenshot_path or not Path(screenshot_path).is_file():
            return []
        out: list[LogoMatch] = []
        with Image.open(screenshot_path) as im:
            im = im.convert("RGB")
            W, H = im.size
            for region in regions or []:
                try:
                    x0, y0, x1, y1 = (int(round(float(v))) for v in region["bbox_xyxy_original"])
                except (KeyError, TypeError, ValueError):
                    continue
                # pad the region a little: Grad-CAM cells are coarse
                pad_x, pad_y = int(0.15 * (x1 - x0)) + 4, int(0.15 * (y1 - y0)) + 4
                box = (max(0, x0 - pad_x), max(0, y0 - pad_y), min(W, x1 + pad_x), min(H, y1 + pad_y))
                if box[2] - box[0] < 16 or box[3] - box[1] < 16:
                    continue
                out += self.match_image(im.crop(box), str(region.get("region_id", "region")))
        return out
