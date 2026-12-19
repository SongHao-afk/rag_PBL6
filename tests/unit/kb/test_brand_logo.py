import tempfile
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")
from PIL import Image  # noqa: E402

from upig.kb.brand.logo import LogoMatcher  # noqa: E402


def textured_logo(seed=7, size=(220, 120)):
    rng = np.random.default_rng(seed)
    img = np.full((size[1], size[0], 3), 255, np.uint8)
    for _ in range(40):
        x, y = int(rng.integers(0, size[0] - 20)), int(rng.integers(0, size[1] - 20))
        w, h = int(rng.integers(8, 40)), int(rng.integers(8, 40))
        color = tuple(int(c) for c in rng.integers(0, 200, 3))
        cv2.rectangle(img, (x, y), (x + w, y + h), color, -1 if rng.random() < 0.5 else 2)
    cv2.putText(img, "BRND", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (10, 10, 10), 4)
    return img


@pytest.fixture
def logo_dir():
    d = Path(tempfile.mkdtemp(prefix="upig-logos-"))
    Image.fromarray(textured_logo()).save(d / "brnd__0.png")
    return d


def test_no_logos_means_unavailable():
    m = LogoMatcher(Path(tempfile.mkdtemp(prefix="upig-nologos-")))
    assert not m.available
    assert m.match_regions("missing.png", [{"region_id": "r", "bbox_xyxy_original": [0, 0, 10, 10]}]) == []


def test_logo_found_in_region_and_not_elsewhere(logo_dir):
    page = np.full((600, 900, 3), 245, np.uint8)
    page[400:520, 600:820] = textured_logo()
    shot = logo_dir.parent / f"{logo_dir.name}_shot.png"
    Image.fromarray(page).save(shot)
    m = LogoMatcher(logo_dir)
    assert m.available
    hits = m.match_regions(shot, [{"region_id": "logo_region", "bbox_xyxy_original": [590, 390, 830, 530]},
                                  {"region_id": "blank_region", "bbox_xyxy_original": [20, 20, 300, 200]}])
    assert [h.region_id for h in hits] == ["logo_region"]
    assert hits[0].brand_id == "brnd" and hits[0].inliers >= 10


def test_different_logo_is_not_matched(logo_dir):
    other = Image.fromarray(textured_logo(seed=99))
    assert LogoMatcher(logo_dir).match_image(other) == []
