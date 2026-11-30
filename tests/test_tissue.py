import numpy as np
import pytest
from PIL import Image

from tissueselect.data.slide import open_slide
from tissueselect.data.tissue import (
    TissueMaskSettings,
    compute_tissue_mask,
    rgb_to_od,
    tissue_mask_from_rgb,
)

GLASS = (245, 245, 242)
STAINS = {
    "he_pink": (220, 140, 190),
    "gomori_grey": (110, 110, 115),
    "ihc_brown": (160, 110, 70),
}


def section(colour, size=200):
    """Glass with one 100x100 tissue square and a 2x2 speck of dust."""
    rgb = np.full((size, size, 3), GLASS, dtype=np.uint8)
    rgb[50:150, 50:150] = colour
    rgb[180:182, 10:12] = (60, 60, 60)
    return rgb


def test_od_is_zero_on_glass_and_positive_on_stain():
    od = rgb_to_od(section(STAINS["he_pink"])).mean(axis=2)
    assert od[0, 0] == pytest.approx(0.0, abs=1e-3)
    assert od[100, 100] > 0.2


@pytest.mark.parametrize("stain", STAINS)
def test_mask_finds_tissue_for_any_stain(stain):
    mask = tissue_mask_from_rgb(section(STAINS[stain]), min_object_px=20, radius_px=2)
    assert mask[60:140, 60:140].all()
    assert not mask[:40].any()
    assert not mask[180:182, 10:12].any(), "dust speck should be removed"


def test_blank_glass_gives_empty_mask():
    rgb = np.full((50, 50, 3), GLASS, dtype=np.uint8)
    assert not tissue_mask_from_rgb(rgb).any()


def test_unknown_threshold_is_an_error():
    with pytest.raises(ValueError, match="Unknown threshold"):
        tissue_mask_from_rgb(section(GLASS), threshold="magic")


def test_compute_on_slide_and_coverage(tmp_path):
    path = tmp_path / "roi.png"
    Image.fromarray(section(STAINS["gomori_grey"], size=400)).save(path)
    slide = open_slide(path, mpp=1.0)

    tissue = compute_tissue_mask(slide, TissueMaskSettings(mask_mpp=2.0, min_object_um2=100))
    assert tissue.mask.shape == (200, 200)
    assert tissue.scale == (2.0, 2.0)
    # The tissue square covers level-0 pixels 50..150.
    assert tissue.coverage(60, 60, 80, 80) == pytest.approx(1.0)
    assert tissue.coverage(200, 200, 100, 100) == 0.0
    assert tissue.coverage(0, 0, 100, 100) == pytest.approx(0.25, abs=0.05)


def test_mpp_is_required(tmp_path):
    path = tmp_path / "roi.png"
    Image.fromarray(section(GLASS)).save(path)
    with pytest.raises(ValueError, match="mpp"):
        compute_tissue_mask(open_slide(path))


def test_crop_without_glass_is_all_tissue():
    """BCSS-style ROI cut from inside the tissue: no glass, pale stroma next to dense tumour.

    The automatic threshold would land inside the tissue; the OD cap keeps the stroma.
    """
    rng = np.random.default_rng(0)
    rgb = np.empty((200, 200, 3), dtype=np.uint8)
    # Stroma at OD ~0.2 (like faded BCSS scans) on the left, tumour at OD ~0.6 on the right.
    rgb[:, :120] = np.clip(np.array([195, 160, 190]) + rng.integers(-15, 15, (200, 120, 1)), 0, 255)
    rgb[:, 120:] = np.clip(np.array([120, 60, 130]) + rng.integers(-40, 40, (200, 80, 1)), 0, 255)
    assert tissue_mask_from_rgb(rgb, min_object_px=20, radius_px=2).mean() > 0.95
    assert tissue_mask_from_rgb(rgb, min_object_px=20, radius_px=2, max_od_threshold=None).mean() < 0.6
