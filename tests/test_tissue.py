import numpy as np
import pytest
from PIL import Image

from tissueselect.data.slide import open_slide
from tissueselect.data.tissue import (
    TissueMaskSettings,
    compute_tissue_mask,
    rgb_to_od,
    saturation,
    tissue_mask_from_rgb,
)

GLASS = (245, 245, 242)
GREY_GLASS = (205, 205, 203)  # dimmer background, water or a coverslip edge
STAINS = {  # stain colour and the method meant for it
    "he_pink": ((220, 140, 190), "saturation"),
    "ihc_brown": ((160, 110, 70), "saturation"),
    "gomori_grey": ((110, 110, 115), "od"),
}


def section(colour, size=200):
    """Glass with one 100x100 tissue square and a 2x2 speck of dust."""
    rgb = np.full((size, size, 3), GLASS, dtype=np.uint8)
    rgb[50:150, 50:150] = colour
    rgb[180:182, 10:12] = (60, 60, 60)
    return rgb


def test_od_is_zero_on_glass_and_positive_on_stain():
    od = rgb_to_od(section(STAINS["he_pink"][0])).mean(axis=2)
    assert od[0, 0] == pytest.approx(0.0, abs=1e-3)
    assert od[100, 100] > 0.2


def test_saturation_is_low_on_grey_and_high_on_stain():
    s = saturation(section(STAINS["he_pink"][0]))
    assert s[0, 0] < 5 and s[180, 10] == 0
    assert s[100, 100] > 60


@pytest.mark.parametrize("stain", STAINS)
def test_mask_finds_tissue_for_each_stain(stain):
    colour, method = STAINS[stain]
    mask = tissue_mask_from_rgb(section(colour), method, min_object_px=20, radius_px=2, blur_px=3)
    assert mask[60:140, 60:140].all()
    assert not mask[:40].any()
    assert not mask[180:182, 10:12].any(), "dust speck should be removed"


def test_saturation_ignores_grey_artefacts_that_od_keeps():
    """Grey glass, an air bubble rim and black pen next to pink tissue."""
    rgb = np.full((200, 300, 3), GLASS, dtype=np.uint8)
    rgb[:, 200:] = GREY_GLASS
    rgb[60:140, 30:110] = STAINS["he_pink"][0]
    rgb[150:190, 120:190] = (40, 40, 45)  # marker
    yy, xx = np.ogrid[:200, :300]
    ring = np.abs(np.hypot(yy - 100, xx - 250) - 30) < 3
    rgb[ring] = (150, 150, 150)  # bubble rim

    sat = tissue_mask_from_rgb(rgb, "saturation", min_object_px=20, radius_px=2, blur_px=3)
    assert sat[70:130, 40:100].all()
    assert sat[:, 120:].sum() == 0

    od = tissue_mask_from_rgb(rgb, "od", min_object_px=20, radius_px=2)
    assert od[:, 120:].sum() > 1000, "OD counts grey glass, pen and bubbles as tissue"


def test_small_holes_are_filled_large_ones_kept():
    rgb = np.full((200, 200, 3), GLASS, dtype=np.uint8)
    rgb[20:180, 20:180] = STAINS["he_pink"][0]
    rgb[40:50, 40:50] = GLASS  # fat lobule
    rgb[90:160, 90:160] = GLASS  # big lumen
    mask = tissue_mask_from_rgb(rgb, min_object_px=20, radius_px=1, max_hole_px=500, blur_px=1)
    assert mask[40:50, 40:50].all()
    assert not mask[100:150, 100:150].any()


def test_blank_glass_gives_empty_mask():
    rgb = np.full((50, 50, 3), GLASS, dtype=np.uint8)
    assert not tissue_mask_from_rgb(rgb).any()
    assert not tissue_mask_from_rgb(rgb, "od").any()


def test_unknown_method_or_threshold_is_an_error():
    with pytest.raises(ValueError, match="Unknown method"):
        tissue_mask_from_rgb(section(GLASS), "magic")
    with pytest.raises(ValueError, match="Unknown threshold"):
        tissue_mask_from_rgb(section(GLASS), "od", threshold="magic")


def test_compute_on_slide_and_coverage(tmp_path):
    path = tmp_path / "roi.png"
    Image.fromarray(section(STAINS["he_pink"][0], size=400)).save(path)
    slide = open_slide(path, mpp=1.0)

    tissue = compute_tissue_mask(slide, TissueMaskSettings(mask_mpp=2.0, min_object_um2=100, blur_um=6))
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


def crop_without_glass():
    """BCSS-style ROI cut from inside the tissue: pale stroma (left) next to dense tumour (right)."""
    rng = np.random.default_rng(0)
    rgb = np.empty((200, 200, 3), dtype=np.uint8)
    rgb[:, :120] = np.clip(np.array([195, 160, 190]) + rng.integers(-15, 15, (200, 120, 1)), 0, 255)
    rgb[:, 120:] = np.clip(np.array([120, 60, 130]) + rng.integers(-40, 40, (200, 80, 1)), 0, 255)
    return rgb


@pytest.mark.parametrize("method", ["saturation", "od"])
def test_crop_without_glass_is_all_tissue(method):
    """The automatic cut-off would land inside the tissue; the caps keep the pale stroma."""
    mask = tissue_mask_from_rgb(crop_without_glass(), method, min_object_px=20, radius_px=2, blur_px=3)
    assert mask.mean() > 0.95


def test_od_cap_is_what_saves_the_crop():
    rgb = crop_without_glass()
    assert tissue_mask_from_rgb(rgb, "od", min_object_px=20, radius_px=2, max_od_threshold=None).mean() < 0.6


def test_background_touching_the_edge_is_never_filled():
    rgb = np.full((100, 100, 3), GLASS, dtype=np.uint8)
    rgb[30:70, 30:70] = STAINS["he_pink"][0]
    mask = tissue_mask_from_rgb(rgb, min_object_px=20, radius_px=1, max_hole_px=10**6, blur_px=1)
    assert mask.mean() == pytest.approx(0.16, abs=0.01)
