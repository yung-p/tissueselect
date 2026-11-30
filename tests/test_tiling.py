import numpy as np
import pytest
from PIL import Image

from tissueselect.data.io import read_json
from tissueselect.data.layout import RunLayout
from tissueselect.data.manifest import SlideRecord
from tissueselect.data.slide import open_slide
from tissueselect.data.tiling import TileSettings, focus_score, tile_grid, tile_manifest, tile_slide
from tissueselect.data.tissue import TissueMaskSettings

MASK = TissueMaskSettings(mask_mpp=2.0, min_object_um2=100, smooth_radius_um=4)
SETTINGS = TileSettings(tile_mpp=0.5, tile_size=50, min_tissue=0.7, min_focus=10.0)


def make_roi(path, textured=True):
    """800x800 px at 0.25 µm/px: glass, with textured pink tissue in the box 200..600."""
    rng = np.random.default_rng(0)
    rgb = np.full((800, 800, 3), 245, dtype=np.uint8)
    tissue = np.array([200, 120, 170]) + (rng.integers(-40, 40, (400, 400, 1)) if textured else 0)
    rgb[200:600, 200:600] = tissue.clip(0, 255)
    Image.fromarray(rgb).save(path)
    return path


def test_grid_in_level0_pixels(tmp_path):
    slide = open_slide(make_roi(tmp_path / "roi.png"), mpp=0.25)
    box, grid = tile_grid(slide, SETTINGS)
    assert box == 100  # 50 px at 0.5 µm/px is 100 px at 0.25 µm/px
    assert len(grid) == 8 * 8
    assert grid[:2] == [(0, 0), (100, 0)]

    _, overlapping = tile_grid(slide, TileSettings(tile_mpp=0.5, tile_size=50, overlap=0.5))
    assert len(overlapping) == 15 * 15


def test_refuses_to_upsample(tmp_path):
    slide = open_slide(make_roi(tmp_path / "roi.png"), mpp=1.0)
    with pytest.raises(ValueError, match="too coarse"):
        tile_grid(slide, SETTINGS)


def test_tile_slide_keeps_tissue_tiles(tmp_path):
    slide = open_slide(make_roi(tmp_path / "roi.png"), mpp=0.25)
    paths = RunLayout.create(tmp_path / "run").slide("roi")

    tiles = tile_slide(slide, paths, SETTINGS, MASK)

    # The tissue box 200..600 holds exactly 4x4 grid cells.
    assert len(tiles) == 16
    assert set(tiles["x"]) == {200, 300, 400, 500}
    assert (tiles["tissue_coverage"] >= 0.7).all()
    with Image.open(paths.tiles_dir("raw") / tiles["filename"][0]) as first:
        assert first.size == (50, 50)
    for name in ["thumbnail.png", "tissue_mask.png", "tiles.png"]:
        assert (paths.qc_dir / name).exists()


def test_focus_filter_drops_flat_tiles(tmp_path):
    slide = open_slide(make_roi(tmp_path / "roi.png", textured=False), mpp=0.25)
    paths = RunLayout.create(tmp_path / "run").slide("roi")
    assert len(tile_slide(slide, paths, SETTINGS, MASK)) == 0

    no_focus = TileSettings(tile_mpp=0.5, tile_size=50, min_focus=None)
    assert len(tile_slide(slide, paths, no_focus, MASK, force=True)) == 16


def test_existing_table_is_reused(tmp_path):
    slide = open_slide(make_roi(tmp_path / "roi.png"), mpp=0.25)
    paths = RunLayout.create(tmp_path / "run").slide("roi")
    tile_slide(slide, paths, SETTINGS, MASK)
    stricter = TileSettings(tile_mpp=0.5, tile_size=50, min_tissue=1.01)
    assert len(tile_slide(slide, paths, stricter, MASK)) == 16
    assert len(tile_slide(slide, paths, stricter, MASK, force=True)) == 0


def test_focus_score_orders_sharp_above_flat():
    rng = np.random.default_rng(0)
    sharp = Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
    flat = Image.new("RGB", (64, 64), (200, 120, 170))
    assert focus_score(sharp) > 100 > focus_score(flat) == 0


def test_tile_manifest_skips_missing_and_writes_source(tmp_path, caplog):
    layout = RunLayout.create(tmp_path / "run")
    records = [
        SlideRecord("roi", make_roi(tmp_path / "roi.png"), mpp=0.25, meta={"group": "p1"}),
        SlideRecord("gone", tmp_path / "gone.png", mpp=0.25),
    ]
    counts = tile_manifest(records, layout, SETTINGS, MASK)

    assert counts == {"roi": 16}
    assert "gone" in caplog.text
    source = read_json(layout.slide("roi").source)
    assert source["meta"] == {"group": "p1"}
    assert source["tile_settings"]["tile_size"] == 50
