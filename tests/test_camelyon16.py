import numpy as np
import pandas as pd
from PIL import Image

from tissueselect.data.datasets.camelyon16 import (
    outline,
    read_mask,
    render_reference,
    suggest_from_mask,
    tile_composition,
)
from tissueselect.data.io import write_json, write_table
from tissueselect.data.layout import RunLayout


def make_slide_and_mask(tmp_path):
    """2000x1000 px at 0.5 µm/px: lymph-node purple, with two tumour blobs of different size."""
    image = np.full((1000, 2000, 3), (170, 120, 190), dtype=np.uint8)
    mask = np.ones((1000, 2000), dtype=np.uint8)
    mask[100:500, 200:700] = 2  # large region
    mask[700:800, 1500:1600] = 2  # small region
    image[mask == 2] = (220, 150, 200)
    Image.fromarray(image).save(tmp_path / "slide.png")
    Image.fromarray(mask).save(tmp_path / "mask.png")
    return tmp_path / "slide.png", tmp_path / "mask.png"


def test_read_mask_keeps_label_values(tmp_path):
    _, mask_path = make_slide_and_mask(tmp_path)
    small = read_mask(mask_path, 0, 0, 2000, 1000, (200, 100))
    assert set(np.unique(small)) == {1, 2}
    assert small[30, 45] == 2 and small[5, 5] == 1


def test_outline_draws_border_only():
    image = Image.new("RGB", (20, 20), (100, 100, 100))
    region = np.zeros((20, 20), dtype=bool)
    region[5:15, 5:15] = True
    out = np.asarray(outline(image, region, colour=(255, 0, 0), width=1))
    assert tuple(out[5, 10]) == (255, 0, 0)
    assert tuple(out[10, 10]) == (131, 80, 80)
    assert tuple(out[0, 0]) == (100, 100, 100)


def test_render_reference_writes_overview_and_regions(tmp_path):
    image_path, mask_path = make_slide_and_mask(tmp_path)
    paths = RunLayout.create(tmp_path / "run").slide("tumor_x")

    written = render_reference(paths, image_path, mask_path, max_side=500, region_side=300)

    assert [p.name for p in written] == ["reference.png", "region_01.png", "region_02.png"]
    with Image.open(written[0]) as overview:
        assert overview.width > 500  # thumbnail plus legend panel
    with Image.open(written[1]) as big:
        assert big.height >= 300


def test_tile_composition_shares_and_majority(tmp_path):
    _, mask_path = make_slide_and_mask(tmp_path)
    tiles = pd.DataFrame({"tile_id": [0, 1, 2], "x": [200, 0, 630], "y": [100, 600, 100], "size_level0": 100})
    shares = tile_composition(tiles, mask_path, (2000, 1000))
    assert shares["majority"].tolist() == ["tumour", "normal", "tumour"]
    assert shares.loc[0, "tumour"] == 1.0
    assert 0.6 < shares.loc[2, "tumour"] < 0.8  # straddles the tumour edge at x=700, 70% inside


def test_suggestions_for_clusters(tmp_path):
    _, mask_path = make_slide_and_mask(tmp_path)
    paths = RunLayout.create(tmp_path / "run").slide("tumor_x")
    write_json({"dimensions": [2000, 1000]}, paths.source)
    tiles = pd.DataFrame(
        {
            "tile_id": [0, 1, 2, 3],
            "x": [200, 300, 1000, 1100],
            "y": [100, 100, 100, 100],
            "size_level0": 100,
            "cluster": [1, 1, 2, 2],
        }
    )
    write_table(tiles, paths.clustered_tiles("fake"))

    result = suggest_from_mask(paths, mask_path, "fake")

    assert result["clusters"]["1"]["suggested"] == "tumour"
    assert result["clusters"]["2"]["suggested"] == "normal"
    assert result["clusters"]["1"]["composition"]["tumour"] == 1.0
    assert (paths.clusters_dir("fake") / "suggestions.json").exists()
    assert len(pd.read_parquet(paths.root / "camelyon16_labels.parquet")) == 4


def test_mixed_cluster_is_unsure(tmp_path):
    _, mask_path = make_slide_and_mask(tmp_path)
    paths = RunLayout.create(tmp_path / "run").slide("tumor_x")
    write_json({"dimensions": [2000, 1000]}, paths.source)
    tiles = pd.DataFrame(
        {"tile_id": [0, 1], "x": [200, 1000], "y": [100, 100], "size_level0": 100, "cluster": [1, 1]}
    )
    write_table(tiles, paths.clustered_tiles("fake"))
    assert suggest_from_mask(paths, mask_path, "fake")["clusters"]["1"]["suggested"] == "unsure"
