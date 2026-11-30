import numpy as np
import pandas as pd
import pytest
from PIL import Image

from tissueselect.data.io import read_json, write_json, write_table
from tissueselect.data.layout import RunLayout
from tissueselect.model.clustering import ClusterSettings, choose_k, cluster_features, cluster_run


@pytest.mark.parametrize(("n_tiles", "k"), [(0, 0), (1, 1), (4, 2), (25, 2), (60, 6), (303, 8)])
def test_choose_k_scales_with_tiles(n_tiles, k):
    assert choose_k(n_tiles, ClusterSettings()) == k


def test_clusters_are_numbered_by_size():
    rng = np.random.default_rng(0)
    features = np.vstack([rng.normal(5, 0.1, (30, 16)), rng.normal(-5, 0.1, (10, 16))])
    clusters, _ = cluster_features(features, 2, ClusterSettings())
    assert (clusters[:30] == 1).all()
    assert (clusters[30:] == 2).all()


def make_slide(layout, slide_id="s1", n=40):
    """An 8x5 grid of 100 px tiles on a 800x500 image; left half one tissue, right half another."""
    paths = layout.slide(slide_id)
    paths.tiles_dir().mkdir(parents=True)
    image = np.full((500, 800, 3), 240, dtype=np.uint8)
    image[:, :400] = (200, 120, 170)
    image[:, 400:] = (120, 60, 140)
    Image.fromarray(image).save(paths.root / "slide.png")
    write_json({"path": str(paths.root / "slide.png"), "mpp": 0.5, "dimensions": [800, 500]}, paths.source)

    rng = np.random.default_rng(1)
    rows, features = [], []
    for tile_id in range(n):
        x, y = (tile_id % 8) * 100, (tile_id // 8) * 100
        name = f"{tile_id:06d}.png"
        Image.fromarray(image[y : y + 100, x : x + 100]).save(paths.tiles_dir() / name)
        rows.append({"tile_id": tile_id, "filename": name, "x": x, "y": y, "size_level0": 100})
        features.append(rng.normal(3 if x < 400 else -3, 0.1, 32))
    write_table(pd.DataFrame(rows), paths.tiles_table)
    paths.features("fake").parent.mkdir(parents=True)
    np.save(paths.features("fake"), np.array(features, dtype=np.float32))
    write_json({"tile_ids": list(range(n))}, paths.features("fake").with_suffix(".json"))
    return paths


def test_cluster_run_writes_map_overlay_and_samples(tmp_path):
    layout = RunLayout.create(tmp_path / "run")
    paths = make_slide(layout)
    settings = ClusterSettings(n_clusters=2, min_tiles_per_cluster=10, render_max_side=400)

    assert cluster_run(layout, "fake", settings=settings) == {"s1": 2}

    out = paths.clusters_dir("fake")
    with Image.open(out / "cluster_map.png") as cmap:
        assert cmap.mode == "P" and cmap.size == (400, 250)
        values = np.asarray(cmap)
    # Left and right halves land in different clusters, and every tile is painted.
    assert len(np.unique(values[:, :190])) == 1
    assert len(np.unique(values[:, 210:])) == 1
    assert values[0, 0] != values[0, 399]
    assert values.min() >= 1

    with Image.open(out / "cluster_overlay.png") as overlay:
        assert overlay.width > 400, "legend panel added to the right"
    assert sorted(p.name for p in (out / "samples").iterdir()) == ["cluster_01.jpg", "cluster_02.jpg"]
    assert read_json(out / "clusters.json")["cluster_sizes"] == {"1": 20, "2": 20}


def test_falls_back_to_qc_thumbnail_when_slide_moved(tmp_path):
    layout = RunLayout.create(tmp_path / "run")
    paths = make_slide(layout)
    paths.qc_dir.mkdir()
    with Image.open(paths.root / "slide.png") as image:
        image.resize((200, 125)).save(paths.qc_dir / "thumbnail.png")
    (paths.root / "slide.png").unlink()

    cluster_run(layout, "fake", settings=ClusterSettings(n_clusters=2))
    with Image.open(paths.clusters_dir("fake") / "cluster_map.png") as cmap:
        assert cmap.size == (200, 125)
