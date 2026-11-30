import numpy as np
import pandas as pd
from PIL import Image

from tests.test_clustering import make_slide
from tissueselect.data.datasets.bcss import CLASS_NAMES, read_class_mask, render_ground_truth, tile_labels
from tissueselect.data.layout import RunLayout
from tissueselect.model.clustering import ClusterSettings, cluster_run


def test_codes_group_into_classes(tmp_path):
    codes = np.array([[0, 1, 2, 3], [4, 9, 7, 20]], dtype=np.uint8)
    Image.fromarray(codes).save(tmp_path / "mask.png")
    classes = read_class_mask(tmp_path / "mask.png")
    named = [[CLASS_NAMES[c - 1] if c else None for c in row] for row in classes]
    assert named == [
        [None, "tumor", "stroma", "inflammatory"],
        ["necrosis", "other", None, "tumor"],
    ]


def test_tile_labels_need_coverage_and_purity():
    mask = np.zeros((10, 30), dtype=np.uint8)
    mask[:, 0:10] = 1  # pure tumour
    mask[:, 10:20] = 1
    mask[:, 15:20] = 2  # half tumour, half stroma
    mask[:2, 20:30] = 2  # mostly unannotated
    tiles = pd.DataFrame({"tile_id": [0, 1, 2], "x": [0, 10, 20], "y": [0, 0, 0], "size_level0": 10})

    labels = tile_labels(tiles, mask)
    assert labels["label"].fillna("-").tolist() == ["tumor", "-", "-"]
    assert labels["majority"].tolist() == ["tumor", "tumor", "stroma"]
    assert labels["purity"].tolist() == [1.0, 0.5, 1.0]
    assert labels["labelled_fraction"].tolist() == [1.0, 1.0, 0.2]


def test_comparison_images_match_cluster_map(tmp_path):
    layout = RunLayout.create(tmp_path / "run")
    paths = make_slide(layout)
    cluster_run(layout, "fake", settings=ClusterSettings(n_clusters=2, render_max_side=400))

    codes = np.zeros((500, 800), dtype=np.uint8)
    codes[:, :400] = 1
    codes[:, 400:] = 2
    Image.fromarray(codes).save(tmp_path / "mask.png")
    render_ground_truth(paths, tmp_path / "mask.png", "fake")

    out = paths.clusters_dir("fake")
    with Image.open(out / "ground_truth_map.png") as gt, Image.open(out / "cluster_map.png") as cm:
        assert gt.mode == "P" and gt.size == cm.size
        assert np.asarray(gt)[0, 0] == 1 and np.asarray(gt)[0, -1] == 2
    with Image.open(out / "comparison.png") as comparison:
        assert comparison.width > 2 * 400
