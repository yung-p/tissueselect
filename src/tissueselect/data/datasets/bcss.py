"""BCSS: Breast Cancer Semantic Segmentation (Amgad et al., Bioinformatics 2019), CC0.

151 H&E regions of interest from TCGA breast cancer slides at 0.25 µm/px, each with a mask PNG
of the same size whose pixel values are class codes (`meta/gtruth_codes.tsv` in the dataset
repository). This module groups the 21 codes into five tissue classes, labels tiles from the
masks, and draws the ground truth next to the clusters.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ...viz import add_legend, hex_to_rgb, label_overlay, palette, save_label_png, side_by_side
from ..io import write_table
from ..layout import SlidePaths

CODES = {
    0: "outside_roi",
    1: "tumor",
    2: "stroma",
    3: "lymphocytic_infiltrate",
    4: "necrosis_or_debris",
    5: "glandular_secretions",
    6: "blood",
    7: "exclude",
    8: "metaplasia_NOS",
    9: "fat",
    10: "plasma_cells",
    11: "other_immune_infiltrate",
    12: "mucoid_material",
    13: "normal_acinus_or_duct",
    14: "lymphatics",
    15: "undetermined",
    16: "nerve",
    17: "skin_adnexa",
    18: "blood_vessel",
    19: "angioinvasion",
    20: "dcis",
    21: "other",
}

# The BCSS paper's main classes. Codes not listed (outside_roi, exclude, undetermined) are ignored.
CLASSES = {
    "tumor": [1, 19, 20],
    "stroma": [2],
    "inflammatory": [3, 10, 11],
    "necrosis": [4],
    "other": [5, 6, 8, 9, 12, 13, 14, 16, 17, 18, 21],
}
CLASS_COLOURS = {
    "tumor": hex_to_rgb("#E15759"),
    "stroma": hex_to_rgb("#59A14F"),
    "inflammatory": hex_to_rgb("#4E79A7"),
    "necrosis": hex_to_rgb("#EDC948"),
    "other": hex_to_rgb("#9C755F"),
}
CLASS_NAMES = list(CLASSES)

_LUT = np.zeros(256, dtype=np.uint8)
for _class_id, _name in enumerate(CLASS_NAMES, start=1):
    _LUT[CLASSES[_name]] = _class_id


def read_class_mask(path: str | Path, size: tuple[int, int] | None = None) -> np.ndarray:
    """The mask as class ids: 0 ignored, 1..5 in the order of CLASS_NAMES. `size` is (w, h)."""
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as mask:
        if size is not None and mask.size != tuple(size):
            mask = mask.resize(size, Image.Resampling.NEAREST)
        codes = np.asarray(mask)
    return _LUT[codes[..., 0] if codes.ndim == 3 else codes]


def tile_labels(
    tiles: pd.DataFrame, class_mask: np.ndarray, min_labelled: float = 0.7, min_purity: float = 0.7
) -> pd.DataFrame:
    """Majority class per tile from a level-0 class mask.

    A tile gets a label only when at least `min_labelled` of it is annotated and the majority
    class covers at least `min_purity` of the annotated part; otherwise `label` is None.
    """
    rows = []
    for tile_id, x, y, size in tiles[["tile_id", "x", "y", "size_level0"]].itertuples(index=False):
        counts = np.bincount(class_mask[y : y + size, x : x + size].ravel(), minlength=len(CLASSES) + 1)
        labelled = counts[1:].sum()
        fraction = labelled / max(counts.sum(), 1)
        best = int(counts[1:].argmax()) + 1
        purity = counts[best] / labelled if labelled else 0.0
        keep = fraction >= min_labelled and purity >= min_purity
        rows.append(
            {
                "tile_id": tile_id,
                "label": CLASS_NAMES[best - 1] if keep else None,
                "majority": CLASS_NAMES[best - 1] if labelled else None,
                "purity": round(float(purity), 4),
                "labelled_fraction": round(float(fraction), 4),
            }
        )
    return pd.DataFrame(rows, columns=["tile_id", "label", "majority", "purity", "labelled_fraction"])


def label_slide(paths: SlidePaths, mask_path: str | Path, **thresholds: float) -> pd.DataFrame:
    """Label a slide's tiles from its BCSS mask and save them as `bcss_labels.parquet`."""
    from ..io import read_table

    labels = tile_labels(read_table(paths.tiles_table), read_class_mask(mask_path), **thresholds)
    write_table(labels, paths.root / "bcss_labels.parquet")
    return labels


def render_ground_truth(
    paths: SlidePaths, mask_path: str | Path, encoder: str, tile_set: str = "raw"
) -> None:
    """Save the ground truth beside the clusters, in `clusters/<encoder>/<tile_set>/`.

    ground_truth_map.png  class label map at the same size as cluster_map.png (0 = ignored)
    comparison.png        clusters on the left, BCSS classes on the right
    """
    from ...model.clustering import render_base

    out_dir = paths.clusters_dir(encoder, tile_set)
    with Image.open(out_dir / "cluster_map.png") as cmap:
        cluster_map = np.asarray(cmap)
    base, _ = render_base(paths, max(cluster_map.shape))
    class_map = read_class_mask(mask_path, size=base.size)

    colours = [CLASS_COLOURS[name] for name in CLASS_NAMES]
    save_label_png(class_map, colours, out_dir / "ground_truth_map.png")

    k = int(cluster_map.max())
    cluster_colours = palette(k)
    left = add_legend(
        label_overlay(base, cluster_map, cluster_colours),
        [(f"Cluster {c}", cluster_colours[c - 1]) for c in range(1, k + 1)],
        title="Clusters",
    )
    right = add_legend(
        label_overlay(base, class_map, colours),
        [(name, CLASS_COLOURS[name]) for name in CLASS_NAMES],
        title="BCSS classes",
    )
    side_by_side([left, right]).save(out_dir / "comparison.png")
