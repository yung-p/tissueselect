"""Group each slide's tiles into clusters that a reviewer can label in one go.

Clustering runs per slide, so clusters follow tissue type rather than scanner or staining
batch. Features are L2-normalised, reduced with PCA and grouped with k-means.

How many clusters: a reviewer gives each cluster one label, so two clusters of the same tissue
cost one extra click, while one cluster mixing two tissues mislabels some tiles for good. The
default of 8 is the number of compartments a slide usually holds (about 4-6) plus room for
within-tissue variation and tiles that straddle a boundary. Each cluster also needs enough
tiles to judge, so k is capped at one cluster per `min_tiles_per_cluster` tiles.

Per slide this writes, in `clusters/<encoder>/<tile_set>/`:
  clustered_tiles.parquet   the tile table plus a `cluster` column (1..k, 1 = largest)
  cluster_map.png           label map: pixel value = cluster of the tile there, 0 = no tile
  cluster_overlay.png       the slide with tiles coloured by cluster, and a legend
  samples/cluster_XX.jpg    the 16 tiles closest to each cluster centre, for review
  clusters.json             settings and cluster sizes
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from tqdm import tqdm

from ..data.io import read_json, read_table, write_json, write_table
from ..data.layout import RunLayout, SlidePaths
from ..data.slide import open_slide
from ..features.embedding import load_features
from ..viz import add_legend, label_overlay, paint_tiles, palette, save_label_png

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ClusterSettings:
    n_clusters: int = 8
    """Upper limit on clusters per slide."""
    min_tiles_per_cluster: int = 10
    """Use fewer clusters on small slides so each has about this many tiles."""
    pca_components: int = 50
    seed: int = 42
    render_max_side: int = 1600
    """Longest side in pixels of the overlay images."""


def choose_k(n_tiles: int, settings: ClusterSettings) -> int:
    """Clusters for a slide with `n_tiles` tiles: n_tiles / min_tiles_per_cluster, in [2, n_clusters]."""
    if n_tiles < 2:
        return n_tiles
    k = round(n_tiles / settings.min_tiles_per_cluster)
    return int(min(max(k, 2), settings.n_clusters, n_tiles))


def cluster_features(
    features: np.ndarray, k: int, settings: ClusterSettings
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster ids 1..k (1 = largest cluster) and the PCA coordinates used."""
    if k < 2:
        return np.ones(len(features), dtype=int), features
    x = features / np.linalg.norm(features, axis=1, keepdims=True).clip(min=1e-12)
    n_components = min(settings.pca_components, len(x) - 1, x.shape[1])
    x = PCA(n_components=n_components, random_state=settings.seed).fit_transform(x)
    raw = KMeans(n_clusters=k, n_init=10, random_state=settings.seed).fit_predict(x)
    by_size = np.argsort(-np.bincount(raw, minlength=k), kind="stable")
    rank = np.empty(k, dtype=int)
    rank[by_size] = np.arange(1, k + 1)
    return rank[raw], x


def render_base(paths: SlidePaths, max_side: int) -> tuple[Image.Image, tuple[int, int]]:
    """A picture of the whole slide and its level-0 size; falls back to the QC thumbnail."""
    source = read_json(paths.source, default={})
    dimensions = tuple(source.get("dimensions", ()))
    try:
        with open_slide(source["path"], source.get("mpp")) as slide:
            return slide.thumbnail(max_side), slide.dimensions
    except (KeyError, FileNotFoundError):
        log.info("%s: slide file not reachable, drawing on the QC thumbnail", paths.slide_id)
        with Image.open(paths.qc_dir / "thumbnail.png") as thumb:
            return thumb.convert("RGB"), dimensions


def _save_samples(paths: SlidePaths, tiles: pd.DataFrame, x: np.ndarray, out_dir, tile_set: str) -> None:
    samples = out_dir / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    cell = 144
    for cluster in sorted(tiles["cluster"].unique()):
        idx = np.flatnonzero(tiles["cluster"].to_numpy() == cluster)
        centre = x[idx].mean(axis=0)
        nearest = idx[np.argsort(np.linalg.norm(x[idx] - centre, axis=1))[:16]]
        grid = Image.new("RGB", (cell * 4, cell * 4), (255, 255, 255))
        for pos, i in enumerate(nearest):
            with Image.open(paths.tiles_dir(tile_set) / tiles["filename"].iloc[i]) as tile:
                grid.paste(tile.convert("RGB").resize((cell, cell)), ((pos % 4) * cell, (pos // 4) * cell))
        grid.save(samples / f"cluster_{cluster:02d}.jpg", quality=90)


def render_clusters(paths: SlidePaths, tiles: pd.DataFrame, out_dir, max_side: int) -> np.ndarray:
    """Save cluster_map.png and cluster_overlay.png. Returns the label map."""
    base, (width, height) = render_base(paths, max_side)
    scale = (width / base.width, height / base.height)
    k = int(tiles["cluster"].max()) if len(tiles) else 0
    colours = palette(k)
    label_map = np.zeros((base.height, base.width), dtype=np.uint8)
    if len(tiles):
        size = tiles["size_level0"].iloc[0]
        label_map = paint_tiles(label_map.shape, tiles["x"], tiles["y"], size, tiles["cluster"], scale)

    save_label_png(label_map, colours, out_dir / "cluster_map.png")
    sizes = tiles["cluster"].value_counts()
    legend = [(f"Cluster {c}  ({sizes.get(c, 0)} tiles)", colours[c - 1]) for c in range(1, k + 1)]
    overlay = add_legend(label_overlay(base, label_map, colours), legend, title=paths.slide_id[:24])
    overlay.save(out_dir / "cluster_overlay.png")
    return label_map


def cluster_slide(
    paths: SlidePaths,
    encoder: str,
    tile_set: str = "raw",
    settings: ClusterSettings | None = None,
    force: bool = False,
) -> pd.DataFrame | None:
    """Cluster one slide. Returns the clustered tile table, or None if it has no features."""
    settings = settings or ClusterSettings()
    out_path = paths.clustered_tiles(encoder, tile_set)
    if out_path.exists() and not force:
        return read_table(out_path)
    if not paths.features(encoder, tile_set).exists():
        return None

    features, tiles = load_features(paths, encoder, tile_set)
    k = choose_k(len(tiles), settings)
    tiles = tiles.copy()
    tiles["cluster"], x = cluster_features(features, k, settings) if k else (np.zeros(0, dtype=int), features)

    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    write_table(tiles, out_path)
    if len(tiles):
        _save_samples(paths, tiles, x, out_dir, tile_set)
    render_clusters(paths, tiles, out_dir, settings.render_max_side)
    sizes = tiles["cluster"].value_counts().sort_index()
    write_json(
        {
            "encoder": encoder,
            "tile_set": tile_set,
            "k": k,
            "cluster_sizes": {int(c): int(n) for c, n in sizes.items()},
            "settings": asdict(settings),
        },
        out_dir / "clusters.json",
    )
    return tiles


def cluster_run(
    layout: RunLayout,
    encoder: str,
    tile_set: str = "raw",
    settings: ClusterSettings | None = None,
    force: bool = False,
) -> dict[str, int]:
    """Cluster every embedded slide in a run. Returns the number of clusters per slide."""
    ks = {}
    for paths in tqdm(layout.slides(), desc="Clustering"):
        tiles = cluster_slide(paths, encoder, tile_set, settings, force)
        if tiles is not None:
            ks[paths.slide_id] = int(tiles["cluster"].nunique())
    return ks
