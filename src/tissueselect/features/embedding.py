"""Run an encoder over every tile of a run.

For each slide this writes `features/<encoder>/<tile_set>.npy`, one float32 row per tile in the
same order as `tiles.parquet`, plus a `.json` next to it that records the encoder and the
tile ids, so a features file can never be silently paired with the wrong tile table.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from ..data.io import read_json, read_table, write_json
from ..data.layout import RunLayout, SlidePaths
from .encoders import DEFAULT_ENCODER, Encoder, load_encoder

log = logging.getLogger(__name__)


class TileDataset:
    """Tile images as tensors, in the given order. Works as a map-style torch dataset."""

    def __init__(self, files: list[Path], transform):
        self.files = files
        self.transform = transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        with Image.open(self.files[i]) as image:
            return self.transform(image.convert("RGB"))


def embed_slide(
    paths: SlidePaths,
    encoder: Encoder,
    tile_set: str = "raw",
    batch_size: int = 128,
    num_workers: int = 0,
    force: bool = False,
) -> int | None:
    """Embed one slide's tiles. Returns the number of tiles, or None if it has no tile table."""
    from torch.utils.data import DataLoader

    if not paths.tiles_table.exists():
        return None
    out = paths.features(encoder.spec.name, tile_set)
    tiles = read_table(paths.tiles_table)
    if out.exists() and not force:
        return len(tiles)

    files = [paths.tiles_dir(tile_set) / name for name in tiles["filename"]]
    loader = DataLoader(
        TileDataset(files, encoder.transform),
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=encoder.device.startswith("cuda"),
    )
    batches = [encoder(batch).cpu().numpy() for batch in loader]
    features = np.concatenate(batches) if batches else np.zeros((0, encoder.spec.dim))

    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, features.astype(np.float32))
    write_json(
        {
            "encoder": encoder.spec.name,
            "hub_id": encoder.spec.hub_id,
            "dim": int(features.shape[1]),
            "tile_set": tile_set,
            "tile_ids": tiles["tile_id"].tolist(),
        },
        out.with_suffix(".json"),
    )
    return len(features)


def load_features(
    paths: SlidePaths, encoder: str = DEFAULT_ENCODER, tile_set: str = "raw"
) -> tuple[np.ndarray, pd.DataFrame]:
    """A slide's features and its tile table, checked to be in the same order."""
    features = np.load(paths.features(encoder, tile_set))
    tiles = read_table(paths.tiles_table)
    saved_ids = read_json(paths.features(encoder, tile_set).with_suffix(".json"))["tile_ids"]
    if saved_ids != tiles["tile_id"].tolist():
        raise ValueError(f"{paths.slide_id}: features do not match tiles.parquet, re-run embedding")
    return features, tiles


def embed_run(
    layout: RunLayout,
    encoder: str = DEFAULT_ENCODER,
    tile_set: str = "raw",
    batch_size: int = 128,
    num_workers: int = 0,
    device: str | None = None,
    force: bool = False,
) -> dict[str, int]:
    """Embed every tiled slide in a run, loading the model once. Returns tiles per slide."""
    model = load_encoder(encoder, device)
    log.info("Embedding with %s on %s", encoder, model.device)
    counts = {}
    for paths in tqdm(layout.slides(), desc=f"Embedding ({encoder})"):
        n = embed_slide(paths, model, tile_set, batch_size, num_workers, force)
        if n is not None:
            counts[paths.slide_id] = n
    return counts
