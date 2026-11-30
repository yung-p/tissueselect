"""Cut slides into tiles at a fixed physical resolution.

Tiles are laid on a regular grid in level-0 pixels. A grid cell is kept when enough of it is
tissue (from the tissue mask) and, optionally, when it is sharp enough (variance of the
Laplacian). Kept tiles are saved as images and listed in `tiles.parquet`, one row per tile.

For each slide the QC folder gets the thumbnail, the tissue mask and an overlay of the kept
tiles, which is the quickest way to check that tiling did what you expected.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import laplace
from tqdm import tqdm

from .io import read_table, write_json, write_table
from .layout import RunLayout, SlidePaths
from .manifest import SlideRecord
from .slide import Slide, open_slide
from .tissue import TissueMask, TissueMaskSettings, compute_tissue_mask

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TileSettings:
    tile_mpp: float = 0.5
    """Resolution of the saved tiles in µm per pixel. 0.5 is "20x", what most encoders expect."""
    tile_size: int = 224
    """Tile width and height in pixels at `tile_mpp`."""
    overlap: float = 0.0
    """Fraction of a tile shared with its neighbour, in [0, 1)."""
    min_tissue: float = 0.7
    """Keep a tile only if at least this fraction of it is tissue."""
    min_focus: float | None = 10.0
    """Keep a tile only if its variance of Laplacian is at least this. None turns it off."""
    image_format: str = "png"


def focus_score(tile: Image.Image) -> float:
    """Variance of the Laplacian of the grey image. Low for blurred or empty tiles."""
    grey = np.asarray(tile.convert("L"), dtype=np.float64)
    return float(laplace(grey).var())


def tile_grid(slide: Slide, settings: TileSettings) -> tuple[float, list[tuple[int, int]]]:
    """Level-0 tile side length and the top-left corner of every grid cell."""
    if slide.mpp is None:
        raise ValueError(f"{slide.path}: µm/px unknown, set `mpp` for this slide in the manifest")
    downsample = settings.tile_mpp / slide.mpp
    if downsample < 0.9:
        raise ValueError(
            f"{slide.path}: scanned at {slide.mpp} µm/px, too coarse for tiles at {settings.tile_mpp} µm/px"
        )
    if not 0 <= settings.overlap < 1:
        raise ValueError("overlap must be in [0, 1)")

    box = settings.tile_size * downsample
    step = box * (1 - settings.overlap)
    width, height = slide.dimensions
    xs = [round(i * step) for i in range(int((width - box) // step) + 1)] if width >= box else []
    ys = [round(i * step) for i in range(int((height - box) // step) + 1)] if height >= box else []
    return box, [(x, y) for y in ys for x in xs]


def draw_tiles(tissue: TissueMask, tiles: pd.DataFrame, box: float) -> Image.Image:
    """The thumbnail with kept tiles shaded red."""
    sx, sy = tissue.scale
    overlay = Image.new("RGBA", tissue.thumbnail.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for x, y in zip(tiles["x"], tiles["y"], strict=True):
        draw.rectangle(
            (x / sx, y / sy, (x + box) / sx, (y + box) / sy),
            fill=(220, 30, 30, 70),
            outline=(220, 30, 30, 160),
        )
    return Image.alpha_composite(tissue.thumbnail.convert("RGBA"), overlay).convert("RGB")


def tile_slide(
    slide: Slide,
    paths: SlidePaths,
    settings: TileSettings | None = None,
    mask_settings: TissueMaskSettings | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """Tile one slide into `paths`. Returns the tile table; reuses an existing one unless `force`."""
    settings = settings or TileSettings()
    if paths.tiles_table.exists() and not force:
        return read_table(paths.tiles_table)

    tissue = compute_tissue_mask(slide, mask_settings)
    box, grid = tile_grid(slide, settings)
    downsample = settings.tile_mpp / slide.mpp
    tiles_dir = paths.tiles_dir("raw")
    tiles_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for x, y in tqdm(grid, desc=paths.slide_id, leave=False):
        coverage = tissue.coverage(x, y, round(box), round(box))
        if coverage < settings.min_tissue:
            continue
        tile = slide.read(x, y, round(box), round(box), downsample)
        if tile.size != (settings.tile_size, settings.tile_size):
            tile = tile.resize((settings.tile_size, settings.tile_size), Image.Resampling.LANCZOS)
        focus = focus_score(tile)
        if settings.min_focus is not None and focus < settings.min_focus:
            continue
        tile_id = len(rows)
        filename = f"{tile_id:06d}_x{x}_y{y}.{settings.image_format}"
        tile.save(tiles_dir / filename)
        rows.append(
            {
                "slide_id": paths.slide_id,
                "tile_id": tile_id,
                "filename": filename,
                "x": x,
                "y": y,
                "size_level0": round(box),
                "tile_size": settings.tile_size,
                "mpp": settings.tile_mpp,
                "tissue_coverage": round(coverage, 4),
                "focus": round(focus, 2),
            }
        )

    tiles = pd.DataFrame(rows, columns=list(TILE_COLUMNS))
    paths.qc_dir.mkdir(parents=True, exist_ok=True)
    tissue.thumbnail.save(paths.qc_dir / "thumbnail.png")
    Image.fromarray(tissue.mask.astype(np.uint8) * 255).save(paths.qc_dir / "tissue_mask.png")
    draw_tiles(tissue, tiles, box).save(paths.qc_dir / "tiles.png")
    write_table(tiles, paths.tiles_table)
    return tiles


TILE_COLUMNS = (
    "slide_id",
    "tile_id",
    "filename",
    "x",
    "y",
    "size_level0",
    "tile_size",
    "mpp",
    "tissue_coverage",
    "focus",
)


def tile_manifest(
    records: list[SlideRecord],
    layout: RunLayout,
    settings: TileSettings | None = None,
    mask_settings: TissueMaskSettings | None = None,
    force: bool = False,
) -> dict[str, int]:
    """Tile every slide in a manifest. Returns the number of tiles per slide.

    Slides whose file is missing are logged and skipped, so one bad path does not stop a cohort.
    """
    counts = {}
    for record in tqdm(records, desc="Tiling"):
        if not record.path.exists():
            log.warning("Skipping %s: file not found: %s", record.slide_id, record.path)
            continue
        paths = layout.slide(record.slide_id)
        with open_slide(record.path, record.mpp) as slide:
            tiles = tile_slide(slide, paths, settings, mask_settings, force)
            write_json(
                {
                    "path": str(record.path),
                    "mpp": slide.mpp,
                    "dimensions": list(slide.dimensions),
                    "meta": record.meta,
                    "tile_settings": asdict(settings or TileSettings()),
                },
                paths.source,
            )
        counts[record.slide_id] = len(tiles)
    return counts
