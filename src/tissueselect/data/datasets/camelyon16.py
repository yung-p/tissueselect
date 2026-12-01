"""CAMELYON16: sentinel lymph nodes of breast cancer patients (Radboud UMC and UMC Utrecht), CC0.

399 H&E whole-slide images at about 0.243 µm/px. Each slide has a mask TIFF of the same size
with 0 = background, 1 = normal tissue, 2 = tumour (metastasis); tumour areas are exhaustively
annotated except on the slides listed in the dataset README.

This module helps review in two ways:

- Reference images of the annotated tumour: the whole slide with tumour outlined, and zoomed
  crops of the largest tumour regions, in the slide's QC folder (`qc/reference.png`,
  `qc/reference_regions/region_01.png`, ...).
- Guided suggestions: for every cluster, the share of its tiles on background, normal tissue and
  tumour according to the mask, and the majority class as a suggested label
  (`clusters/<encoder>/<tile_set>/suggestions.json`, shown by the review page). Per-tile shares
  go to `camelyon16_labels.parquet` in the slide folder, for scoring predictions later.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from skimage.measure import label, regionprops
from skimage.morphology import closing, dilation, disk, erosion

from ...viz import add_legend, hex_to_rgb
from ..io import read_json, read_table, write_json, write_table
from ..layout import SlidePaths
from ..slide import open_slide

TUMOUR = 2
TUMOUR_COLOUR = hex_to_rgb("#E15759")
CLASSES = ("background", "normal", "tumour")  # mask values 0, 1, 2
UNSURE = "unsure"  # same value the review page uses for "Mixed / unsure"


def read_mask(path: str | Path, x: int, y: int, width: int, height: int, size: tuple[int, int]) -> np.ndarray:
    """Mask values for a level-0 box, scaled to `size` (w, h) without mixing label values."""
    path = Path(path)
    try:
        import openslide

        if openslide.OpenSlide.detect_format(str(path)):
            with openslide.OpenSlide(str(path)) as mask:
                level = mask.get_best_level_for_downsample(min(width / size[0], height / size[1]))
                ds = mask.level_downsamples[level]
                region = mask.read_region(
                    (x, y), level, (max(1, round(width / ds)), max(1, round(height / ds)))
                )
                return np.asarray(region.getchannel(0).resize(size, Image.Resampling.NEAREST))
    except ImportError:
        pass
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as mask:
        crop = mask.crop((x, y, x + width, y + height)).convert("L")
        return np.asarray(crop.resize(size, Image.Resampling.NEAREST))


def outline(image: Image.Image, region: np.ndarray, colour=TUMOUR_COLOUR, width: int = 3) -> Image.Image:
    """The image with `region` lightly tinted and its border drawn `width` pixels thick."""
    out = np.asarray(image.convert("RGB"), dtype=np.float32)
    # Annotations are often several touching polygons; close the thin gaps so seams are not drawn.
    region = closing(region, disk(2))
    out[region] = out[region] * 0.8 + np.array(colour) * 0.2
    border = region & ~erosion(region, disk(1))
    if width > 1:
        border = dilation(border, disk(width // 2))
    out[border] = colour
    return Image.fromarray(out.astype(np.uint8))


def render_reference(
    paths: SlidePaths,
    image_path: str | Path,
    mask_path: str | Path,
    max_side: int = 2500,
    n_regions: int = 6,
    region_side: int = 1400,
) -> list[Path]:
    """Save the whole-slide reference and crops of the largest tumour regions. Returns the files."""
    out_dir = paths.qc_dir
    regions_dir = out_dir / "reference_regions"
    regions_dir.mkdir(parents=True, exist_ok=True)
    for old in regions_dir.glob("region_*.png"):
        old.unlink()

    with open_slide(image_path) as slide:
        width, height = slide.dimensions
        overview = slide.thumbnail(max_side)
        scale = width / overview.width
        tumour = read_mask(mask_path, 0, 0, width, height, overview.size) == TUMOUR

        regions = sorted(regionprops(label(tumour)), key=lambda r: r.area, reverse=True)[:n_regions]
        legend = [(f"Annotated tumour ({tumour.mean():.2%} of slide)", TUMOUR_COLOUR)]
        written = [out_dir / "reference.png"]
        add_legend(outline(overview, tumour), legend, title=paths.slide_id).save(written[0])

        for i, region in enumerate(regions, start=1):
            y0, x0, y1, x1 = region.bbox
            # Level-0 box around the region, padded and at least 1 mm wide, so there is context.
            side = max((x1 - x0) * scale, (y1 - y0) * scale) * 1.5
            side = max(side, 1000 / (slide.mpp or 0.25))
            cx, cy = (x0 + x1) / 2 * scale, (y0 + y1) / 2 * scale
            bx, by = int(cx - side / 2), int(cy - side / 2)
            downsample = max(1.0, side / region_side)
            crop = slide.read(bx, by, int(side), int(side), downsample)
            crop_mask = (
                read_mask(mask_path, max(bx, 0), max(by, 0), int(side), int(side), crop.size) == TUMOUR
            )
            if bx < 0 or by < 0:  # crop starts outside the slide: shift the mask to match
                shifted = np.zeros_like(crop_mask)
                dx, dy = round(-min(bx, 0) / downsample), round(-min(by, 0) / downsample)
                shifted[dy:, dx:] = crop_mask[: crop_mask.shape[0] - dy, : crop_mask.shape[1] - dx]
                crop_mask = shifted
            mm_per_px = (slide.mpp or 0.25) / 1000
            area_mm2 = region.area * (scale * mm_per_px) ** 2
            title = f"Region {i}: {area_mm2:.2f} sq mm, view {side * mm_per_px:.1f} mm"
            path = regions_dir / f"region_{i:02d}.png"
            add_legend(
                outline(crop, crop_mask, width=4), [("Annotated tumour", TUMOUR_COLOUR)], title=title
            ).save(path)
            written.append(path)
    return written


def tile_composition(
    tiles: pd.DataFrame, mask_path: str | Path, dimensions: tuple[int, int], px_per_tile: int = 8
) -> pd.DataFrame:
    """Share of each tile on background, normal tissue and tumour, plus its majority class.

    The mask is read once at a resolution where a tile spans about `px_per_tile` pixels.
    """
    width, height = dimensions
    if tiles.empty:
        return pd.DataFrame(columns=["tile_id", *CLASSES, "majority"])
    downsample = float(tiles["size_level0"].iloc[0]) / px_per_tile
    size = (max(1, round(width / downsample)), max(1, round(height / downsample)))
    mask = read_mask(mask_path, 0, 0, width, height, size)
    sx, sy = width / size[0], height / size[1]

    rows = []
    for tile_id, x, y, side in tiles[["tile_id", "x", "y", "size_level0"]].itertuples(index=False):
        x0, y0 = int(x / sx), int(y / sy)
        x1, y1 = max(x0 + 1, math.ceil((x + side) / sx)), max(y0 + 1, math.ceil((y + side) / sy))
        counts = np.bincount(mask[y0:y1, x0:x1].ravel(), minlength=3)[:3]
        shares = counts / max(counts.sum(), 1)
        rows.append([tile_id, *shares.round(4), CLASSES[int(shares.argmax())]])
    return pd.DataFrame(rows, columns=["tile_id", *CLASSES, "majority"])


def suggest_from_mask(
    paths: SlidePaths, mask_path: str | Path, encoder: str, tile_set: str = "raw", min_share: float = 0.6
) -> dict:
    """Suggest a label per cluster from the mask and save it for the review page.

    A cluster gets the class covering most of its tiles on average, or "unsure" when no class
    reaches `min_share`. Returns what was written to suggestions.json.
    """
    tiles = read_table(paths.clustered_tiles(encoder, tile_set))
    dimensions = tuple(read_json(paths.source)["dimensions"])
    shares = tile_composition(tiles, mask_path, dimensions)
    write_table(shares, paths.root / "camelyon16_labels.parquet")

    per_cluster = tiles[["tile_id", "cluster"]].merge(shares, on="tile_id").groupby("cluster")[list(CLASSES)]
    clusters = {}
    for cluster, mean in per_cluster.mean().iterrows():
        best = mean.idxmax()
        clusters[str(int(cluster))] = {
            "composition": {name: round(float(mean[name]), 3) for name in CLASSES},
            "suggested": best if mean[best] >= min_share else UNSURE,
        }
    suggestions = {"source": "CAMELYON16 mask", "classes": list(CLASSES), "clusters": clusters}
    write_json(suggestions, paths.clusters_dir(encoder, tile_set) / "suggestions.json")
    return suggestions
