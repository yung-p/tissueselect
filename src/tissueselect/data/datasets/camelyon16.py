"""CAMELYON16: sentinel lymph nodes of breast cancer patients (Radboud UMC and UMC Utrecht), CC0.

399 H&E whole-slide images at about 0.243 µm/px. Each slide has a mask TIFF of the same size
with 0 = background, 1 = normal tissue, 2 = tumour (metastasis); tumour areas are exhaustively
annotated except on the slides listed in the dataset README.

This module draws reference images of the annotated tumour, used next to the clusters during
review: one picture of the whole slide with tumour outlined, and zoomed crops of the largest
tumour regions, saved in the slide's QC folder:

    qc/reference.png
    qc/reference_regions/region_01.png, ...
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from skimage.measure import label, regionprops
from skimage.morphology import closing, dilation, disk, erosion

from ...viz import add_legend, hex_to_rgb
from ..layout import SlidePaths
from ..slide import open_slide

TUMOUR = 2
TUMOUR_COLOUR = hex_to_rgb("#E15759")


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
