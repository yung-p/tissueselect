"""Find tissue on a slide, whatever the stain.

The mask is computed on a low-resolution copy of the slide. Each pixel is converted to optical
density (OD), how much light the section absorbs, and the mean OD over the three channels is
thresholded. Glass absorbs almost nothing, any stained tissue absorbs something, so this needs
no assumption about which dyes were used: H&E, Gomori silver, IHC and special stains all work.

Sizes are set in micrometres and converted to mask pixels from the slide's µm/px, so the same
settings behave the same on every scanner.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
from skimage.filters import threshold_otsu, threshold_triangle, threshold_yen
from skimage.morphology import closing, disk, opening, remove_small_objects

from .slide import Slide

THRESHOLDS = {"triangle": threshold_triangle, "otsu": threshold_otsu, "yen": threshold_yen}


@dataclass(frozen=True)
class TissueMaskSettings:
    mask_mpp: float = 4.0
    """Resolution of the mask in µm per pixel."""
    threshold: str = "triangle"
    """How to pick the OD cut-off: triangle (default, good when glass dominates), otsu or yen."""
    max_od_threshold: float | None = 0.10
    """Upper limit on that cut-off. The automatic methods assume there is glass in the image;
    on a crop that is all tissue they land inside the tissue and drop most of it. Glass has an
    OD near 0 and fat about 0.05; stained tissue, even on faded scans, is mostly above 0.10."""
    min_object_um2: float = 10_000.0
    """Tissue pieces smaller than this (0.01 mm²) are dropped as dust or debris."""
    smooth_radius_um: float = 20.0
    """Radius for closing small gaps and opening thin specks."""


@dataclass(frozen=True)
class TissueMask:
    mask: np.ndarray
    """Boolean array, True on tissue."""
    thumbnail: Image.Image
    """The RGB image the mask was computed on."""
    scale: tuple[float, float]
    """Level-0 pixels per mask pixel, (x, y)."""

    def coverage(self, x: int, y: int, width: int, height: int) -> float:
        """Fraction of a level-0 box that is tissue."""
        sx, sy = self.scale
        h, w = self.mask.shape
        x0 = min(max(int(x / sx), 0), w - 1)
        y0 = min(max(int(y / sy), 0), h - 1)
        x1 = min(max(int(np.ceil((x + width) / sx)), x0 + 1), w)
        y1 = min(max(int(np.ceil((y + height) / sy)), y0 + 1), h)
        return float(self.mask[y0:y1, x0:x1].mean())


def estimate_i0(rgb: np.ndarray, percentile: float = 99.9) -> np.ndarray:
    """Brightness of the glass per channel, from the brightest pixels. Kept in [220, 255]."""
    i0 = np.percentile(rgb.reshape(-1, 3), percentile, axis=0)
    return i0.astype(np.float32).clip(220, 255)


def rgb_to_od(rgb: np.ndarray, i0: np.ndarray | None = None) -> np.ndarray:
    """Optical density per pixel and channel: -log(I / I0). 0 on glass, higher where stained."""
    if i0 is None:
        i0 = estimate_i0(rgb)
    i0 = np.asarray(i0, dtype=np.float32).reshape(1, 1, 3)
    intensity = np.clip(rgb.astype(np.float32), 1.0, i0)
    return -np.log(intensity / i0)


def tissue_mask_from_rgb(
    rgb: np.ndarray,
    threshold: str = "triangle",
    min_object_px: int = 500,
    radius_px: int = 5,
    max_od_threshold: float | None = 0.10,
) -> np.ndarray:
    """Boolean tissue mask for an RGB uint8 array."""
    if threshold not in THRESHOLDS:
        raise ValueError(f"Unknown threshold {threshold!r}, choose from {sorted(THRESHOLDS)}")
    od = rgb_to_od(rgb).mean(axis=2)
    if np.ptp(od) < 1e-6:
        return np.zeros(od.shape, dtype=bool)
    cutoff = THRESHOLDS[threshold](od)
    if max_od_threshold is not None:
        cutoff = min(cutoff, max_od_threshold)
    mask = od > cutoff
    mask = remove_small_objects(mask, max_size=min_object_px)
    if radius_px > 0:
        mask = opening(closing(mask, disk(radius_px)), disk(radius_px))
    return mask


def compute_tissue_mask(slide: Slide, settings: TissueMaskSettings | None = None) -> TissueMask:
    """Read a low-resolution copy of the slide and find the tissue on it."""
    settings = settings or TissueMaskSettings()
    if slide.mpp is None:
        raise ValueError(f"{slide.path}: µm/px unknown, set `mpp` for this slide in the manifest")

    width, height = slide.dimensions
    downsample = max(1.0, settings.mask_mpp / slide.mpp)
    thumbnail = slide.read(0, 0, width, height, downsample)
    mask_mpp = slide.mpp * downsample

    mask = tissue_mask_from_rgb(
        np.asarray(thumbnail),
        settings.threshold,
        min_object_px=round(settings.min_object_um2 / mask_mpp**2),
        radius_px=round(settings.smooth_radius_um / mask_mpp),
        max_od_threshold=settings.max_od_threshold,
    )
    scale = (width / thumbnail.width, height / thumbnail.height)
    return TissueMask(mask, thumbnail, scale)
