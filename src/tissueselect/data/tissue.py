"""Find tissue on a slide: a coarse mask that decides where tiles are cut.

The mask is computed on a low-resolution copy of the slide (4 µm/px by default), with one of
two methods:

- "saturation" (default): stained tissue is coloured, while glass, water, air bubbles,
  coverslip edges, dust and black pen are grey. The HSV saturation channel separates the two
  regardless of how bright the glass is, which makes it robust on whole slides with uneven
  background. Works for H&E, IHC and most special stains.
- "od": optical density, -log(I / I0), how much light the section absorbs. Does not depend on
  colour, so use it for stains that are grey or black, such as Gomori or other silver stains.
  It needs the glass to be the brightest thing on the slide, which grey glass breaks.

Both are followed by the same clean-up: small specks dropped, gaps closed, and small enclosed
holes (fat lobules, lumens) filled, so tissue reads as one piece. Sizes are set in micrometres
and converted to mask pixels from the slide's µm/px, so settings behave the same on every scanner.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter
from skimage.filters import threshold_otsu, threshold_triangle, threshold_yen
from skimage.measure import label
from skimage.morphology import closing, disk, opening, remove_small_objects

from .slide import Slide

METHODS = ("saturation", "od")
THRESHOLDS = {"triangle": threshold_triangle, "otsu": threshold_otsu, "yen": threshold_yen}


@dataclass(frozen=True)
class TissueMaskSettings:
    method: str = "saturation"
    """'saturation' for coloured stains (default), 'od' for grey or black stains such as silver."""
    mask_mpp: float = 4.0
    """Resolution of the mask in µm per pixel."""

    min_saturation: int = 15
    """Saturation (0-255) never counted as tissue. Glass and grey artefacts sit below ~10."""
    max_saturation: int = 30
    """Saturation always counted as tissue. Caps the automatic (Otsu) cut-off, which on a crop
    that is all tissue would otherwise land inside the tissue and drop the pale parts."""
    blur_um: float = 28.0
    """Box blur on the saturation channel, so single noisy pixels do not count."""

    threshold: str = "triangle"
    """'od' only: how to pick the cut-off: triangle (good when glass dominates), otsu or yen."""
    max_od_threshold: float | None = 0.10
    """'od' only: upper limit on that cut-off, for crops without glass (OD of glass ~0, fat ~0.05)."""

    min_object_um2: float = 10_000.0
    """Tissue pieces smaller than this (0.01 mm²) are dropped as dust or debris."""
    smooth_radius_um: float = 20.0
    """Radius for closing small gaps and opening thin specks."""
    max_hole_um2: float = 1_000_000.0
    """Enclosed holes smaller than this (1 mm²), such as fat lobules, are filled. 0 turns it off."""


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


def saturation(rgb: np.ndarray, blur_px: int = 1) -> np.ndarray:
    """HSV saturation (0-255) per pixel, averaged over a `blur_px` box. Fast on whole slides."""
    s = np.asarray(Image.fromarray(rgb.astype(np.uint8)).convert("HSV"))[..., 1]
    return uniform_filter(s, size=blur_px) if blur_px > 1 else s


def _saturation_raw(rgb: np.ndarray, min_sat: int, max_sat: int, blur_px: int) -> np.ndarray:
    s = saturation(rgb, blur_px)
    if np.ptp(s) == 0:
        return s > max_sat
    cutoff = float(np.clip(threshold_otsu(s), min_sat, max_sat))
    return s > cutoff


def _od_raw(rgb: np.ndarray, threshold: str, max_od_threshold: float | None) -> np.ndarray:
    if threshold not in THRESHOLDS:
        raise ValueError(f"Unknown threshold {threshold!r}, choose from {sorted(THRESHOLDS)}")
    od = rgb_to_od(rgb).mean(axis=2)
    if np.ptp(od) < 1e-6:
        return np.zeros(od.shape, dtype=bool)
    cutoff = THRESHOLDS[threshold](od)
    if max_od_threshold is not None:
        cutoff = min(cutoff, max_od_threshold)
    return od > cutoff


def tissue_mask_from_rgb(
    rgb: np.ndarray,
    method: str = "saturation",
    min_object_px: int = 500,
    radius_px: int = 5,
    max_hole_px: int = 0,
    *,
    min_saturation: int = 15,
    max_saturation: int = 30,
    blur_px: int = 7,
    threshold: str = "triangle",
    max_od_threshold: float | None = 0.10,
) -> np.ndarray:
    """Boolean tissue mask for an RGB uint8 array. Sizes are in pixels of `rgb`."""
    if method == "saturation":
        mask = _saturation_raw(rgb, min_saturation, max_saturation, blur_px)
    elif method == "od":
        mask = _od_raw(rgb, threshold, max_od_threshold)
    else:
        raise ValueError(f"Unknown method {method!r}, choose from {METHODS}")

    mask = remove_small_objects(mask, max_size=min_object_px)
    if radius_px > 0:
        mask = opening(closing(mask, disk(radius_px)), disk(radius_px))
    if max_hole_px > 0:
        mask = fill_enclosed_holes(mask, max_hole_px)
    return mask


def fill_enclosed_holes(mask: np.ndarray, max_px: int) -> np.ndarray:
    """Fill gaps inside tissue up to `max_px` pixels. Background touching the image edge stays."""
    holes, n = label(~mask, connectivity=1, return_num=True)
    if n == 0:
        return mask
    sizes = np.bincount(holes.ravel(), minlength=n + 1)
    edge = np.unique(np.concatenate([holes[0], holes[-1], holes[:, 0], holes[:, -1]]))
    fill = sizes <= max_px
    fill[0] = False
    fill[edge] = False
    return mask | fill[holes]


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
        settings.method,
        min_object_px=round(settings.min_object_um2 / mask_mpp**2),
        radius_px=round(settings.smooth_radius_um / mask_mpp),
        max_hole_px=round(settings.max_hole_um2 / mask_mpp**2),
        min_saturation=settings.min_saturation,
        max_saturation=settings.max_saturation,
        blur_px=max(1, round(settings.blur_um / mask_mpp)),
        threshold=settings.threshold,
        max_od_threshold=settings.max_od_threshold,
    )
    scale = (width / thumbnail.width, height / thumbnail.height)
    return TissueMask(mask, thumbnail, scale)
