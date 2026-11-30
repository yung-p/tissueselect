"""One way to read whole-slide images and plain images.

Scanner formats (.svs, .ndpi, .mrxs, tiled TIFF, ...) go through OpenSlide. Ordinary images
(.png, .jpg, untiled .tif) go through Pillow, so exported ROIs and public datasets such as
BCSS work without OpenSlide installed.

Every coordinate is in level-0 pixels. `read` takes a level-0 box and a downsample factor and
returns an RGB image of size box / downsample, picking the cheapest pyramid level itself.
Areas outside the slide or transparent in it come back white, like empty glass.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from PIL import Image

PLAIN_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}
BACKGROUND = (255, 255, 255)


class Slide:
    """A slide or image that can be read by level-0 box at any downsample."""

    path: Path
    mpp: float | None
    dimensions: tuple[int, int]

    def read(self, x: int, y: int, width: int, height: int, downsample: float = 1.0) -> Image.Image:
        raise NotImplementedError

    def thumbnail(self, max_side: int) -> Image.Image:
        """The whole slide, scaled so its longest side is at most `max_side` pixels."""
        width, height = self.dimensions
        downsample = max(1.0, max(width, height) / max_side)
        return self.read(0, 0, width, height, downsample)

    def close(self) -> None:
        pass

    def __enter__(self) -> Slide:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _on_white(image: Image.Image) -> Image.Image:
    if image.mode in {"RGBA", "LA", "P"}:
        image = image.convert("RGBA")
        canvas = Image.new("RGB", image.size, BACKGROUND)
        canvas.paste(image, mask=image.getchannel("A"))
        return canvas
    return image.convert("RGB")


def _output_size(width: int, height: int, downsample: float) -> tuple[int, int]:
    return max(1, round(width / downsample)), max(1, round(height / downsample))


class ImageSlide(Slide):
    """A plain image read with Pillow. The image is loaded into memory on first use."""

    def __init__(self, path: str | Path, mpp: float | None = None):
        self.path = Path(path)
        self.mpp = mpp
        # Slides are the user's own files and often exceed Pillow's decompression-bomb limit.
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(self.path) as image:
            self.dimensions = image.size
        self._image: Image.Image | None = None

    def _loaded(self) -> Image.Image:
        if self._image is None:
            with Image.open(self.path) as image:
                self._image = _on_white(image)
        return self._image

    def read(self, x: int, y: int, width: int, height: int, downsample: float = 1.0) -> Image.Image:
        image = self._loaded()
        region = Image.new("RGB", (width, height), BACKGROUND)
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + width, image.width), min(y + height, image.height)
        if x1 > x0 and y1 > y0:
            region.paste(image.crop((x0, y0, x1, y1)), (x0 - x, y0 - y))
        out_size = _output_size(width, height, downsample)
        if region.size != out_size:
            region = region.resize(out_size, Image.Resampling.LANCZOS)
        return region

    def close(self) -> None:
        self._image = None


class OpenSlideSlide(Slide):
    """A scanner file read through an `openslide.OpenSlide` object."""

    def __init__(self, osr: Any, path: str | Path, mpp: float | None = None):
        self._osr = osr
        self.path = Path(path)
        self.dimensions = tuple(osr.dimensions)
        self.mpp = mpp if mpp is not None else _mpp_from_properties(osr.properties)

    def read(self, x: int, y: int, width: int, height: int, downsample: float = 1.0) -> Image.Image:
        level = self._osr.get_best_level_for_downsample(downsample)
        level_downsample = float(self._osr.level_downsamples[level])
        level_size = (math.ceil(width / level_downsample), math.ceil(height / level_downsample))
        region = _on_white(self._osr.read_region((x, y), level, level_size))
        out_size = _output_size(width, height, downsample)
        if region.size != out_size:
            region = region.resize(out_size, Image.Resampling.LANCZOS)
        return region

    def close(self) -> None:
        self._osr.close()


def _mpp_from_properties(properties: Any) -> float | None:
    value = properties.get("openslide.mpp-x")
    try:
        return float(value) if value else None
    except ValueError:
        return None


def open_slide(path: str | Path, mpp: float | None = None) -> Slide:
    """Open a slide or image. `mpp` (µm per level-0 pixel) overrides what the file says."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() not in PLAIN_IMAGE_SUFFIXES:
        try:
            import openslide
        except ImportError:
            openslide = None
        if openslide is not None and openslide.OpenSlide.detect_format(str(path)):
            return OpenSlideSlide(openslide.OpenSlide(str(path)), path, mpp)
    return ImageSlide(path, mpp)
