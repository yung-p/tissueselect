"""Colours, label maps and overlays shared by the clustering and dataset figures.

A label map is a uint8 array where 0 means "nothing here" and 1..n are labels (clusters or
classes). It is saved as a palette PNG: the pixel values stay the label ids, so any tool can
read it as a mask, while image viewers show it in colour.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

RGB = tuple[int, int, int]

# Tableau 10 plus two: distinct, colour-blind tolerant, and calm on top of tissue.
PALETTE_HEX = [
    "#4E79A7",
    "#F28E2B",
    "#E15759",
    "#76B7B2",
    "#59A14F",
    "#EDC948",
    "#B07AA1",
    "#FF9DA7",
    "#9C755F",
    "#BAB0AC",
    "#86BCB6",
    "#D37295",
]
BACKGROUND: RGB = (255, 255, 255)


def hex_to_rgb(value: str) -> RGB:
    value = value.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def palette(n: int) -> list[RGB]:
    """n distinct colours. Past 12 the palette repeats in lighter tints."""
    base = [hex_to_rgb(h) for h in PALETTE_HEX]
    colours = []
    for i in range(n):
        r, g, b = base[i % len(base)]
        tint = 0.35 * (i // len(base)) / max(1, (n - 1) // len(base))
        colours.append(tuple(round(c + (255 - c) * tint) for c in (r, g, b)))
    return colours


def paint_tiles(
    shape: tuple[int, int],
    xs: Sequence[float],
    ys: Sequence[float],
    size: float,
    values: Sequence[int],
    scale: tuple[float, float],
) -> np.ndarray:
    """A label map of `shape` (h, w) with each level-0 tile box filled with its value."""
    label_map = np.zeros(shape, dtype=np.uint8)
    sx, sy = scale
    for x, y, value in zip(xs, ys, values, strict=True):
        x0, y0 = int(x / sx), int(y / sy)
        x1, y1 = int(np.ceil((x + size) / sx)), int(np.ceil((y + size) / sy))
        label_map[y0:y1, x0:x1] = value
    return label_map


def save_label_png(label_map: np.ndarray, colours: Sequence[RGB], path: str | Path) -> Path:
    """Save a label map as a palette PNG; label i is drawn in colours[i - 1], 0 is transparent."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(label_map.astype(np.uint8), mode="P")
    flat = list(BACKGROUND) + [c for colour in colours for c in colour]
    image.putpalette(flat + [0] * (768 - len(flat)))
    image.save(path, transparency=0)
    return path


def label_overlay(
    image: Image.Image, label_map: np.ndarray, colours: Sequence[RGB], alpha: float = 0.45
) -> Image.Image:
    """The image with labelled pixels tinted in their colour and a thin edge between labels."""
    if label_map.shape != (image.height, image.width):
        resized = Image.fromarray(label_map).resize(image.size, Image.Resampling.NEAREST)
        label_map = np.asarray(resized)
    lut = np.array([BACKGROUND, *colours], dtype=np.float32)
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    tinted = base * (1 - alpha) + lut[label_map] * alpha
    out = np.where(label_map[..., None] > 0, tinted, base)

    edges = np.zeros(label_map.shape, dtype=bool)
    edges[:, 1:] |= label_map[:, 1:] != label_map[:, :-1]
    edges[1:, :] |= label_map[1:, :] != label_map[:-1, :]
    out[edges] = 255
    return Image.fromarray(out.round().astype(np.uint8))


def add_legend(
    image: Image.Image, entries: Sequence[tuple[str, RGB]], title: str | None = None
) -> Image.Image:
    """The image with a legend panel on its right: one colour swatch and name per entry."""
    font_size = max(12, min(22, image.height // 30))
    font = ImageFont.load_default(size=font_size)
    line = round(font_size * 1.6)
    pad = font_size
    lines = ([title] if title else []) + [name for name, _ in entries]
    text_width = max(font.getlength(t) for t in lines) if lines else 0
    width = int(pad * 3 + font_size + text_width)
    height = max(image.height, pad * 2 + line * len(lines))

    canvas = Image.new("RGB", (image.width + width, height), BACKGROUND)
    canvas.paste(image.convert("RGB"), (0, 0))
    draw = ImageDraw.Draw(canvas)
    x, y = image.width + pad, pad
    if title:
        draw.text((x, y), title, fill=(30, 30, 30), font=font)
        y += line
    for name, colour in entries:
        draw.rectangle((x, y + 2, x + font_size, y + 2 + font_size), fill=colour, outline=(80, 80, 80))
        draw.text((x + font_size + pad // 2, y), name, fill=(30, 30, 30), font=font)
        y += line
    return canvas


def side_by_side(images: Sequence[Image.Image], gap: int = 16) -> Image.Image:
    """Images next to each other, top-aligned, on white."""
    width = sum(im.width for im in images) + gap * (len(images) - 1)
    height = max(im.height for im in images)
    canvas = Image.new("RGB", (width, height), BACKGROUND)
    x = 0
    for im in images:
        canvas.paste(im.convert("RGB"), (x, 0))
        x += im.width + gap
    return canvas
