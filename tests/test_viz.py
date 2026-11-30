import numpy as np
from PIL import Image

from tissueselect.viz import (
    add_legend,
    label_overlay,
    paint_tiles,
    palette,
    save_label_png,
    side_by_side,
)


def test_palette_is_distinct_and_extends_past_base():
    assert len(set(palette(12))) == 12
    assert len(set(palette(20))) == 20


def test_paint_tiles_in_level0_coordinates():
    # Two 40 px level-0 tiles at 4 level-0 px per map pixel: 10x10 map squares on the diagonal.
    label_map = paint_tiles((20, 20), xs=[0, 40], ys=[0, 40], size=40, values=[1, 2], scale=(4.0, 4.0))
    assert (label_map[:10, :10] == 1).all()
    assert (label_map[10:, 10:] == 2).all()
    assert not label_map[:10, 10:].any()


def test_label_png_keeps_ids_and_shows_colours(tmp_path):
    label_map = np.array([[0, 1], [2, 2]], dtype=np.uint8)
    colours = palette(2)
    path = save_label_png(label_map, colours, tmp_path / "map.png")
    with Image.open(path) as image:
        assert image.mode == "P"
        np.testing.assert_array_equal(np.asarray(image), label_map)
        assert image.convert("RGB").getpixel((1, 0)) == colours[0]


def test_overlay_tints_only_labelled_pixels():
    image = Image.new("RGB", (4, 4), (100, 100, 100))
    label_map = np.zeros((4, 4), dtype=np.uint8)
    label_map[:, 2:] = 1
    out = label_overlay(image, label_map, [(255, 0, 0)], alpha=0.5)
    assert out.getpixel((0, 0)) == (100, 100, 100)
    assert out.getpixel((3, 0)) == (178, 50, 50)
    assert out.getpixel((2, 0)) == (255, 255, 255), "edge between labels is drawn white"


def test_legend_and_side_by_side_sizes():
    image = Image.new("RGB", (100, 80))
    with_legend = add_legend(image, [("tumor", (255, 0, 0)), ("stroma", (0, 255, 0))], title="Classes")
    assert with_legend.width > 100 and with_legend.height >= 80
    assert side_by_side([image, image], gap=10).size == (210, 80)
