import numpy as np
import pytest
from PIL import Image

from tissueselect.data.slide import ImageSlide, OpenSlideSlide, open_slide


@pytest.fixture
def png(tmp_path):
    """A 400x200 image: left half red, right half blue."""
    arr = np.zeros((200, 400, 3), dtype=np.uint8)
    arr[:, :200] = (255, 0, 0)
    arr[:, 200:] = (0, 0, 255)
    path = tmp_path / "roi.png"
    Image.fromarray(arr).save(path)
    return path


def test_png_opens_as_image_slide(png):
    with open_slide(png, mpp=0.25) as slide:
        assert isinstance(slide, ImageSlide)
        assert slide.dimensions == (400, 200)
        assert slide.mpp == 0.25


def test_read_box_and_downsample(png):
    slide = open_slide(png)
    assert slide.read(0, 0, 100, 100).getpixel((50, 50)) == (255, 0, 0)
    tile = slide.read(200, 0, 200, 200, downsample=2.0)
    assert tile.size == (100, 100)
    assert tile.getpixel((50, 50)) == (0, 0, 255)


def test_read_outside_image_is_white(png):
    tile = open_slide(png).read(350, 150, 100, 100)
    assert tile.getpixel((99, 99)) == (255, 255, 255)
    assert tile.getpixel((10, 10)) == (0, 0, 255)


def test_transparent_pixels_become_white(tmp_path):
    path = tmp_path / "alpha.png"
    Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(path)
    assert open_slide(path).read(0, 0, 10, 10).getpixel((5, 5)) == (255, 255, 255)


def test_thumbnail_keeps_aspect_ratio(png):
    assert open_slide(png).thumbnail(100).size == (100, 50)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        open_slide(tmp_path / "nope.svs")


class FakeOpenSlide:
    """Two pyramid levels, 1000x800 and 250x200, filled grey."""

    dimensions = (1000, 800)
    level_downsamples = (1.0, 4.0)
    properties = {"openslide.mpp-x": "0.2527"}

    def __init__(self):
        self.calls = []

    def get_best_level_for_downsample(self, downsample):
        return 1 if downsample >= 4 else 0

    def read_region(self, location, level, size):
        self.calls.append((location, level, size))
        return Image.new("RGBA", size, (128, 128, 128, 255))

    def close(self):
        pass


def test_openslide_picks_level_and_resizes():
    osr = FakeOpenSlide()
    slide = OpenSlideSlide(osr, "fake.svs")
    assert slide.mpp == pytest.approx(0.2527)

    tile = slide.read(100, 100, 800, 800, downsample=8.0)
    assert tile.size == (100, 100)
    assert osr.calls[-1] == ((100, 100), 1, (200, 200))

    slide.read(0, 0, 448, 448, downsample=2.0)
    assert osr.calls[-1] == ((0, 0), 0, (448, 448))


def test_mpp_override_wins():
    assert OpenSlideSlide(FakeOpenSlide(), "fake.svs", mpp=0.5).mpp == 0.5
