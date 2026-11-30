import numpy as np
import pandas as pd
import pytest
from PIL import Image

from tissueselect.data.io import write_json, write_table
from tissueselect.data.layout import RunLayout
from tissueselect.features.encoders import Encoder, EncoderSpec

torch = pytest.importorskip("torch")

from tissueselect.features.embedding import embed_slide, load_features  # noqa: E402

SPEC = EncoderSpec("mean_rgb", "test/mean-rgb", 3, "timm", False, "test")


def mean_rgb(image):
    return torch.tensor(np.asarray(image, dtype=np.float32).mean(axis=(0, 1)))


def fake_encoder():
    """Returns each tile's mean colour, so the output order is easy to check."""
    return Encoder(SPEC, model=lambda batch: batch, transform=mean_rgb, device="cpu")


@pytest.fixture
def slide(tmp_path):
    paths = RunLayout.create(tmp_path / "run").slide("s1")
    paths.tiles_dir().mkdir(parents=True)
    colours = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    rows = []
    for tile_id, colour in enumerate(colours):
        name = f"{tile_id:06d}.png"
        Image.new("RGB", (8, 8), colour).save(paths.tiles_dir() / name)
        rows.append({"tile_id": tile_id, "filename": name})
    write_table(pd.DataFrame(rows), paths.tiles_table)
    return paths


def test_rows_follow_tile_table(slide):
    assert embed_slide(slide, fake_encoder(), batch_size=2) == 3
    features, tiles = load_features(slide, "mean_rgb")
    assert features.dtype == np.float32
    assert features.shape == (3, 3)
    np.testing.assert_allclose(features.argmax(axis=1), [0, 1, 2])
    assert tiles["tile_id"].tolist() == [0, 1, 2]


def test_existing_features_are_kept_unless_forced(slide):
    embed_slide(slide, fake_encoder())
    path = slide.features("mean_rgb")
    np.save(path, np.zeros((3, 3), dtype=np.float32))
    embed_slide(slide, fake_encoder())
    assert not np.load(path).any()
    embed_slide(slide, fake_encoder(), force=True)
    assert np.load(path).any()


def test_mismatched_tile_table_is_caught(slide):
    embed_slide(slide, fake_encoder())
    sidecar = slide.features("mean_rgb").with_suffix(".json")
    write_json({"tile_ids": [2, 1, 0]}, sidecar)
    with pytest.raises(ValueError, match="re-run embedding"):
        load_features(slide, "mean_rgb")


def test_slide_without_tiles_is_skipped(tmp_path):
    paths = RunLayout.create(tmp_path / "run").slide("empty")
    assert embed_slide(paths, fake_encoder()) is None
