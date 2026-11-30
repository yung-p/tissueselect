import pytest

from tissueselect.data.layout import RunLayout, slide_id_from_path


def test_create_makes_folders_and_lists_slides(tmp_path):
    layout = RunLayout.create(tmp_path / "run")
    assert (layout.root / "slides").is_dir()
    assert (layout.root / "annotations").is_dir()
    assert layout.slides() == []

    for slide_id in ["b", "a"]:
        layout.slide(slide_id).root.mkdir()
    assert [s.slide_id for s in layout.slides()] == ["a", "b"]


def test_slide_paths(tmp_path):
    slide = RunLayout(tmp_path).slide("s1")
    assert slide.tiles_dir("macenko") == tmp_path / "slides/s1/tiles/macenko"
    assert slide.features("phikon_v2") == tmp_path / "slides/s1/features/phikon_v2/raw.npy"
    assert slide.clustered_tiles("phikon_v2").name == "clustered_tiles.parquet"


def test_annotations_path_per_task(tmp_path):
    assert RunLayout(tmp_path).annotations("tissue_type") == tmp_path / "annotations/tissue_type.json"


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/data/slides/TCGA-A1-A0SK-DX1.svs", "TCGA-A1-A0SK-DX1"),
        ("C:\\scans\\case 01.ndpi", "case_01"),
        ("roi (2).png", "roi_2"),
    ],
)
def test_slide_id_from_path(path, expected):
    assert slide_id_from_path(path) == expected


def test_string_root_is_accepted(tmp_path):
    layout = RunLayout(str(tmp_path))
    assert layout.slide("s1").tiles_table == tmp_path / "slides/s1/tiles.parquet"
    assert layout.slides() == []
