import pytest

from tissueselect.data.manifest import load_manifest, manifest_from_folder, save_manifest


def test_load_resolves_relative_paths_and_reads_columns(tmp_path):
    elsewhere = tmp_path.parent / "scans" / "case 2.svs"
    (tmp_path / "manifest.csv").write_text(
        f"path,slide_id,mpp,group\nimages/a.png,,0.25,p1\n{elsewhere.as_posix()},case2,,p2\n"
    )
    a, b = load_manifest(tmp_path / "manifest.csv")

    assert a.slide_id == "a"
    assert a.path == tmp_path / "images" / "a.png"
    assert a.mpp == 0.25
    assert a.meta == {"group": "p1"}

    assert b.slide_id == "case2"
    assert b.path == elsewhere
    assert b.mpp is None


def test_path_column_is_required(tmp_path):
    (tmp_path / "m.csv").write_text("file\na.png\n")
    with pytest.raises(ValueError, match="'path' column"):
        load_manifest(tmp_path / "m.csv")


def test_duplicate_slide_ids_are_an_error(tmp_path):
    (tmp_path / "m.csv").write_text("path\nx/a.png\ny/a.png\n")
    with pytest.raises(ValueError, match="Duplicate"):
        load_manifest(tmp_path / "m.csv")


def test_folder_to_manifest_round_trip(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    for name in ["b.png", "a.png", "notes.txt"]:
        (images / name).touch()

    records = manifest_from_folder(images, "*.png", mpp=0.25)
    assert [r.slide_id for r in records] == ["a", "b"]

    path = save_manifest(records, tmp_path / "manifest.csv")
    assert "images/a.png" in path.read_text()
    reloaded = load_manifest(path)
    assert [(r.slide_id, r.path.resolve(), r.mpp) for r in reloaded] == [
        (r.slide_id, r.path.resolve(), r.mpp) for r in records
    ]
