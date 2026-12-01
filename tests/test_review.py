import json
import threading
import urllib.request
from pathlib import Path

import pytest

from tests.test_clustering import make_slide
from tissueselect.data.io import read_json, write_json
from tissueselect.data.layout import RunLayout
from tissueselect.model.clustering import ClusterSettings, cluster_run
from tissueselect.review.server import UNSURE, ReviewApp, labelled_tiles, load_classes, serve

CONFIG = Path(__file__).parents[1] / "configs" / "classes" / "camelyon16_lymph_node.yaml"


@pytest.fixture
def app(tmp_path):
    layout = RunLayout.create(tmp_path / "run")
    make_slide(layout, "s1")
    make_slide(layout, "s2")
    cluster_run(layout, "fake", settings=ClusterSettings(n_clusters=2, render_max_side=200))
    task, classes = load_classes(CONFIG)
    return ReviewApp(layout, classes, task, encoder="fake", slides=["s1"])


def test_classes_from_yaml_and_from_list():
    task, classes = load_classes(str(CONFIG))
    assert task == "lymph_node_tissue"
    assert [c.key for c in classes][:2] == ["metastasis", "lymphoid"]
    assert all(c.hint and c.colour.startswith("#") for c in classes)

    task, classes = load_classes("tumor, normal_tissue")
    assert task is None
    assert [(c.key, c.name) for c in classes] == [("tumor", "Tumor"), ("normal_tissue", "Normal tissue")]


@pytest.mark.parametrize("bad", ["a,a", "a,unsure", ""])
def test_bad_class_lists_are_rejected(bad):
    with pytest.raises(ValueError):
        load_classes(bad)


def test_slide_filter_and_payload(app):
    assert app.slide_list() == [{"slide_id": "s1", "reviewed": False}]
    payload = app.slide("s1")
    assert [c["cluster"] for c in payload["clusters"]] == [1, 2]
    assert all(Path(c["samples"]).exists() for c in payload["clusters"])
    with pytest.raises(KeyError):
        app.slide("s2")


def test_save_requires_every_cluster_and_known_classes(app):
    with pytest.raises(ValueError, match="every cluster"):
        app.save("s1", {"1": "fat"})
    with pytest.raises(ValueError, match="Unknown class"):
        app.save("s1", {"1": "fat", "2": "bone"})

    app.save("s1", {"2": UNSURE, "1": "metastasis"})
    saved = read_json(app.path)
    assert saved["task"] == "lymph_node_tissue"
    assert saved["slides"]["s1"]["clusters"] == {"1": "metastasis", "2": UNSURE}
    assert app.slide_list()[0]["reviewed"]
    assert app.slide("s1")["clusters"][0]["label"] == "metastasis"


def test_labelled_tiles_drop_unsure(app):
    app.save("s1", {"1": "metastasis", "2": UNSURE})
    tiles = labelled_tiles(app.layout, app.task)
    assert len(tiles) == 20
    assert set(tiles["label"]) == {"metastasis"}
    assert set(tiles["slide_id"]) == {"s1"}


def test_http_round_trip(app):
    server = serve(app, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "lymph_node_tissue" in page and "__CONFIG__" not in page
        assert json.loads(urllib.request.urlopen(base + "/api/slides").read())[0]["slide_id"] == "s1"

        request = urllib.request.Request(
            base + "/api/save",
            data=json.dumps({"slide_id": "s1", "labels": {"1": "fat", "2": "lymphoid"}}).encode(),
            headers={"Content-Type": "application/json"},
        )
        assert json.loads(urllib.request.urlopen(request).read()) == {"ok": True}

        outside = urllib.request.Request(base + "/asset?path=" + str(CONFIG))
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(outside)
    finally:
        server.shutdown()
        server.server_close()


def test_reference_images_are_offered_when_present(app):
    assert app.slide("s1")["reference"] is None
    qc = app.layout.slide("s1").qc_dir
    (qc / "reference_regions").mkdir(parents=True)
    (qc / "reference.png").write_bytes(b"png")
    (qc / "reference_regions" / "region_01.png").write_bytes(b"png")
    payload = app.slide("s1")
    assert payload["reference"].endswith("reference.png")
    assert [p.split("region_")[-1] for p in payload["regions"]] == ["01.png"]


def test_suggestions_are_offered_when_they_match_the_classes(app):
    out = app.layout.slide("s1").clusters_dir("fake")
    write_json(
        {
            "source": "test mask",
            "clusters": {
                "1": {"suggested": "metastasis", "composition": {"metastasis": 0.9, "lymphoid": 0.1}},
                "2": {"suggested": "tumour", "composition": {"tumour": 1.0}},
            },
        },
        out / "suggestions.json",
    )
    payload = app.slide("s1")
    assert payload["suggestion_source"] == "test mask"
    first, second = payload["clusters"]
    assert first["suggested"] == "metastasis" and first["composition"]["metastasis"] == 0.9
    assert second["suggested"] is None, "'tumour' is not a class of this review"
