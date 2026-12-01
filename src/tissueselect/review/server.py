"""Serve the cluster review page and store the labels.

    python -m tissueselect.review --run D:/runs/camelyon16 \\
        --classes configs/classes/camelyon16_lymph_node.yaml --slides tumor_009,tumor_011

The classes come from a YAML file (name, colour and a hint per class, see `configs/classes/`) or
from a comma-separated list. Every cluster gets one class or "unsure"; unsure clusters are left
out of training. Labels are saved per task in `annotations/<task>.json`:

    {"task": ..., "encoder": ..., "tile_set": ..., "classes": [...],
     "slides": {"<slide_id>": {"clusters": {"1": "fat", "2": "unsure", ...}, "saved_at": ...}}}

The server is the Python standard library only; it binds to localhost unless told otherwise.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, unquote, urlparse

import pandas as pd
import yaml

from ..data.io import read_json, read_table, write_json
from ..data.layout import RunLayout
from ..features.encoders import DEFAULT_ENCODER
from ..viz import PALETTE_HEX, palette

UNSURE = "unsure"
PAGE = Path(__file__).with_name("page.html")


@dataclass(frozen=True)
class TissueClass:
    key: str
    name: str
    colour: str
    hint: str = ""


def load_classes(spec: str | Path) -> tuple[str | None, list[TissueClass]]:
    """Classes from a YAML file, or from 'a,b,c'. Returns (task name from the file or None, classes)."""
    spec = str(spec)
    if spec.endswith((".yaml", ".yml")):
        data = yaml.safe_load(Path(spec).read_text(encoding="utf-8"))
        classes = [
            TissueClass(
                key,
                value.get("name", key),
                value.get("colour", PALETTE_HEX[i % len(PALETTE_HEX)]),
                " ".join(value.get("hint", "").split()),
            )
            for i, (key, value) in enumerate(data["classes"].items())
        ]
        task = data.get("task")
    else:
        keys = [k.strip() for k in spec.split(",") if k.strip()]
        colours = ["#{:02X}{:02X}{:02X}".format(*c) for c in palette(len(keys))]
        classes = [
            TissueClass(k, k.replace("_", " ").capitalize(), c) for k, c in zip(keys, colours, strict=True)
        ]
        task = None
    keys = [c.key for c in classes]
    if not keys or len(set(keys)) != len(keys) or UNSURE in keys:
        raise ValueError(f"Classes must be unique, non-empty and not {UNSURE!r}: {keys}")
    return task, classes


class ReviewApp:
    """Everything the page needs, without the HTTP part, so it can be tested directly."""

    def __init__(
        self,
        layout: RunLayout,
        classes: list[TissueClass],
        task: str,
        encoder: str = DEFAULT_ENCODER,
        tile_set: str = "raw",
        slides: list[str] | None = None,
    ):
        self.layout = layout
        self.classes = classes
        self.task = task
        self.encoder = encoder
        self.tile_set = tile_set
        self.only = set(slides) if slides else None
        self.path = layout.annotations(task)
        self.lock = Lock()

    def _annotations(self) -> dict:
        return read_json(self.path, default={"slides": {}})

    def slide_ids(self) -> list[str]:
        ids = [
            s.slide_id
            for s in self.layout.slides()
            if s.clustered_tiles(self.encoder, self.tile_set).exists()
        ]
        return [i for i in ids if self.only is None or i in self.only]

    def slide_list(self) -> list[dict]:
        done = self._annotations()["slides"]
        return [{"slide_id": i, "reviewed": i in done} for i in self.slide_ids()]

    def slide(self, slide_id: str) -> dict:
        if slide_id not in self.slide_ids():
            raise KeyError(slide_id)
        paths = self.layout.slide(slide_id)
        out = paths.clusters_dir(self.encoder, self.tile_set)
        sizes = read_table(out / "clustered_tiles.parquet")["cluster"].value_counts().sort_index()
        colours = ["#{:02X}{:02X}{:02X}".format(*c) for c in palette(int(sizes.index.max()))]
        saved = self._annotations()["slides"].get(slide_id, {}).get("clusters", {})
        # Optional guided mode: suggestions.json from a dataset module (e.g. camelyon16.suggest_from_mask).
        # A suggestion is only pre-filled when it names one of this review's classes.
        guide = read_json(out / "suggestions.json", default={"clusters": {}})
        allowed = {c.key for c in self.classes} | {UNSURE}

        def suggestion(cluster: int) -> dict:
            entry = guide["clusters"].get(str(cluster), {})
            suggested = entry.get("suggested")
            return {
                "suggested": suggested if suggested in allowed else None,
                "composition": entry.get("composition"),
            }

        return {
            "slide_id": slide_id,
            "suggestion_source": guide.get("source"),
            "overlay": str(out / "cluster_overlay.png"),
            "thumbnail": str(paths.qc_dir / "thumbnail.png"),
            # Optional ground-truth pictures from a dataset module, e.g. camelyon16.render_reference.
            "reference": str(ref) if (ref := paths.qc_dir / "reference.png").exists() else None,
            "regions": [str(p) for p in sorted((paths.qc_dir / "reference_regions").glob("region_*.png"))],
            "clusters": [
                {
                    "cluster": int(c),
                    "tiles": int(n),
                    "colour": colours[int(c) - 1],
                    "samples": str(out / "samples" / f"cluster_{int(c):02d}.jpg"),
                    "label": saved.get(str(int(c))),
                    **suggestion(int(c)),
                }
                for c, n in sizes.items()
            ],
        }

    def save(self, slide_id: str, labels: dict[str, str]) -> None:
        expected = {str(c["cluster"]) for c in self.slide(slide_id)["clusters"]}
        allowed = {c.key for c in self.classes} | {UNSURE}
        if set(labels) != expected:
            raise ValueError("Give every cluster a class (or unsure) before saving")
        if not all(value in allowed for value in labels.values()):
            raise ValueError(f"Unknown class in {sorted(set(labels.values()) - allowed)}")
        with self.lock:
            data = self._annotations()
            data.update(
                task=self.task,
                encoder=self.encoder,
                tile_set=self.tile_set,
                classes=[c.key for c in self.classes],
            )
            data["slides"][slide_id] = {
                "clusters": dict(sorted(labels.items(), key=lambda kv: int(kv[0]))),
                "saved_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            tmp = self.path.with_suffix(".tmp")
            write_json(data, tmp)
            tmp.replace(self.path)

    def page(self) -> str:
        config = {"task": self.task, "classes": [asdict(c) for c in self.classes], "unsure": UNSURE}
        return PAGE.read_text(encoding="utf-8").replace("__CONFIG__", json.dumps(config))


def labelled_tiles(layout: RunLayout, task: str) -> pd.DataFrame:
    """Every tile of every reviewed slide with its cluster's label; unsure clusters are dropped."""
    data = read_json(layout.annotations(task), default=None)
    if data is None:
        raise FileNotFoundError(layout.annotations(task))
    frames = []
    for slide_id, entry in data["slides"].items():
        tiles = read_table(layout.slide(slide_id).clustered_tiles(data["encoder"], data["tile_set"]))
        tiles["slide_id"] = slide_id
        tiles["label"] = tiles["cluster"].astype(str).map(entry["clusters"])
        frames.append(tiles[tiles["label"].notna() & (tiles["label"] != UNSURE)])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def serve(app: ReviewApp, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    root = app.layout.root.resolve()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, value: object, status: int = 200) -> None:
            self._send(json.dumps(value).encode(), "application/json", status)

        def do_GET(self) -> None:
            url = urlparse(self.path)
            if url.path == "/":
                self._send(app.page().encode(), "text/html; charset=utf-8")
            elif url.path == "/api/slides":
                self._json(app.slide_list())
            elif url.path.startswith("/api/slide/"):
                try:
                    self._json(app.slide(unquote(url.path.removeprefix("/api/slide/"))))
                except KeyError:
                    self._json({"error": "unknown slide"}, 404)
            elif url.path == "/asset":
                path = Path(unquote(parse_qs(url.query).get("path", [""])[0])).resolve()
                if not path.is_relative_to(root) or not path.is_file():
                    self.send_error(404)
                    return
                self._send(
                    path.read_bytes(), mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                )
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/api/save":
                self.send_error(404)
                return
            try:
                payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                app.save(str(payload["slide_id"]), payload["labels"])
            except (KeyError, ValueError, TypeError) as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
                return
            self._json({"ok": True})

        def log_message(self, fmt: str, *args) -> None:
            pass

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tissueselect.review", description=__doc__.split("\n")[0])
    parser.add_argument("--run", required=True, help="run folder")
    parser.add_argument("--classes", required=True, help="YAML file (configs/classes/) or 'a,b,c'")
    parser.add_argument("--task", help="annotation name; defaults to the task in the YAML file")
    parser.add_argument("--slides", help="only these slide ids, comma-separated")
    parser.add_argument("--encoder", default=DEFAULT_ENCODER)
    parser.add_argument("--tile-set", default="raw")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    file_task, classes = load_classes(args.classes)
    task = args.task or file_task
    if not task:
        parser.error("--task is required when classes are given as a list")
    slides = [s.strip() for s in args.slides.split(",")] if args.slides else None
    app = ReviewApp(RunLayout(args.run), classes, task, args.encoder, args.tile_set, slides)
    if not app.slide_ids():
        parser.error(f"no clustered slides found in {args.run} for encoder {args.encoder}")
    missing = sorted(set(slides or []) - set(app.slide_ids()))
    if missing:
        parser.error(f"not clustered (or not in the run): {missing}")

    server = serve(app, args.host, args.port)
    print(f"Review '{task}': {len(app.slide_ids())} slides, classes {[c.key for c in classes]}")
    print(f"Labels are saved to {app.path}")
    print(f"Open http://localhost:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
