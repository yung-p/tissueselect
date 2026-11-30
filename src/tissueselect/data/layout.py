"""Where every file of a run lives.

A run folder looks like this:

    <run>/
      config.yaml                      copy of the config the run was made with
      annotations/<task>.json          review decisions, one file per review task
      slides/<slide_id>/
        source.json                    where the slide came from
        tiles.parquet                  one row per kept tile
        tiles/<tile_set>/              tile images ("raw", or e.g. "macenko")
        qc/                            thumbnail, tissue mask, tile overlay
        features/<encoder>/<tile_set>.npy
        clusters/<encoder>/<tile_set>/clustered_tiles.parquet

All other modules ask this one for paths instead of joining them by hand.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SlidePaths:
    """Paths inside one slide's folder."""

    root: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root))

    @property
    def slide_id(self) -> str:
        return self.root.name

    @property
    def source(self) -> Path:
        return self.root / "source.json"

    @property
    def tiles_table(self) -> Path:
        return self.root / "tiles.parquet"

    @property
    def qc_dir(self) -> Path:
        return self.root / "qc"

    def tiles_dir(self, tile_set: str = "raw") -> Path:
        return self.root / "tiles" / tile_set

    def features(self, encoder: str, tile_set: str = "raw") -> Path:
        return self.root / "features" / encoder / f"{tile_set}.npy"

    def clusters_dir(self, encoder: str, tile_set: str = "raw") -> Path:
        return self.root / "clusters" / encoder / tile_set

    def clustered_tiles(self, encoder: str, tile_set: str = "raw") -> Path:
        return self.clusters_dir(encoder, tile_set) / "clustered_tiles.parquet"


@dataclass(frozen=True)
class RunLayout:
    """Paths inside one run folder. `root` may be given as a string."""

    root: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root))

    @classmethod
    def create(cls, root: str | Path) -> RunLayout:
        layout = cls(Path(root))
        (layout.root / "slides").mkdir(parents=True, exist_ok=True)
        (layout.root / "annotations").mkdir(exist_ok=True)
        return layout

    @property
    def config(self) -> Path:
        return self.root / "config.yaml"

    def annotations(self, task: str) -> Path:
        return self.root / "annotations" / f"{task}.json"

    def slide(self, slide_id: str) -> SlidePaths:
        return SlidePaths(self.root / "slides" / slide_id)

    def slides(self) -> list[SlidePaths]:
        slides_dir = self.root / "slides"
        if not slides_dir.exists():
            return []
        return [SlidePaths(p) for p in sorted(slides_dir.iterdir()) if p.is_dir()]


def slide_id_from_path(path: str | Path) -> str:
    """Turn a slide file path into a folder-safe slide id: `C:\\scans\\case 01.svs` -> `case_01`."""
    name = Path(str(path).replace("\\", "/")).stem
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
