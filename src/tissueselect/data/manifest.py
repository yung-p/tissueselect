"""The list of slides a run works on.

A manifest is a CSV with one row per slide:

    path,slide_id,mpp,group
    images/TCGA-A1-A0SK-DX1_xmin45749_ymin25055_MPP-0.2500.png,,0.25,TCGA-A1-A0SK
    /scans/case_02.svs,case_02,,case_02

Only `path` is required. Relative paths are resolved against the manifest's own folder, so a
manifest can sit next to the data and be moved with it.

- `slide_id`: folder name inside the run. Taken from the file name when empty.
- `mpp`: µm per level-0 pixel. Needed for plain images; scanner files carry their own.
- Any other column (`group`, a label, a site) is kept in `meta`. The classifier uses
  `group` to keep all slides of one patient on the same side of a cross-validation split.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .layout import slide_id_from_path


@dataclass(frozen=True)
class SlideRecord:
    slide_id: str
    path: Path
    mpp: float | None = None
    meta: dict[str, str] = field(default_factory=dict)


def _check_unique(records: list[SlideRecord]) -> list[SlideRecord]:
    duplicates = [slide_id for slide_id, n in Counter(r.slide_id for r in records).items() if n > 1]
    if duplicates:
        raise ValueError(f"Duplicate slide_id values, set them explicitly in the manifest: {duplicates}")
    return records


def load_manifest(path: str | Path) -> list[SlideRecord]:
    """Read a manifest CSV into slide records."""
    path = Path(path)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "path" not in df.columns:
        raise ValueError(f"{path} needs a 'path' column, found {list(df.columns)}")

    records = []
    for row in df.to_dict("records"):
        slide_path = Path(row.pop("path").strip())
        if not slide_path.is_absolute():
            slide_path = path.parent / slide_path
        slide_id = row.pop("slide_id", "").strip() or slide_id_from_path(slide_path)
        mpp = row.pop("mpp", "").strip()
        records.append(SlideRecord(slide_id, slide_path, float(mpp) if mpp else None, row))
    return _check_unique(records)


def manifest_from_folder(
    folder: str | Path, pattern: str = "*", mpp: float | None = None
) -> list[SlideRecord]:
    """One record per file in `folder` matching `pattern`, e.g. `*.png` or `**/*.svs`."""
    paths = sorted(p for p in Path(folder).glob(pattern) if p.is_file())
    return _check_unique([SlideRecord(slide_id_from_path(p), p, mpp) for p in paths])


def save_manifest(records: list[SlideRecord], path: str | Path) -> Path:
    """Write records as a manifest CSV. Paths inside the manifest's folder are stored relative."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    root = path.parent.resolve()
    rows = []
    for r in records:
        slide_path = r.path.resolve()
        stored = slide_path.relative_to(root) if slide_path.is_relative_to(root) else slide_path
        rows.append({"path": stored.as_posix(), "slide_id": r.slide_id, "mpp": r.mpp, **r.meta})
    pd.DataFrame(rows).to_csv(path, index=False)
    return path
