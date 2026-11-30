import pandas as pd
import pytest

from tissueselect.data.io import read_json, read_table, write_json, write_table


@pytest.mark.parametrize("suffix", [".parquet", ".csv"])
def test_table_round_trip(tmp_path, suffix):
    df = pd.DataFrame({"tile_id": [0, 1], "slide_id": ["a", "b"]})
    path = write_table(df, tmp_path / "nested" / f"tiles{suffix}")
    pd.testing.assert_frame_equal(read_table(path), df)


def test_table_rejects_unknown_suffix(tmp_path):
    with pytest.raises(ValueError):
        write_table(pd.DataFrame(), tmp_path / "tiles.xlsx")


def test_json_round_trip_and_default(tmp_path):
    assert read_json(tmp_path / "missing.json", default={}) == {}
    path = write_json({"slides": {"a": 1}}, tmp_path / "x" / "notes.json")
    assert read_json(path) == {"slides": {"a": 1}}
