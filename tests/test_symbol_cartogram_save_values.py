"""SymbolCartogram.save() and load() keep index labels and column values that JSON has no type for."""

from __future__ import annotations

import datetime
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from carto_flow.symbol_cartogram import SymbolCartogram, create_symbol_cartogram

TIMES = pd.date_range("2020-01-01", periods=6)


def _round_trip(tmp_path, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    cartogram = create_symbol_cartogram(gdf, "v", layout="tiles", show_progress=False)
    path = tmp_path / "cartogram.json"
    cartogram.save(path)
    loaded = SymbolCartogram.load(path)
    loaded.to_geodataframe()
    return loaded._source_gdf


def _gdf() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"v": np.arange(1.0, 7.0)}, geometry=[box(i, 0, i + 1, 1) for i in range(6)], crs="EPSG:5070"
    )


@pytest.mark.parametrize(
    "values",
    [
        TIMES,
        TIMES.tz_localize("Europe/Amsterdam") + pd.Timedelta(days=87),
        [TIMES[0], pd.NaT, *TIMES[2:]],
        [datetime.date(2020, 1, 1)] * 6,
        TIMES - TIMES[0],
    ],
    ids=["datetime", "time zone", "missing time", "date", "timedelta"],
)
def test_column_values_are_kept(tmp_path, values):
    gdf = _gdf().assign(d=values)
    loaded = _round_trip(tmp_path, gdf)
    pd.testing.assert_series_equal(loaded["d"], gdf["d"], check_dtype=False)
    assert loaded["d"].dtype.kind == gdf["d"].dtype.kind


@pytest.mark.parametrize(
    "index",
    [
        TIMES.rename("day"),
        pd.period_range("2020-01", periods=6, freq="M"),
        pd.MultiIndex.from_arrays([list("aaabbb"), [1, 2, 3, 1, 2, 3]], names=["state", "number"]),
        pd.Index([(i, "x") for i in range(6)], tupleize_cols=False),
        pd.Index(list("abcdef"), name="code"),
    ],
    ids=["datetime", "period", "multiindex", "tuples", "named text"],
)
def test_index_labels_are_kept(tmp_path, index):
    gdf = _gdf().set_axis(index)
    loaded = _round_trip(tmp_path, gdf)
    assert loaded.index.tolist() == gdf.index.tolist()
    assert type(loaded.index) is type(gdf.index)
    assert list(loaded.index.names) == list(gdf.index.names)


def test_file_without_index_names_loads(tmp_path):
    cartogram = create_symbol_cartogram(_gdf(), "v", layout="tiles", show_progress=False)
    path = tmp_path / "cartogram.json"
    cartogram.save(path)
    data = json.loads(path.read_text())
    del data["source_index_names"], data["source_index_multi"]
    path.write_text(json.dumps(data))
    assert SymbolCartogram.load(path)._source_gdf.index.tolist() == list(range(6))
