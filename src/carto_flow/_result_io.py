"""JSON form of the tables, geometries and projections of the Voronoi and noncontiguous results (``save`` and ``load``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyproj

from .symbol_cartogram._table_values import _decode, _decode_index, _encode, _encode_index

if TYPE_CHECKING:
    import geopandas as gpd


def geometries_data(geometries: Any) -> list:
    return [None if g is None else g.__geo_interface__ for g in geometries]


def geometries_from(data: list) -> np.ndarray:
    from shapely.geometry import shape

    out = np.empty(len(data), dtype=object)
    out[:] = [None if g is None else shape(g) for g in data]
    return out


def crs_data(crs: Any) -> str | None:
    return None if crs is None else pyproj.CRS.from_user_input(crs).to_wkt()


def frame_data(frame: gpd.GeoDataFrame | None) -> dict | None:
    if frame is None:
        return None
    name = frame.geometry.name
    columns = [c for c in frame.columns if c != name]
    return {
        **_encode_index(frame.index),
        "crs": crs_data(frame.crs),
        "geometry_column": name,
        "column_order": list(frame.columns),
        "records": [{k: _encode(v) for k, v in row.items()} for row in frame[columns].to_dict(orient="records")],
        "geometries": geometries_data(frame.geometry),
    }


def frame_from(data: dict | None) -> gpd.GeoDataFrame | None:
    if data is None:
        return None
    import geopandas as gpd
    import pandas as pd

    geometries = geometries_from(data["geometries"])
    index = _decode_index(data, len(geometries))
    records = [{k: _decode(v) for k, v in row.items()} for row in data["records"]]
    table = pd.DataFrame(records, index=range(len(geometries)))
    table.index = index
    table[data["geometry_column"]] = gpd.GeoSeries(geometries, index=index)
    return gpd.GeoDataFrame(table[data["column_order"]], geometry=data["geometry_column"], crs=data["crs"])


def frame_sets_data(frames: dict[str, gpd.GeoDataFrame] | None) -> dict | None:
    """Named frames, such as landmarks, as JSON values."""
    return None if frames is None else {name: frame_data(frame) for name, frame in frames.items()}


def frame_sets_from(data: dict | None) -> dict[str, gpd.GeoDataFrame] | None:
    return None if data is None else {name: frame_from(frame) for name, frame in data.items()}


def write(path: str | Path, kind: str, data: dict) -> None:
    with open(path, "w") as f:
        json.dump({"type": kind, **data}, f)


def read(path: str | Path, kind: str) -> dict:
    with open(path) as f:
        data = json.load(f)
    found = data.get("type") if isinstance(data, dict) else None
    if found != kind:
        what = f"a saved {found}" if found else "not a file written by their save()"
        raise ValueError(f"{kind}.load reads files written by {kind}.save; {Path(path).name} is {what}.")
    return data
