"""Landmarks as named sets.

The cartogram functions take ``landmarks`` as a dict of named GeoDataFrames and return a dict with the same names.
Internally the geometries of all sets are one array, in the order of the dict. A set whose name starts with an
underscore is transient: it is mapped like the others, but it is not stored in the history of a run.
"""

from collections.abc import Mapping
from typing import Any

import geopandas as gpd
import numpy as np

from .sphere import to_lonlat

__all__ = [
    "check_sets",
    "is_transient",
    "join_geometries",
    "landmark_sets_to_lonlat",
    "set_slices",
    "split_geometries",
]


def check_sets(landmarks: Any) -> dict[str, gpd.GeoDataFrame] | None:
    """``landmarks`` as a dict, or None without any. Raises unless it maps names to GeoDataFrames."""
    if landmarks is None:
        return None
    if not isinstance(landmarks, Mapping):
        raise TypeError(
            f"landmarks must be a dict of named GeoDataFrames, not a {type(landmarks).__name__}; "
            "for example landmarks={'cities': cities}"
        )
    for name, frame in landmarks.items():
        if not isinstance(name, str):
            raise TypeError(f"the names of landmarks must be strings, not {name!r}")
        if not isinstance(frame, gpd.GeoDataFrame):
            raise TypeError(f"landmarks[{name!r}] must be a GeoDataFrame, not a {type(frame).__name__}")
    return dict(landmarks) or None


def is_transient(name: str) -> bool:
    """Whether the set of this name is left out of the history of a run."""
    return name.startswith("_")


def set_slices(sets: Mapping[str, gpd.GeoDataFrame]) -> dict[str, slice]:
    """The rows of every set in the joined array."""
    stops = np.cumsum([len(frame) for frame in sets.values()]).tolist()
    return {name: slice(stop - len(frame), stop) for (name, frame), stop in zip(sets.items(), stops, strict=True)}


def join_geometries(sets: Mapping[str, gpd.GeoDataFrame]) -> Any:
    """The geometries of all sets as one array."""
    return np.concatenate([np.asarray(frame.geometry.values, dtype=object) for frame in sets.values()])


def split_geometries(sets: Mapping[str, gpd.GeoDataFrame], geometries: Any) -> dict[str, gpd.GeoDataFrame]:
    """A copy of every set with its part of the joined ``geometries``, in the coordinate system of the set."""
    values = np.asarray(geometries, dtype=object)
    out = {}
    for name, rows in set_slices(sets).items():
        frame = sets[name].copy()
        column = frame.geometry.name
        frame[column] = gpd.GeoSeries(values[rows], index=frame.index, crs=frame.crs)
        out[name] = frame
    return out


def landmark_sets_to_lonlat(sets: Mapping[str, gpd.GeoDataFrame], crs: Any) -> dict[str, gpd.GeoDataFrame]:
    """Every set in longitude and latitude, in the geographic coordinate system ``crs``.

    Projected sets are converted; a set without a coordinate system is taken to be in longitude and latitude.
    """
    out = {}
    for name, frame in sets.items():
        if frame.crs is None:
            out[name] = frame.set_crs(crs)
        else:
            out[name] = to_lonlat(frame) if frame.crs.is_projected else frame.to_crs(crs)
    return out
