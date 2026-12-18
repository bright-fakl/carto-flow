"""Colors that say where a region is on a map."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import shapely
from matplotlib.colors import to_hex, to_rgb

__all__ = ["position_colors"]

# Southwest, southeast, northwest and northeast
_CORNERS = ("#3a0ca3", "#d00000", "#00b4d8", "#ffba08")

# Linear sRGB to the cone responses of Oklab, and their cube roots to Oklab (Ottosson 2020)
_TO_CONES = np.array([
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
])
_TO_OKLAB = np.array([
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
])


def _oklab(colors: Sequence[Any]) -> np.ndarray:
    rgb = np.array([to_rgb(c) for c in colors])
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return np.cbrt(linear @ _TO_CONES.T) @ _TO_OKLAB.T


def _srgb(lab: np.ndarray) -> np.ndarray:
    linear = (lab @ np.linalg.inv(_TO_OKLAB).T) ** 3 @ np.linalg.inv(_TO_CONES).T
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)


def _within_extent(xy: np.ndarray) -> np.ndarray:
    """Each coordinate from 0 at its smallest value to 1 at its largest, 0.5 where all are equal."""
    span = np.ptp(xy, axis=0)
    return np.where(span > 0, (xy - xy.min(axis=0)) / np.where(span > 0, span, 1.0), 0.5)


def position_colors(data: Any, by: Any = None, corners: Sequence[Any] = _CORNERS) -> pd.Series:
    """
    Give every region a color that says where it is.

    The color of a region is blended from four corner colors according to where a point inside the region lies
    between the westernmost and easternmost, and the southernmost and northernmost, of these points. Nearby
    regions get nearly the same color. Stored as a column of the input before a cartogram is made of it, the
    colors stay with their rows and show in the cartogram where each region went.

    Parameters
    ----------
    data : GeoDataFrame, GeoSeries or sequence of geometries
        The regions, in any coordinate system.
    by : str or array-like, optional
        A column of ``data``, or one label per region. The regions of each label are colored on their own, with
        the full range of colors, to show the arrangement within a group.
    corners : sequence of 4 colors, optional
        The colors of the southwest, southeast, northwest and northeast, as anything matplotlib accepts. They
        are blended in the Oklab color space, where equal steps look about equally large.

    Returns
    -------
    pandas.Series
        One hex color per region, with the index of ``data``.

    Examples
    --------
    >>> from shapely.geometry import box
    >>> from carto_flow import position_colors
    >>> squares = [box(0, 0, 1, 1), box(1, 0, 2, 1), box(0, 1, 1, 2), box(1, 1, 2, 2)]
    >>> position_colors(squares, corners=["black", "red", "blue", "white"]).tolist()
    ['#000000', '#ff0000', '#0000ff', '#ffffff']
    """
    geometry = data.geometry if hasattr(data, "geometry") else data
    index = geometry.index if isinstance(geometry, (pd.Series, pd.DataFrame)) else None
    geometries = np.asarray(geometry, dtype=object)
    if len(corners) != 4:
        raise ValueError(f"corners must hold 4 colors, got {len(corners)}")
    empty = shapely.is_missing(geometries) | shapely.is_empty(geometries)
    if empty.any():
        raise ValueError(f"data has no geometry at positions {np.flatnonzero(empty).tolist()[:10]}")

    xy = shapely.get_coordinates(shapely.point_on_surface(geometries))
    if by is None:
        position = _within_extent(xy) if len(xy) else xy
    else:
        labels = np.asarray(data[by] if isinstance(by, str) else by)
        if len(labels) != len(geometries):
            raise ValueError(f"by must hold one label per region, got {len(labels)} for {len(geometries)}")
        if pd.isna(labels).any():
            raise ValueError("by has no label for some regions")
        position = np.empty_like(xy)
        for rows in pd.Series(labels).groupby(labels).indices.values():
            position[rows] = _within_extent(xy[rows])

    x, y = position[:, :1], position[:, 1:]
    southwest, southeast, northwest, northeast = _oklab(corners)
    lab = (1 - y) * ((1 - x) * southwest + x * southeast) + y * ((1 - x) * northwest + x * northeast)
    return pd.Series([to_hex(c) for c in _srgb(lab)], index=index, name="color", dtype=object)
