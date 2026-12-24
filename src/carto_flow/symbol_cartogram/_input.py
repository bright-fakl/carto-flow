"""The result of another cartogram as the input of a symbol cartogram."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
from numpy.typing import NDArray

from ..geo_utils.sphere import DEFAULT_DENSIFY

if TYPE_CHECKING:
    from ..geo_utils.projection import Resolution

__all__ = ["SymbolInput", "read_input"]


@dataclass(frozen=True)
class SymbolInput:
    """The input of a symbol cartogram.

    Attributes
    ----------
    frame : GeoDataFrame
        The table passed in, or ``result.to_geodataframe()``, in the coordinate system of the input of the result.
    computed : GeoDataFrame or None
        The regions in the coordinates that the result was computed in (on the sphere: longitude and latitude with
        points along the shortest paths), where ``"auto"`` continues in them and they differ from *frame*.
    resolution : Resolution or None
        The coordinates of the result, in which ``"auto"`` continues. None to choose them from *frame*.
    landmarks : dict or None
        The landmarks of the result.
    """

    frame: Any
    computed: gpd.GeoDataFrame | None = None
    resolution: Resolution | None = None
    landmarks: dict[str, gpd.GeoDataFrame] | None = None


def _state_polygons(state: Any) -> NDArray[np.object_]:
    """A state of a flow cartogram on the sphere in longitude and latitude, with points along the shortest paths of
    its edges, at most 25 km apart in the equal-area plane of the sphere.
    """
    from .._map import cylinder
    from ..flow_cartogram._state import curve

    offsets = state.layout.ring_offsets
    xy = cylinder.unroll(cylinder.from_unit(state.coords), offsets, state.x0)
    pieces = np.ones(len(xy), dtype=np.int64)
    pieces[:-1] = np.maximum(np.ceil(np.linalg.norm(np.diff(xy, axis=0), axis=1) / DEFAULT_DENSIFY), 1)
    pieces[offsets[1:] - 1] = 1  # no edge starts at the closing vertex of a ring
    return curve(state, pieces).lonlat_polygons()


def read_input(data: Any, projection: Any) -> SymbolInput:
    """The input of a symbol cartogram from a table or from a cartogram result."""
    if isinstance(data, gpd.GeoDataFrame) or not hasattr(data, "to_geodataframe"):
        return SymbolInput(data)

    from ..flow_cartogram.workflow import CartogramWorkflow
    from ..geo_utils.projection import Resolution

    result: Any = data.last if isinstance(data, CartogramWorkflow) else data
    frame = result.to_geodataframe()
    landmarks = getattr(result, "landmarks", None) or None
    resolution = getattr(result, "_resolution", None)
    if not (isinstance(projection, str) and projection == "auto") or not isinstance(resolution, Resolution):
        return SymbolInput(frame, landmarks=landmarks)
    computed = None
    if resolution.sphere:
        state = getattr(getattr(result, "best", None), "_state", None)
        if state is not None:
            computed = frame.set_geometry(_state_polygons(state), crs="EPSG:4326")
    elif resolution.reprojected and hasattr(result, "_computed_geodataframe"):
        # without the computed table, the polygons of the result are projected again
        computed = result._computed_geodataframe().set_crs(resolution.crs, allow_override=True)
    return SymbolInput(frame, computed, resolution, landmarks)
