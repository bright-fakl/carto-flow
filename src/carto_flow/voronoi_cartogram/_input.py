"""The result of another cartogram as the input of the Voronoi cartogram."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ..geo_utils.sphere import DEFAULT_DENSIFY

if TYPE_CHECKING:
    import geopandas as gpd

    from ..geo_utils.projection import Resolution

__all__ = ["result_input", "result_landmarks", "state_polygons"]


def state_polygons(state: Any) -> NDArray[np.object_]:
    """A state of a flow cartogram on the sphere in longitude and latitude, with points along the shortest paths of
    its edges.

    The points of an edge are at most 25 km apart in the equal-area plane of the sphere, so they are denser at high
    latitudes, where straight lines in longitude and latitude are farther from shortest paths.
    """
    from .._map import cylinder
    from ..flow_cartogram._state import curve

    offsets = state.layout.ring_offsets
    xy = cylinder.unroll(cylinder.from_unit(state.coords), offsets, state.x0)
    pieces = np.ones(len(xy), dtype=np.int64)
    pieces[:-1] = np.maximum(np.ceil(np.linalg.norm(np.diff(xy, axis=0), axis=1) / DEFAULT_DENSIFY), 1)
    pieces[offsets[1:] - 1] = 1  # no edge starts at the closing vertex of a ring
    return curve(state, pieces).lonlat_polygons()


def result_input(result: Any, projection: Any) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame | None, Resolution | None]:
    """The regions of a cartogram result as input.

    Parameters
    ----------
    result : object with ``to_geodataframe``
        A cartogram result, or a ``CartogramWorkflow``.
    projection : object
        The ``projection`` argument of the call.

    Returns
    -------
    frame : GeoDataFrame
        ``result.to_geodataframe()``, in the coordinate system of the input of the result.
    computed : GeoDataFrame or None
        The regions in the coordinates that the result was computed in (on the sphere: longitude and latitude with
        points along the shortest paths), where *projection* is ``"auto"`` and they differ from *frame*.
    resolution : Resolution or None
        The coordinates of the result, in which ``"auto"`` continues. None to choose them from *frame*.
    """
    from ..geo_utils.projection import Resolution

    result = _last_result(result)
    frame = result.to_geodataframe()
    resolution = getattr(result, "_resolution", None)
    if not (isinstance(projection, str) and projection == "auto") or not isinstance(resolution, Resolution):
        return frame, None, None
    computed = None
    if resolution.sphere:
        state = getattr(getattr(result, "best", None), "_state", None)
        if state is not None:
            computed = frame.set_geometry(state_polygons(state), crs="EPSG:4326")
    elif resolution.reprojected:
        computed = result._computed_geodataframe().set_crs(resolution.crs, allow_override=True)
    return frame, computed, resolution


def result_landmarks(result: Any) -> dict[str, gpd.GeoDataFrame] | None:
    """The landmarks of a cartogram result, where the result left them; None without any.

    Sets with other geometries than points and polygons are left out with a ``UserWarning``.
    """
    landmarks = getattr(_last_result(result), "landmarks", None)
    if not isinstance(landmarks, Mapping):
        return None
    usable = {
        name: frame
        for name, frame in landmarks.items()
        if frame.geom_type.isin(["Point", "Polygon", "MultiPolygon"]).all()
    }
    if len(usable) < len(landmarks):
        left_out = ", ".join(repr(name) for name in landmarks if name not in usable)
        warnings.warn(
            f"the landmarks {left_out} of the result are not points or polygons, which the Voronoi cartogram cannot "
            "place; they are left out",
            UserWarning,
            stacklevel=3,
        )
    return usable or None


def _last_result(result: Any) -> Any:
    """The last result of a ``CartogramWorkflow``; another result as it is."""
    from ..flow_cartogram.workflow import CartogramWorkflow

    return result.last if isinstance(result, CartogramWorkflow) else result
