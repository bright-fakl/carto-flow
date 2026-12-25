"""The result of a cartogram as the input of another cartogram."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
from numpy.typing import NDArray

from .geo_utils.sphere import DEFAULT_DENSIFY
from .geo_utils.validity import collapsed_indices, invalid_indices, repair_polygons

if TYPE_CHECKING:
    from .geo_utils.projection import Resolution

__all__ = ["CartogramInput", "read_input", "state_polygons", "uncrossed"]


@dataclass(frozen=True)
class CartogramInput:
    """The input of a cartogram.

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
        The landmarks of the result, where the result left them.
    """

    frame: Any
    computed: gpd.GeoDataFrame | None = None
    resolution: Resolution | None = None
    landmarks: dict[str, gpd.GeoDataFrame] | None = None


def state_polygons(state: Any) -> NDArray[np.object_]:
    """A state of a flow cartogram on the sphere in longitude and latitude, with points along the shortest paths of
    its edges.

    The points of an edge are at most 25 km apart in the equal-area plane of the sphere, so they are denser at high
    latitudes, where straight lines in longitude and latitude are farther from shortest paths.
    """
    from ._map import cylinder
    from .flow_cartogram._state import curve

    offsets = state.layout.ring_offsets
    xy = cylinder.unroll(cylinder.from_unit(state.coords), offsets, state.x0)
    pieces = np.ones(len(xy), dtype=np.int64)
    pieces[:-1] = np.maximum(np.ceil(np.linalg.norm(np.diff(xy, axis=0), axis=1) / DEFAULT_DENSIFY), 1)
    pieces[offsets[1:] - 1] = 1  # no edge starts at the closing vertex of a ring
    return curve(state, pieces).lonlat_polygons()


def read_input(data: Any, projection: Any) -> CartogramInput:
    """The input of a cartogram from a table or from a cartogram result.

    Parameters
    ----------
    data : GeoDataFrame or object with ``to_geodataframe``
        A table, a cartogram result, or a ``CartogramWorkflow`` (its last result). Anything else is passed on as the
        table.
    projection : object
        The ``projection`` argument of the call.
    """
    if isinstance(data, gpd.GeoDataFrame) or not hasattr(data, "to_geodataframe"):
        return CartogramInput(data)

    from .flow_cartogram.workflow import CartogramWorkflow
    from .geo_utils.projection import Resolution

    result: Any = data.last if isinstance(data, CartogramWorkflow) else data
    frame = result.to_geodataframe()
    landmarks = getattr(result, "landmarks", None) or None
    resolution = getattr(result, "_resolution", None)
    if not (isinstance(projection, str) and projection == "auto") or not isinstance(resolution, Resolution):
        return CartogramInput(frame, landmarks=landmarks)
    computed = None
    if resolution.sphere:
        state = getattr(getattr(result, "best", None), "_state", None)
        if state is not None:
            computed = frame.set_geometry(state_polygons(state), crs="EPSG:4326")
    elif resolution.reprojected and hasattr(result, "_computed_geodataframe"):
        # without the computed table, the polygons of the result are projected again
        computed = result._computed_geodataframe().set_crs(resolution.crs, allow_override=True)
    return CartogramInput(frame, computed, resolution, landmarks)


def uncrossed(method: str, *frames: gpd.GeoDataFrame | None) -> list[gpd.GeoDataFrame | None]:
    """The regions of a result as valid polygons.

    The outline of a region of a flow cartogram can cross itself. Such a region is replaced by the area inside its
    outline, with one ``UserWarning`` that names the rows; *method* is how the warning names the caller. A region
    collapsed to a point stays as it is, as does a frame that is None.
    """
    out: list[gpd.GeoDataFrame | None] = []
    rows: dict[Any, None] = {}
    for frame in frames:
        if frame is not None:
            geometries = list(frame.geometry)
            crossed = np.setdiff1d(invalid_indices(geometries), collapsed_indices(geometries))
            if len(crossed):
                rows.update(dict.fromkeys(frame.index[crossed].tolist()))
                repaired = repair_polygons(geometries, crossed)
                frame = frame.copy()
                frame[frame.geometry.name] = gpd.GeoSeries(repaired, index=frame.index, crs=frame.crs)
        out.append(frame)
    if rows:
        warnings.warn(
            f"the outlines of rows {list(rows)[:5]!r} of the result are not valid polygons; {method} takes the area "
            "inside them",
            UserWarning,
            stacklevel=3,
        )
    return out
