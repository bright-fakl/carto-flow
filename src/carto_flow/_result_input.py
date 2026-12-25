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

__all__ = ["CartogramInput", "read_input", "sphere_map", "state_polygons", "uncrossed"]


@dataclass(frozen=True)
class CartogramInput:
    """The input of a cartogram.

    Attributes
    ----------
    frame : GeoDataFrame
        The table passed in, or ``result.to_geodataframe()``, in the coordinate system of the input of the result.
    computed : GeoDataFrame or None
        The regions in the coordinates that the result was computed in (on the sphere: longitude and latitude with
        points along the shortest paths), where the call continues in them and they differ from *frame*.
    resolution : Resolution or None
        The coordinates of the result, in which ``"auto"`` continues, as does ``"sphere"`` for a result of the sphere.
        None to choose them from *frame* and the argument.
    landmarks : dict or None
        The landmarks of the result, where the result left them.
    state : State or None
        On the sphere, the map of the result: its points and borders, with the areas of its rings. *computed* has the
        polygons of this map, so a method that needs a map takes it from here and does not read the polygons.
    """

    frame: Any
    computed: gpd.GeoDataFrame | None = None
    resolution: Resolution | None = None
    landmarks: dict[str, gpd.GeoDataFrame] | None = None
    state: Any = None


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
    from .geo_utils.projection import Resolution, resolve_projection

    result: Any = data.last if isinstance(data, CartogramWorkflow) else data
    frame = result.to_geodataframe()
    landmarks = getattr(result, "landmarks", None) or None
    resolution = getattr(result, "_resolution", None)
    asked = projection if isinstance(projection, str) else None
    if asked not in ("auto", "sphere"):
        return CartogramInput(frame, landmarks=landmarks)
    state = _sphere_state(result)
    if state is not None:
        if not isinstance(resolution, Resolution):
            resolution = resolve_projection(frame, "sphere")
        computed = frame.set_geometry(state_polygons(state), crs="EPSG:4326")
        return CartogramInput(frame, computed, resolution, landmarks, state)
    if asked == "sphere" or not isinstance(resolution, Resolution):
        return CartogramInput(frame, landmarks=landmarks)
    computed = None
    if resolution.reprojected and hasattr(result, "_computed_geodataframe"):
        # without the computed table, the polygons of the result are projected again
        computed = result._computed_geodataframe().set_crs(resolution.crs, allow_override=True)
    return CartogramInput(frame, computed, resolution, landmarks)


def sphere_map(result: Any) -> Any:
    """The map of a result of the sphere (:class:`~carto_flow._map.map.Map`): that of a flow cartogram or of a
    compaction. None for a result of the plane and for one without a map.
    """
    state = getattr(getattr(result, "best", None), "_state", None)
    if state is not None:
        return state.map() if state.on_sphere else None
    map_ = getattr(result, "_map", None)
    if map_ is None:
        return None
    from ._map import sphere

    return map_ if map_.surface is sphere else None


def _sphere_state(result: Any) -> Any:
    """:func:`sphere_map` as a state, with the areas of its rings."""
    state = getattr(getattr(result, "best", None), "_state", None)
    if state is not None:
        return state if state.on_sphere else None
    map_ = sphere_map(result)
    if map_ is None:
        return None
    from .flow_cartogram._regions import SphereRegions
    from .flow_cartogram._state import State

    return State.of(SphereRegions.from_map(map_))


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
