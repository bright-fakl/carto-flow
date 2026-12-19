"""
The ``projection=`` argument of the cartogram functions: which coordinates a cartogram is computed in.

:func:`resolve_projection` turns the argument and the data into a :class:`Resolution`, which converts the input to
the coordinates of the computation (:meth:`~Resolution.forward`) and the results back to the coordinate system of the
input (:meth:`~Resolution.backward`).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray

from .sphere import DEFAULT_DENSIFY, _Inverse, _OutsideProjection, _unit_vectors, area_distortion, to_lonlat
from .validity import _AREA_DISTORTION_WARNING

__all__ = ["Resolution", "resolve_projection"]

#: With ``"auto"``, data within a cap of this radius (degrees) is projected around the middle of the cap; larger data
#: uses the sphere.
SPHERE_RADIUS = 80.0

#: What an error about shapes beyond the outline of a map adds to the rows.
_NO_POSITION = (
    "Results are returned in the coordinate system of the input, and shapes beyond the outline of the map have none "
    "there. Methods with a sphere mode avoid this with projection='sphere'."
)

#: Grid (meters) on which the two sides of a region split at longitude 180 are joined.
_SEAM_GRID = 1.0


@dataclass(frozen=True)
class Resolution:
    """The coordinates of a computation.

    Attributes
    ----------
    sphere : bool
        The method for the sphere is used.
    crs : pyproj.CRS or None
        The projection that the planar method runs in; None on the sphere and for data without a coordinate system.
    input_crs : pyproj.CRS or None
        The coordinate system of the input, which results are returned in.
    """

    sphere: bool
    crs: pyproj.CRS | None
    input_crs: pyproj.CRS | None

    @property
    def used(self) -> Any:
        """What a result records as its ``projection``: ``"sphere"``, a CRS, or None."""
        return "sphere" if self.sphere else self.crs

    @property
    def reprojected(self) -> bool:
        """Whether the computation runs in another coordinate system than the input's."""
        return not self.sphere and self.crs is not None and self.crs != self.input_crs

    def forward(self, data: Any) -> Any:
        """A GeoDataFrame or GeoSeries in the coordinates of the computation (unchanged on the sphere).

        Vertices are added along long edges, so that :meth:`backward` can convert vertex by vertex and a region keeps
        its area on the earth.
        """
        if data is None or self.crs is None or not self.reprojected:
            return data
        if data.crs is None:
            data = data.set_crs(self.input_crs)
        out = data.to_crs(self.crs)
        if data.geom_type.isin(["Point", "MultiPoint"]).all():
            return out
        if data.crs.is_geographic:
            out = _join_at_180(data, out)
        geometries = np.asarray(out.geometry.values, dtype=object).copy()
        # a polygon collapsed to a point has no edges
        edges = ~((shapely.area(geometries) == 0) & (shapely.length(geometries) == 0))
        edges &= ~shapely.is_missing(geometries)
        unit = self.crs.axis_info[0].unit_conversion_factor
        # The vertices added to an edge that two regions share differ by rounding errors between the two; rounding the
        # coordinates to millimeters makes them equal again.
        geometries[edges] = _snap_to_grid(shapely.segmentize(geometries[edges], DEFAULT_DENSIFY / unit), 0.001 / unit)
        return _with_geometries(out, geometries)

    def backward(self, data: Any) -> Any:
        """A GeoDataFrame or GeoSeries in the coordinates of the computation, in the coordinate system of the input.

        Polygons are split at longitude 180 where the input system is longitude and latitude.

        Raises
        ------
        ValueError
            If polygons reach beyond the outline of the map of the computation, so that they have no coordinates in
            the input system.
        """
        if data is None or self.input_crs is None:
            return data
        if self.sphere:  # the sphere methods return longitude and latitude
            return data if self.input_crs.is_geographic else data.to_crs(self.input_crs)
        if not self.reprojected:
            return data
        if data.geom_type.isin(["Point", "MultiPoint"]).all():
            return data.to_crs(self.input_crs)
        try:
            return to_lonlat(data, densify=None).to_crs(self.input_crs)
        except _OutsideProjection as error:
            raise ValueError(f"{error}. {_NO_POSITION}") from None


def warn_off_the_map(geometries: Any, crs: Any, stacklevel: int = 3) -> None:
    """Warn if shapes computed in the projection *crs* reach beyond the area that it covers.

    Such shapes are numbers in the plane of the map, not places on the earth. Nothing is done for data without a
    projection.
    """
    if geometries is None or crs is None or not pyproj.CRS(crs).is_projected:
        return
    coordinates, shape = shapely.get_coordinates(np.asarray(geometries, dtype=object), return_index=True)
    finite = np.isfinite(coordinates).all(axis=1)
    coordinates, shape = coordinates[finite], shape[finite]
    off = ~_Inverse(pyproj.CRS(crs)).covers(coordinates)
    if off.any():
        warnings.warn(
            f"{len(np.unique(shape[off]))} shape(s) reach beyond the outline of the map of the projection "
            f"{pyproj.CRS(crs).name!r} and have no position on the earth. Methods with a sphere mode avoid this with "
            "projection='sphere'.",
            UserWarning,
            stacklevel=stacklevel,
        )


def measured_on_earth(projection: Any, frame: Any) -> bool:
    """Whether areas of a result have to be measured on the earth: it is not in the coordinates it was computed in."""
    if isinstance(projection, str):  # "sphere"
        return True
    return projection is not None and frame.crs != projection


def _snap_to_grid(geometries: NDArray, grid: float) -> NDArray:
    """Round the coordinates to multiples of *grid*, keeping valid polygons valid.

    Rounding can collapse a ring that is thinner than the grid. GEOS operations on such a polygon can fail or turn all
    of it into a line (``segmentize`` does), so the polygons that become invalid are repaired: collapsed holes and
    parts are removed.
    """
    geometries = np.asarray(geometries, dtype=object)
    snapped = shapely.transform(geometries, lambda coordinates: np.round(coordinates / grid) * grid)
    broken = shapely.is_valid(geometries) & ~shapely.is_valid(snapped)
    snapped[broken] = shapely.make_valid(snapped[broken], method="structure", keep_collapsed=False)
    return snapped


def _join_at_180(source: Any, projected: Any) -> Any:
    """Join, in *projected*, the parts of regions that *source* splits at longitude 180."""
    bounds = shapely.bounds(np.asarray(source.geometry.values, dtype=object))
    split = np.flatnonzero((bounds[:, 0] <= -180.0 + 1e-6) & (bounds[:, 2] >= 180.0 - 1e-6))
    if not len(split):
        return projected
    # all regions go to the grid, so that the joined ones still share their borders with the others
    unit = projected.crs.axis_info[0].unit_conversion_factor
    geometries = _snap_to_grid(projected.geometry.values, _SEAM_GRID / unit)
    # a tiny part can collapse on the grid; it has no edges and is dropped
    for i, geometry in enumerate(geometries):
        parts = shapely.get_parts(geometry)
        if len(parts) > 1 and (shapely.area(parts) == 0).any():
            geometries[i] = shapely.multipolygons(parts[shapely.area(parts) > 0])
    for i in split:
        parts = shapely.get_parts(shapely.make_valid(geometries[i]))
        parts = shapely.set_precision(parts[shapely.area(parts) > 0], _SEAM_GRID / unit)
        # without the grid size, which would also apply to vertices added later
        geometries[i] = shapely.set_precision(shapely.union_all(parts), 0)
    return _with_geometries(projected, geometries)


def _with_geometries(data: Any, geometries: NDArray) -> Any:
    """A copy of a GeoDataFrame or GeoSeries with other geometries."""
    import geopandas as gpd

    series = gpd.GeoSeries(geometries, index=data.index, crs=data.crs)
    if not hasattr(data, "set_geometry"):
        return series.rename(data.name)
    out = data.copy()
    out[data.geometry.name] = series
    return out


def _enclosing_cap(geometries: NDArray) -> tuple[float, float, float]:
    """Longitude, latitude and radius (degrees) of a small cap that holds all vertices."""
    coordinates = shapely.get_coordinates(geometries)
    coordinates = coordinates[np.isfinite(coordinates).all(axis=1)]
    if not len(coordinates):
        return 0.0, 0.0, 0.0
    points = _unit_vectors(coordinates[:, 0], coordinates[:, 1])
    center = points.mean(axis=0)
    center = center / np.linalg.norm(center) if np.linalg.norm(center) > 1e-12 else points[0]
    # Step towards the farthest point with shrinking steps; this approaches the smallest enclosing cap.
    best, smallest = center, -1.0
    for step in range(1, 201):
        cosines = points @ center
        farthest = int(np.argmin(cosines))
        if cosines[farthest] > smallest:
            best, smallest = center, float(cosines[farthest])
        center = center + (points[farthest] - center) / (step + 1)
        center = center / np.linalg.norm(center)
    x, y, z = best
    return (
        float(np.degrees(np.arctan2(y, x))),
        float(np.degrees(np.arctan2(z, np.hypot(x, y)))),
        float(np.degrees(np.arccos(np.clip(smallest, -1.0, 1.0)))),
    )


def _laea(lon: float, lat: float) -> pyproj.CRS:
    """A named Lambert azimuthal equal-area projection centered on a point."""
    definition = pyproj.CRS.from_proj4(
        f"+proj=laea +lat_0={lat} +lon_0={lon} +ellps=WGS84 +units=m +no_defs"
    ).to_json_dict()
    definition["name"] = f"Equal-area projection centered on longitude {lon}, latitude {lat}"
    return pyproj.CRS.from_json_dict(definition)


def _is_equal_area(geometries: NDArray, crs: pyproj.CRS) -> bool:
    if not crs.is_projected:
        return False
    distortion = area_distortion(geometries, crs)
    return not distortion > _AREA_DISTORTION_WARNING  # also when it cannot be measured


def resolve_projection(
    gdf: Any,
    projection: Any = "auto",
    *,
    unsupported: Sequence[str] = (),
    method: str = "this method",
    has_sphere: bool = True,
    stacklevel: int = 3,
) -> Resolution:
    """The coordinates in which a cartogram of *gdf* is computed.

    Parameters
    ----------
    gdf : GeoDataFrame
        The input regions.
    projection : "auto", None, "sphere" or an equal-area CRS
        The ``projection`` argument of the caller.
    unsupported : sequence of str
        Names of the given arguments and options that the sphere method does not support.
    method : str
        Name of the cartogram type, for messages.
    has_sphere : bool
        Whether the cartogram type has a method for the sphere.
    stacklevel : int
        ``stacklevel`` of the warning, counted from this function.
    """
    input_crs = getattr(gdf, "crs", None)
    if projection is None:
        return Resolution(False, input_crs, input_crs)
    if not has_sphere:
        reason = f"{method} has no method for the sphere"
    elif unsupported:
        reason = f"the sphere method of {method} does not support {', '.join(unsupported)}"
    else:
        reason = ""
    geometries = np.empty(0, dtype=object) if input_crs is None else np.asarray(gdf.geometry.values, dtype=object)

    if isinstance(projection, str) and projection == "sphere":
        if input_crs is None:
            raise ValueError("projection='sphere' needs input with a coordinate system")
        if reason:
            raise ValueError(f"projection='sphere': {reason}")
        return Resolution(True, None, input_crs)

    if not (isinstance(projection, str) and projection == "auto"):
        crs = pyproj.CRS.from_user_input(projection)
        if input_crs is None:
            raise ValueError("projection needs input with a coordinate system")
        present = geometries[~(shapely.is_missing(geometries) | shapely.is_empty(geometries))]
        if crs.is_geographic or not _is_equal_area(np.asarray(gdf.geometry.to_crs(crs).values, dtype=object), crs):
            raise ValueError(
                f"projection={crs.name!r} is not equal-area for these {len(present)} regions; pass an equal-area "
                "coordinate system, 'auto', or None to compute on the coordinates as given"
            )
        return Resolution(False, crs, input_crs)

    if input_crs is None or _is_equal_area(geometries, input_crs):
        return Resolution(False, input_crs, input_crs)

    lonlat = gdf.geometry.to_crs(input_crs.geodetic_crs) if input_crs.is_projected else gdf.geometry
    lon, lat, radius = _enclosing_cap(np.asarray(lonlat.values, dtype=object))
    if radius <= SPHERE_RADIUS:
        crs = _laea(round(lon, 3), round(lat, 3))
        _report(
            f"in a Lambert azimuthal equal-area projection centered on longitude {round(lon, 3)}, latitude "
            f"{round(lat, 3)}, because the input coordinates are not equal-area",
            stacklevel + 1,
        )
        return Resolution(False, crs, input_crs)
    wide = "because the data covers too much of the earth for one local projection"
    if not has_sphere:
        _report(f"in the Equal Earth projection (EPSG:8857), {wide} and {reason}", stacklevel + 1)
        return Resolution(False, pyproj.CRS.from_epsg(8857), input_crs)
    if reason:
        raise ValueError(
            f"projection='auto' computes this data on the sphere, {wide}, but {reason}. Leave that out, or pass "
            "projection=None (the coordinates as given) or an equal-area coordinate system."
        )
    _report(f"on the sphere, {wide}", stacklevel + 1)
    return Resolution(True, None, input_crs)


def _report(choice: str, stacklevel: int) -> None:
    """Warn about what ``"auto"`` chose, where that is not the coordinates as given."""
    warnings.warn(
        f"projection='auto': computing {choice}; results are in the coordinate system of the input. Pass projection= "
        "to choose: an equal-area coordinate system, 'sphere' or None.",
        UserWarning,
        stacklevel=stacklevel,
    )
