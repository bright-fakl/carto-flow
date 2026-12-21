"""Point input for the symbol layouts.

Point input is a step of its own, independent of the layouts. :func:`build_point_input` turns the points and the
boundary into a :class:`PointInput`: the positions (the points), the neighbor pairs (a graph of the points limited by
the boundary), the area the symbols cover (the area of the boundary) and a function that makes the polygons a layout
may need. A layout that reads polygons says so with its ``needs_point_polygons`` attribute; the kinds of polygon are
the functions of :data:`SHAPE_STRATEGIES`, which all have the signature ``(positions, radii, boundary) -> polygons``. Every kind has a version for the plane and one for the sphere
(``projection="sphere"``), where the positions and the boundary are in longitude and latitude and the neighbors and cells
follow great circles.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import shapely
from numpy.typing import NDArray

from ...geo_utils.plane import RADIUS, lonlat_to_plane, plane_to_lonlat, to_plane
from ...geo_utils.sphere import _unit_vectors, to_lonlat, wrap_longitudes

if TYPE_CHECKING:
    import geopandas as gpd

    from .base import Layout


@dataclass(frozen=True)
class PointInput:
    """Points and their boundary, prepared for the layouts.

    Attributes
    ----------
    positions : NDArray[np.floating]
        The points, shape (n, 2).
    adjacency : NDArray[np.floating]
        Neighbor pairs of the points, shape (n, n), binary and symmetric.
    total_area : float
        The area the symbols together cover: the area of the boundary.
    bounds : tuple[float, float, float, float]
        Extent of the boundary.
    boundary : shapely.Geometry
        The boundary.
    shapes : str or None
        Name of the kind of polygon in :data:`SHAPE_STRATEGIES` that is made for the points; None makes none.
    sphere : bool
        Whether the points are on the sphere. The positions, the bounds and the boundary are then in the cylindrical
        equal-area plane of the sphere, where areas are the areas on the earth, and the adjacency follows great circles.
    boundary_lonlat : shapely.Geometry or None
        On the sphere, the boundary in longitude and latitude from -180 to 180.
    """

    positions: NDArray[np.floating]
    adjacency: NDArray[np.floating]
    total_area: float
    bounds: tuple[float, float, float, float]
    boundary: shapely.Geometry
    shapes: str | None = None
    sphere: bool = False
    boundary_lonlat: shapely.Geometry | None = None

    def make_shapes(self, radii: NDArray[np.floating]) -> list | None:
        """Polygons of the points for the region *radii* (radius of the disk that has the area of a region), or None.

        On the sphere the polygons are returned in the plane of the sphere, like the regions of polygon input.
        """
        if self.shapes is None:
            return None
        strategy = SHAPE_STRATEGIES[self.shapes]
        if not self.sphere:
            return strategy.plane(self.positions, radii, self.boundary)
        polygons = strategy.sphere(plane_to_lonlat(self.positions), radii, self.boundary_lonlat)
        import geopandas as gpd

        return list(to_plane(gpd.GeoDataFrame(geometry=polygons, crs=4326)).geometry.values)


def is_point_input(gdf: gpd.GeoDataFrame) -> bool:
    """Whether the geometries of *gdf* are points. Raises for a mix of points and other geometries."""
    kinds = shapely.get_type_id(np.asarray(gdf.geometry.values, dtype=object))
    points = kinds == shapely.GeometryType.POINT
    if not points.any():
        return False
    if not points.all():
        raise ValueError(
            f"The input mixes {int(points.sum())} point(s) with {int((~points).sum())} other geometries; "
            "pass either points with a boundary, or polygons."
        )
    return True


def boundary_frame(boundary: Any, crs: Any) -> gpd.GeoDataFrame:
    """The *boundary* argument as a one-row GeoDataFrame in *crs*."""
    import geopandas as gpd_mod

    if isinstance(boundary, gpd_mod.GeoDataFrame):
        boundary = boundary.geometry
    if isinstance(boundary, gpd_mod.GeoSeries):
        if (boundary.crs is None) != (crs is None):
            raise ValueError("boundary and the points must both have a coordinate system, or neither")
        if crs is not None:
            boundary = boundary.to_crs(crs)
        geometry = shapely.union_all(np.asarray(boundary.values, dtype=object))
    else:
        geometry = boundary
    if not isinstance(geometry, shapely.Geometry) or geometry.geom_type not in ("Polygon", "MultiPolygon"):
        kind = getattr(geometry, "geom_type", type(geometry).__name__)
        raise ValueError(f"boundary must be a polygon or multipolygon, got {kind}")
    geometry = shapely.make_valid(geometry)
    if not geometry.area > 0:
        raise ValueError("boundary has no area")
    return gpd_mod.GeoDataFrame(geometry=[geometry], crs=crs)


def points_inside(points: NDArray[np.floating], boundary: shapely.Geometry) -> NDArray[np.bool_]:
    """Which of *points* lie in *boundary* or on its outline. Warns for the others, which are ignored."""
    inside = np.asarray(shapely.intersects_xy(boundary, points[:, 0], points[:, 1]), dtype=bool)
    if not inside.any():
        raise ValueError(f"None of the {len(points)} points lies inside the boundary")
    if not inside.all():
        warnings.warn(
            f"Ignoring {int((~inside).sum())} of {len(points)} points that lie outside the boundary",
            UserWarning,
            stacklevel=5,
        )
    return inside


#: The whole earth in longitude and latitude.
_EARTH = shapely.box(-180.0, -90.0, 180.0, 90.0)


def lonlat_boundary(boundary: gpd.GeoDataFrame | None) -> shapely.Geometry:
    """The boundary of :func:`boundary_frame` in longitude and latitude from -180 to 180; the whole earth for None."""
    if boundary is None:
        return _EARTH
    if boundary.crs is None:
        raise ValueError("projection='sphere' needs input with a coordinate system")
    lonlat = to_lonlat(boundary) if boundary.crs.is_projected else wrap_longitudes(boundary.to_crs(4326))
    return lonlat.geometry.iloc[0]


def lonlat_points(gdf: gpd.GeoDataFrame) -> NDArray[np.float64]:
    """Longitude from -180 to 180 and latitude of point geometries."""
    if gdf.crs is None:
        raise ValueError("projection='sphere' needs input with a coordinate system")
    xy = shapely.get_coordinates(np.asarray(gdf.geometry.to_crs(4326).values, dtype=object))
    outside = np.abs(xy[:, 0]) > 180.0
    xy[outside, 0] = (xy[outside, 0] + 180.0) % 360.0 - 180.0
    return xy


#: Angle in radians below which two points on the sphere count as being at the same location.
_SAME_LOCATION = 1e-6
#: Spacing in radians of the samples that test whether a great-circle arc lies in the boundary.
_ARC_STEP = np.radians(0.25)


def _spiral(seeds: NDArray, step: float) -> NDArray[np.float64]:
    """Offsets in the plane that move repeated rows of *seeds* (equal within *step*) apart on a small spiral."""
    _, inverse = np.unique(np.round(seeds / step), axis=0, return_inverse=True)
    out = np.zeros((len(seeds), 2))
    seen: dict[int, int] = {}
    for i, key in enumerate(np.asarray(inverse).ravel().tolist()):
        k = seen.get(key, 0)
        seen[key] = k + 1
        if k:
            angle = 2.399963229728653 * k
            out[i] = 4 * step * np.sqrt(k) * np.array([np.cos(angle), np.sin(angle)])
    return out


def point_cells_on_sphere(points: NDArray[np.floating], boundary: shapely.Geometry) -> list:
    """The part of *boundary* that is closest to each of *points* by great-circle distance, in the order of the points.

    Points and boundary are in longitude and latitude. The edges between two cells are great circles. Points at the
    same location get neighboring cells.
    """
    from ...voronoi_cartogram.sphere import _cells

    if len(points) == 1:
        return [boundary]
    vectors = _unit_vectors(points[:, 0], points[:, 1])
    offsets = _spiral(vectors, _SAME_LOCATION)
    repeated = offsets.any(axis=1)
    if repeated.any():
        # two directions along the sphere at every repeated point
        axis = np.where(np.abs(vectors[repeated, 2:]) < 0.9, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0])
        east = np.cross(axis, vectors[repeated])
        east /= np.linalg.norm(east, axis=1, keepdims=True)
        north = np.cross(vectors[repeated], east)
        vectors[repeated] += offsets[repeated, :1] * east + offsets[repeated, 1:] * north
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    shapely.prepare(boundary)
    return _cells(vectors, np.zeros(len(points)), boundary, derivative=False)[0]


def point_cells(points: NDArray[np.floating], boundary: shapely.Geometry) -> list:
    """The part of *boundary* that is closest to each of *points*, in the order of the points.

    The points lie in the boundary (see :func:`points_inside`). Points at the same location get neighboring cells.
    """
    n = len(points)
    minx, miny, maxx, maxy = boundary.bounds
    extent = max(maxx - minx, maxy - miny)
    eps = 1e-6 * extent

    # Coincident seeds have no Voronoi cells of their own: spread each repeat on a small spiral.
    seeds = np.asarray(points, dtype=float) + _spiral(np.asarray(points, dtype=float), eps)

    if n == 1:
        return [boundary]
    cells = shapely.get_parts(shapely.voronoi_polygons(shapely.multipoints(seeds), extend_to=boundary, ordered=True))
    clipped = shapely.make_valid(shapely.intersection(cells, boundary))
    out = []
    for cell in clipped:
        parts = [p for p in shapely.get_parts(cell) if p.geom_type == "Polygon" and p.area > 0]
        out.append(shapely.union_all(parts))
    return out


def _expand_graph(
    n: int, inverse: NDArray, pairs: NDArray, inside: NDArray[np.bool_], n_sites: int
) -> NDArray[np.floating]:
    """The matrix of the points from the edges *pairs* between locations that are *inside* the boundary.

    *inverse* gives the location of every point; points at one location are neighbors of each other and of the neighbors
    of the location.
    """
    adjacency: NDArray[np.float64] = np.zeros((n, n))
    if len(pairs):
        site_adj = np.zeros((n_sites, n_sites))
        site_adj[pairs[inside, 0], pairs[inside, 1]] = 1.0
        site_adj += site_adj.T
        adjacency = site_adj[np.ix_(inverse, inverse)]
    adjacency[inverse[:, None] == inverse[None, :]] = 1.0
    np.fill_diagonal(adjacency, 0.0)
    return adjacency


def neighbor_graph(positions: NDArray[np.floating], boundary: shapely.Geometry) -> NDArray[np.floating]:
    """Neighbor pairs of *positions*: the Gabriel graph, limited to edges that lie in *boundary*.

    Two points are neighbors when the disk that has the segment between them as its diameter contains no other point.
    The graph is a subgraph of the Delaunay triangulation. Points at the same location are neighbors of each other
    and of the neighbors of the first of them. Returns a symmetric 0/1 matrix.
    """
    from ...geo_utils.gabriel import gabriel_pairs

    n = len(positions)
    if n < 2:
        return np.zeros((n, n))
    # Representative of every location, the others are linked to it afterwards
    _, first, inverse = np.unique(np.round(positions, 12), axis=0, return_index=True, return_inverse=True)
    sites = positions[first]
    edges = gabriel_pairs(sites)
    pairs = np.array(sorted(edges), dtype=np.intp).reshape(-1, 2)
    lines = shapely.linestrings(np.stack([sites[pairs[:, 0]], sites[pairs[:, 1]]], axis=1))
    inside = np.asarray(shapely.covers(boundary, lines), dtype=bool)
    return _expand_graph(n, np.asarray(inverse).ravel(), pairs, inside, len(sites))


def _arcs_in(boundary: shapely.Geometry, vectors: NDArray, pairs: NDArray) -> NDArray[np.bool_]:
    """Which great-circle arcs between rows of *vectors* lie in *boundary* (longitude and latitude).

    An arc lies in the boundary when samples at 0.25 degrees along it, without its ends, do.
    """
    a, b = vectors[pairs[:, 0]], vectors[pairs[:, 1]]
    theta = np.arccos(np.clip(np.sum(a * b, axis=1), -1.0, 1.0))
    count = np.maximum(np.ceil(theta / _ARC_STEP).astype(np.intp) - 1, 1)
    edge = np.repeat(np.arange(len(pairs)), count)
    step = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    t = (step + 1) / (count[edge] + 1)
    angle, sine = theta[edge], np.sin(theta[edge])
    samples = (np.sin((1 - t) * angle) / sine)[:, None] * a[edge] + (np.sin(t * angle) / sine)[:, None] * b[edge]
    lon = np.degrees(np.arctan2(samples[:, 1], samples[:, 0]))
    lat = np.degrees(np.arcsin(np.clip(samples[:, 2] / np.linalg.norm(samples, axis=1), -1.0, 1.0)))
    outside = ~np.asarray(shapely.intersects_xy(boundary, lon, lat), dtype=bool)
    return np.bincount(edge, weights=outside, minlength=len(pairs)) == 0


def neighbor_graph_on_sphere(positions: NDArray[np.floating], boundary: shapely.Geometry) -> NDArray[np.floating]:
    """Neighbor pairs of *positions* in longitude and latitude: the Gabriel graph by great-circle distance in *boundary*.

    The edges are great-circle arcs, so points on either side of longitude 180 or of a pole are neighbors where
    their arc is shortest. An edge is kept when its arc lies in the boundary (in longitude and latitude from -180 to
    180). Points at the same location are neighbors of each other and of the neighbors of the first of them. Returns a
    symmetric 0/1 matrix.
    """
    from ...geo_utils.gabriel import gabriel_pairs_on_sphere

    n = len(positions)
    if n < 2:
        return np.zeros((n, n))
    vectors = _unit_vectors(positions[:, 0], positions[:, 1])
    _, first, inverse = np.unique(np.round(vectors / _SAME_LOCATION), axis=0, return_index=True, return_inverse=True)
    sites = vectors[first]
    pairs = np.array(sorted(gabriel_pairs_on_sphere(sites)), dtype=np.intp).reshape(-1, 2)
    shapely.prepare(boundary)
    inside = _arcs_in(boundary, sites, pairs) if len(pairs) else np.zeros(0, dtype=bool)
    return _expand_graph(n, np.asarray(inverse).ravel(), pairs, inside, len(sites))


def disk_shapes(positions: NDArray[np.floating], radii: NDArray[np.floating], boundary: shapely.Geometry) -> list:
    """A disk of the given radius around each position; its centroid is the position."""
    minx, miny, maxx, maxy = boundary.bounds
    floor = 1e-6 * max(maxx - minx, maxy - miny)  # a symbol without size still has a region
    return list(
        shapely.buffer(shapely.points(positions), np.maximum(np.asarray(radii, dtype=float), floor), quad_segs=16)
    )


def cell_shapes(positions: NDArray[np.floating], radii: NDArray[np.floating], boundary: shapely.Geometry) -> list:
    """The part of *boundary* that is closer to each position than to any other, whatever the radii."""
    return point_cells(positions, boundary)


def disk_shapes_on_sphere(
    positions: NDArray[np.floating], radii: NDArray[np.floating], boundary: shapely.Geometry
) -> list:
    """A spherical cap around each position (longitude and latitude) with the area of a circle of radius *radii* meters.

    The cap is the circle drawn in the equal-area projection centered on the position, as styled symbols are, and is
    split at longitude 180. Raises ``ValueError`` for a cap larger than a hemisphere.
    """
    from ._sphere import around

    floor = 1e-6 * RADIUS  # a symbol without size still has a region
    out = []
    for (lon, lat), radius in zip(np.asarray(positions, dtype=float), np.asarray(radii, dtype=float), strict=True):
        if radius > np.sqrt(2.0) * RADIUS:
            raise ValueError(
                "projection='sphere': a symbol covers more than a hemisphere; use smaller symbols or split the region"
            )
        out.append(around(shapely.Point(0.0, 0.0).buffer(max(radius, floor), quad_segs=16), lon, lat))
    return out


def cell_shapes_on_sphere(
    positions: NDArray[np.floating], radii: NDArray[np.floating], boundary: shapely.Geometry
) -> list:
    """The part of *boundary* closer along a great circle to each position than to any other, whatever the radii."""
    return point_cells_on_sphere(np.asarray(positions, dtype=float), boundary)


class ShapeStrategy(NamedTuple):
    """A kind of polygon for the points: one function for the plane, one for the sphere.

    Both take ``(positions, radii, boundary)`` and return one polygon per position. The sphere functions work in
    longitude and latitude; *radii* are in meters in both.
    """

    plane: Callable[..., list]
    sphere: Callable[..., list]


# Kinds of polygon for the points. A new kind is added here and is then a value of ``point_shapes`` for every layout
# that needs polygons, in the plane and on the sphere. The first is the default.
SHAPE_STRATEGIES: dict[str, ShapeStrategy] = {
    "cell": ShapeStrategy(cell_shapes, cell_shapes_on_sphere),
    "disk": ShapeStrategy(disk_shapes, disk_shapes_on_sphere),
}


def resolve_point_shapes(layout: Layout, option: str | None) -> str | None:
    """The kind of polygon to make for *layout*: None if it needs none, else *option* or the default kind.

    Raises ``ValueError`` for an *option* that is not a kind, and for an *option* with a layout that needs no polygons.
    """
    if not layout.needs_point_polygons:
        if option is not None:
            raise ValueError(
                f"point_shapes={option!r} has no effect: {type(layout).__name__} uses the positions and neighbors "
                "of the points only"
            )
        return None
    name = next(iter(SHAPE_STRATEGIES)) if option is None else option
    if name not in SHAPE_STRATEGIES:
        raise ValueError(f"Unknown point_shapes {name!r}; use one of: " + ", ".join(map(repr, SHAPE_STRATEGIES)))
    return name


def point_rows(
    gdf: gpd.GeoDataFrame, size: str | None, outline: shapely.Geometry, xy: NDArray[np.floating] | None = None
) -> tuple[NDArray[np.floating], NDArray[np.bool_]]:
    """Coordinates of the points of *gdf* and the rows to use: inside *outline* and, with *size*, with a value.

    *xy* are the coordinates of the points when they are not those of the geometries, for example longitude and
    latitude on the sphere. Warns about the rows that are left out.
    """
    if xy is None:
        xy = shapely.get_coordinates(np.asarray(gdf.geometry.values, dtype=object))
    keep = points_inside(xy, outline)
    if size is not None and size in gdf:
        missing = keep & gdf[size].isna().to_numpy()
        if missing.any():
            warnings.warn(f"Skipping {int(missing.sum())} rows with null values", UserWarning, stacklevel=5)
            keep &= ~missing
    return xy, keep


def build_point_input(
    positions: NDArray[np.floating], boundary: shapely.Geometry, shapes: str | None = None
) -> PointInput:
    """The :class:`PointInput` of *positions*, which lie in *boundary*."""
    if shapes is not None and shapes not in SHAPE_STRATEGIES:
        raise ValueError(f"Unknown point_shapes {shapes!r}; use one of: " + ", ".join(map(repr, SHAPE_STRATEGIES)))
    positions = np.asarray(positions, dtype=float)
    return PointInput(
        positions=positions,
        adjacency=neighbor_graph(positions, boundary),
        total_area=float(boundary.area),
        bounds=tuple(float(v) for v in boundary.bounds),  # type: ignore[arg-type]
        boundary=boundary,
        shapes=shapes,
    )


def build_sphere_point_input(
    positions: NDArray[np.floating], boundary: shapely.Geometry, shapes: str | None = None
) -> PointInput:
    """The :class:`PointInput` of *positions* on the sphere, which lie in *boundary*; both in longitude and latitude.

    The positions, bounds and boundary of the result are in the equal-area plane of the sphere, and ``total_area`` is
    the area of the boundary on the earth. Raises ``ValueError`` for one point and the whole earth, which would be all
    of it.
    """
    if shapes is not None and shapes not in SHAPE_STRATEGIES:
        raise ValueError(f"Unknown point_shapes {shapes!r}; use one of: " + ", ".join(map(repr, SHAPE_STRATEGIES)))
    positions = np.asarray(positions, dtype=float)
    # The boundary is already in longitude and latitude from -180 to 180, split at longitude 180 and closed along a pole
    plane = shapely.transform(boundary, lonlat_to_plane)
    if len(positions) == 1 and plane.area >= (1.0 - 1e-9) * 4.0 * np.pi * RADIUS**2:
        raise ValueError("One point with the whole earth as boundary would get all of it; pass a boundary")
    return PointInput(
        positions=lonlat_to_plane(positions),
        adjacency=neighbor_graph_on_sphere(positions, boundary),
        total_area=float(plane.area),
        bounds=tuple(float(v) for v in plane.bounds),  # type: ignore[arg-type]
        boundary=plane,
        shapes=shapes,
        sphere=True,
        boundary_lonlat=boundary,
    )
