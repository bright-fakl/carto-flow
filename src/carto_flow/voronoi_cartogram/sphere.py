"""
Voronoi cartograms on the sphere (``projection="sphere"``).

Every region has a generator point on the earth and a positive weight factor. A place belongs to the generator with the
largest ``factor * cos(distance)``, so all boundaries between cells are great-circle arcs, longitude 180 and the poles
are ordinary places, and the cells cover the sphere. The generators move to the middle of their cells (Lloyd
relaxation), and the factors are adjusted until the cell areas follow the weights.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import geopandas as gpd
import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError, cKDTree
from shapely import STRtree
from shapely.geometry import Point, Polygon, box
from shapely.geometry.polygon import orient

from .._map import SPHERE, Map, read, sphere, view
from .._map.join import join
from ..geo_utils.plane import RADIUS, read_to_plane
from ..geo_utils.sphere import _central_points_inside, _unit_vectors, to_lonlat, wrap_longitudes
from ..geo_utils.validity import check_input, collections_to_polygons, point_polygon
from . import _sphere_kernels as kernels
from ._clip import clip_together
from ._dual import ascend, damped_solve
from .options import VoronoiOptions
from .result import VoronoiCartogram

__all__ = ["SphereBackend"]

_WGS84 = "EPSG:4326"
#: Longest edge of a cell polygon, in radians, before it is converted to longitude and latitude.
_STEP = np.radians(0.5)
#: The same for the cells of the result, so that the area of a polygon agrees with the area that the solve reports.
_RESULT_STEP = np.radians(0.1)
#: Precision, in degrees (0.1 mm on the earth), of the unions of polygons. Points that differ by rounding, as on the
#: shared border of two cells, fall on one point, so a union has no gaps of rounding size.
_PRECISION = 1e-9
#: Distance in meters within which the map of the cells joins points, apart by the rounding of the cell polygons.
_SAME_POINT = 1e-3
#: Largest difference of the components of a corner of a cell from the same corner computed from its planes.
_SAME_CORNER = 1e-7
#: Iterations of the area solve on the exact cell polygons.
_EXACT_ITERATIONS = 200
#: Relative error of the cell areas in each iteration of the relaxation.
_LOOP_TOLERANCE = 1e-4
#: Margins by which a generator lies inside its cell when the cells are given back their land, as parts of the way to the
#: middle between two generators, tried in turn. With the small one the cells stay small, from where Newton's method
#: reaches their targets quickly; values from 0.01 to 0.2 take about the same time, and 0.5 takes twice as long for
#: weights that differ by orders of magnitude. A generator over the sea can need the large one to reach land.
_DEPTHS = (0.1, 0.5)
#: Halvings of a Newton step, and increases of its damping, before the solve falls back on fitting single cells.
_HALVINGS = 10
_NEWTON_TRIES = 4
_CHUNK = 20_000
#: Rows of the grid of points that stand for the land in the checks of the weights.
_SAMPLE_ROWS = 400


@dataclass
class SphereBackend:
    """Voronoi cells on the sphere, for data that covers the whole earth or a large part of it.

    The input needs a coordinate system (longitude and latitude, or any projection), and the cells come out in
    longitude and latitude. With ``boundary="union"`` the cells are clipped to the union of the regions, with
    ``boundary="bbox"`` they cover the whole earth; a polygon in longitude and latitude clips to that polygon.
    ``group_by`` and, of the options, ``record_history``, ``record_cells``, ``fix_topology`` and ``simplify_tol`` are
    not supported; ``prescale_components`` is supported with ``premorph``, whose morph then scales the components.
    ``options.tol`` is a distance in meters.

    The generator of a region starts at its area centroid on the sphere, or, where that lies outside the region, at a
    point inside its largest part.

    Edges of the input and of a boundary polygon in longitude and latitude that are longer than 1 degree are the
    shortest paths between their end points, as for the other methods on the sphere (see
    :func:`~carto_flow._map.read.read`), so a long edge along a parallel passes on the side of the nearer pole. Edges of
    projected input are straight lines of its projection. A boundary edge that spans more than 180 degrees of longitude
    raises a ``ValueError``; add points along it, for example with ``shapely.segmentize``.

    The area error of a cell is that of the exact cell, bounded by great-circle arcs, clipped to the land, on the
    authalic sphere (the sphere with the area of the ellipsoid). The polygons follow the arcs at points 0.1 degrees
    apart, so the area of a polygon measured on its own differs from the reported one by about 1e-5 of the area of the
    cell, and more for cells of a few thousandths of a percent of the earth near a pole, where the edges of the land
    in longitude and latitude and the geodesics between its vertices differ.

    Longitudes may be given from -180 to 180 or from 0 to 360. A cell is bounded by great circles, so it lies within one
    hemisphere and cannot hold more than the share of the area of the boundary that a hemisphere holds. With
    ``boundary="bbox"`` that is half of the earth, and a weight that asks for more raises a ``ValueError``.

    A place more than 90 degrees from every generator but one goes to that generator whatever the factors are. Land
    that only one region's generator reaches, such as a continent far from the generators of the others, cannot be
    taken from it, so a region that has to shrink far below that land misses its area; the run warns and names the
    rows. ``premorph`` places the generators at regions already resized by a flow cartogram and avoids this.

    Parameters
    ----------
    stall_iterations : int or None, default 20
        The solve for the cell areas stops when its mean error has not fallen by 1 % in this many iterations. A larger
        number gives a slowly converging solve more time; ``None`` runs the solve until no step raises the dual function or
        its 200 iterations are used. The iterations are counted only while every group of cells that shares a boundary on
        the land holds the sum of its targets: a group on an island moves toward other land without changing the error.
    generator_anchor : float or None, default None
        Pull of each generator toward its starting position, in ``[0, 1]``: each relaxation step moves it toward
        ``(1 - a) * middle of its cell + a * start``, so the generators settle between the two. ``0`` is plain Lloyd
        relaxation. ``None`` is ``0.25`` with ``premorph``, which keeps each region near its morphed location, and ``0``
        otherwise.
    """

    stall_iterations: int | None = 20
    generator_anchor: float | None = None

    def __post_init__(self) -> None:
        stall = self.stall_iterations
        if stall is not None and not (isinstance(stall, int) and stall >= 1):
            raise ValueError(f"stall_iterations must be a whole number of 1 or more, or None, got {stall}")
        anchor = self.generator_anchor
        if anchor is not None and not 0.0 <= anchor <= 1.0:
            raise ValueError(f"generator_anchor must be in [0, 1], got {anchor}")


def _sphere_voronoi(
    gdf: Any,
    weights: str | NDArray | None,
    backend: SphereBackend,
    options: VoronoiOptions,
    boundary: Any,
    validate: bool,
    premorph: Callable[[], tuple[Any, list]] | None = None,
    premorph_anchor: float = 0.0,
    from_result: bool = False,
) -> VoronoiCartogram:
    """The cartogram on the sphere. *premorph* runs a flow cartogram and returns it with the morphed regions in
    longitude and latitude, from which the cells then start; *premorph_anchor* is then the generator anchor, unless
    the backend sets one. With *from_result*, the regions are those of a cartogram result, which are not read into the
    plane again for the check of the input."""
    if gdf.crs is None:
        raise ValueError("projection='sphere' needs input with a coordinate system")
    if isinstance(weights, str) and weights not in gdf.columns:
        raise ValueError(f"weights column {weights!r} not found in GeoDataFrame")
    map_ = None
    if validate and not from_result:
        flat, map_ = read_to_plane(gdf, check=True)
        check_input(flat, weights, coverage=True, zero="ok")
    # projected input gets its points along its straight edges; longitude and latitude edges are shortest paths
    lonlat = to_lonlat(gdf) if gdf.crs.is_projected else wrap_longitudes(_as_read(gdf.to_crs(_WGS84), map_))
    n = len(lonlat)

    if weights is None:
        values: NDArray = np.ones(n)
    else:
        values = np.asarray(gdf[weights] if isinstance(weights, str) else weights, dtype=float)
        if len(values) != n or not np.isfinite(values).all() or (values < 0).any() or not values.sum() > 0:
            raise ValueError("weights must be one finite value of 0 or more per row, not all 0")

    morph_result = None
    if premorph is None:
        regions = np.asarray(lonlat.geometry.values, dtype=object)
    else:
        morph_result, morphed = premorph()
        regions = np.asarray(morphed, dtype=object)
    union = shapely.union_all(regions, grid_size=_PRECISION)
    if isinstance(boundary, str):
        if boundary not in ("union", "bbox"):
            raise ValueError("projection='sphere' takes boundary='union', 'bbox' (the whole earth) or a polygon")
        land = union if boundary == "union" else box(-180.0, -90.0, 180.0, 90.0)
    else:
        land = _boundary_as_read(boundary)
    shapely.prepare(land)
    samples = _samples(land, _SAMPLE_ROWS)

    start = _central_points_inside(regions)
    present = np.flatnonzero(values > 0)  # a region with weight 0 has no cell
    target = values[present] / values.sum()
    generators = _unit_vectors(start[present, 0], start[present, 1])
    # regions with the same middle get different generators
    generators = _normalize(generators + 1e-6 * np.random.default_rng(0).standard_normal(generators.shape))
    offsets: NDArray = np.zeros(len(present))
    anchor = backend.generator_anchor
    if anchor is None:
        anchor = 0.0 if premorph is None else premorph_anchor
    anchors = generators.copy()
    _check_feasible(samples, target, present, index=lonlat.index)
    transfer, message = _landmass_transfer(regions[present], land, present, target)
    warned = transfer > _LANDMASS_TRANSFER
    if warned:
        warnings.warn(message, RuntimeWarning, stacklevel=3)

    errors: list[float] = []
    converged = False
    stop_reason = "step_limit"
    # a point of every region's largest part, where a region without a cell starts over
    home = _unit_vectors(*start[present].T)
    prepared = _Land(land)
    # the sphere has no convergence monitor; its default is a fixed number of iterations
    for iteration in range(30 if options.n_iter is None else options.n_iter):
        solved = _solve_exact(
            generators,
            offsets,
            home,
            prepared,
            False,
            target,
            _LOOP_TOLERANCE,
            backend.stall_iterations,
        )
        offsets = solved.offsets
        middles = solved.moments
        occupied = np.linalg.norm(middles, axis=1) > 0
        moved = generators.copy()
        target_points = _normalize(middles[occupied])
        if anchor > 0.0:
            target_points = _normalize((1.0 - anchor) * target_points + anchor * anchors[occupied])
        moved[occupied] = target_points
        offsets = _follow(offsets, _normalize(middles[occupied]), generators, moved, occupied)
        displacement = RADIUS * float(np.arccos(np.clip(np.sum(moved * generators, axis=1), -1, 1)).max())
        generators = moved
        errors.append(float(np.std(solved.start / target)))
        if options.show_progress:
            print(f"  iter {iteration:3d}  max_disp={displacement:.4g}  area_cv={errors[-1]:.4f}")
        if (options.tol is not None and displacement < options.tol) or (
            options.area_cv_tol is not None and errors[-1] < options.area_cv_tol
        ):
            converged = True
            stop_reason = "tol" if options.tol is not None and displacement < options.tol else "area_cv_tol"
            break
    else:
        converged = options.tol is None and options.area_cv_tol is None

    tolerance = options.area_error_tol
    solved = _solve_exact(generators, offsets, home, prepared, False, target, tolerance, backend.stall_iterations)
    offsets, share, group = solved.offsets, solved.shares, solved.groups
    # The solve treats latitudes as those of a sphere, which leaves areas off by some tenths of a percent on the
    # ellipsoid. A solution is refined with the areas of the authalic sphere; the solve itself is sensitive to the
    # measure, so it does not start with them.
    unrefined = prepared.areas(generators, offsets, True)[0] / prepared.total(True)
    if np.abs(share / target - 1.0).mean() <= tolerance:
        solved = _solve_exact(
            generators,
            offsets,
            home,
            prepared,
            True,
            target,
            min(tolerance / 4, _LOOP_TOLERANCE),
            backend.stall_iterations,
        )
        refined_offsets, refined, refined_group = solved.offsets, solved.shares, solved.groups
        # the steps weigh the cells by their size, so a small cell can get worse
        before, after = np.abs(unrefined / target - 1.0), np.abs(refined / target - 1.0)
        if after.mean() < before.mean() and after.max() <= max(before.max(), tolerance):
            offsets, unrefined, group = refined_offsets, refined, refined_group
    drawn: list[NDArray] = []
    cells = _cells(generators, offsets, land, _RESULT_STEP, drawn)
    share = unrefined
    out = np.full(n, Polygon(), dtype=object)
    out[present] = cells
    area_errors = np.zeros(n)
    area_errors[present] = (share / target - 1.0) * 100.0
    mean_error = float(np.mean(np.abs(area_errors)))
    if mean_error > 100.0 * options.area_error_tol:
        converged = False
        warnings.warn(
            f"Voronoi cell areas deviate from their targets: mean error {mean_error:.2f} %, max error "
            f"{np.abs(area_errors).max():.1f} % (area_error_tol={options.area_error_tol:g}), so the result is "
            "reported as not converged."
            + (f" generator_anchor={anchor:g} holds the generators near their starting positions." if anchor else "")
            + _after(group, share, target, options.area_error_tol, warned)
            + _sole_claims(
                samples, generators, target, present, lonlat.index, options.area_error_tol, premorph is None
            ),
            RuntimeWarning,
            stacklevel=3,
        )
    positions = start.copy()
    # a region of weight 0 is a polygon collapsed to a point inside it
    for i in np.flatnonzero(values == 0):
        out[i] = point_polygon(Point(positions[i]))
    positions[present, 0] = np.degrees(np.arctan2(generators[:, 1], generators[:, 0]))
    positions[present, 1] = np.degrees(np.arcsin(np.clip(generators[:, 2], -1, 1)))
    areas = np.array([_area(region) for region in regions])
    return VoronoiCartogram(
        positions=positions,
        cells=out,
        metrics={
            "n_iterations": len(errors),
            "converged": converged,
            "stop_reason": stop_reason,
            "initial_area_cv": float(np.std(areas) / areas.mean()),
            "final_area_cv": errors[-1] if errors else None,
            "mean_area_error_pct": mean_error,
            "max_area_error_pct": float(np.abs(area_errors).max()),
        },
        options=options,
        _source_gdf=lonlat,
        convergence_history=errors,
        area_errors=area_errors,
        _weighted=weights is not None,
        premorph=morph_result,
        _map=_cell_map(out, drawn, land),
    )


def _as_read(frame: gpd.GeoDataFrame, map_: Map | None = None) -> gpd.GeoDataFrame:
    """*frame*, in longitude and latitude, with its polygons as :func:`~carto_flow._map.read.read` reads them.

    An edge longer than 1 degree is the shortest path between its end points, so it gets points along that path, and
    the rest of the computation can draw straight lines between points. A row whose edges need no points stays as it
    is. *map_* is the map of *frame* where it has been read already.
    """
    if map_ is None:
        map_ = read(frame, SPHERE)
    region = np.repeat(map_.ring_region, np.diff(map_.ring_offsets))
    rows = np.unique(region[map_.added[map_.ring_vertices]])
    if not len(rows):
        return frame
    polygons = view(map_)[rows]
    # parts of one region that share an edge, as at longitude 0 of input from 0 to 360, are one polygon
    for i in np.flatnonzero(~shapely.is_valid(polygons)):
        polygons[i] = _polygons(shapely.union_all(shapely.make_valid(shapely.get_parts(polygons[i]))))
    geometries = np.array(frame.geometry.values, dtype=object)
    geometries[rows] = polygons
    return frame.set_geometry(gpd.GeoSeries(geometries, index=frame.index, crs=frame.crs))


def _boundary_as_read(boundary: Any) -> Any:
    """The boundary polygon, in longitude and latitude, read as the regions are (see :func:`_as_read`)."""
    frame = gpd.GeoDataFrame(geometry=[collections_to_polygons(boundary)], crs=_WGS84)
    try:
        frame = _as_read(frame)
    except ValueError as error:
        hint = " Add points along a long edge, for example with shapely.segmentize(boundary, 10)."
        raise ValueError(f"invalid boundary: {error}{hint}") from error
    return wrap_longitudes(frame).geometry.iloc[0]


def _check_feasible(samples: NDArray, target: NDArray, present: NDArray, index: Any) -> None:
    """Reject weights that no cells of this method can follow.

    The cells are bounded by great circles, so a cell lies within one hemisphere and holds at most the share of the
    land that the best hemisphere holds: half where the cells cover the whole earth.
    """
    # directions spread over the sphere, by the golden angle
    k = np.arange(2000)
    z = 1.0 - 2.0 * (k + 0.5) / len(k)
    angle = k * np.pi * (3.0 - np.sqrt(5.0))
    directions = np.column_stack([np.sqrt(1.0 - z**2) * np.cos(angle), np.sqrt(1.0 - z**2) * np.sin(angle), z])
    inside = sum(np.sum(samples[i : i + _CHUNK] @ directions.T > 0.0, axis=0) for i in range(0, len(samples), _CHUNK))
    most = float(inside.max()) / len(samples)
    large = np.flatnonzero(target > most + 0.01)
    if len(large):
        rows = [index[present[i]] for i in large]
        shares = ", ".join(f"{target[i]:.0%}" for i in large)
        raise ValueError(
            f"projection='sphere': the cells are bounded by great circles, so no cell can hold more than {most:.0%} of "
            f"the area they cover, but the weights give rows {rows!r} {shares}. Lower these weights"
            + (", or clip the cells to the regions with boundary='union'." if most <= 0.51 else ".")
        )


def _normalize(vectors: NDArray) -> NDArray:
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _area(geometry: Any) -> float:
    """Area on the unit sphere, in steradians, of a geometry in longitude and latitude."""
    if shapely.area(geometry) == 0:  # a region collapsed to a point, which segmentize rejects
        return 0.0
    dense = shapely.segmentize(geometry, 0.5)
    return float(
        shapely.area(
            shapely.transform(dense, lambda c: np.column_stack([np.radians(c[:, 0]), np.sin(np.radians(c[:, 1]))]))
        )
    )


def _samples(land: Any, rows: int) -> NDArray:
    """Unit vectors of points on the land, each standing for the same area."""
    west, south, east, north = land.bounds
    bottom, top = np.sin(np.radians(max(south, -90.0))), np.sin(np.radians(min(north, 90.0)))
    height = (top - bottom) / rows
    width = np.radians(east - west)
    columns = max(int(np.ceil(width / height)), 1)
    columns = min(columns, 2 * rows)
    lon = west + (np.arange(columns) + 0.5) * (east - west) / columns
    lat = np.degrees(np.arcsin(bottom + (np.arange(rows) + 0.5) * height))
    lon, lat = (a.ravel() for a in np.meshgrid(lon, lat))
    inside = shapely.contains_xy(land, lon, lat)
    return _unit_vectors(lon[inside], lat[inside])


def _neighbors(points: NDArray) -> list:
    """For every point the others whose cells can border its cell."""
    n = len(points)
    if n > 4:
        try:
            hull = ConvexHull(points)
        except QhullError:
            pass
        else:
            corners = hull.simplices
            pairs = corners[:, [0, 1, 0, 2, 1, 0, 1, 2, 2, 0, 2, 1]].reshape(-1, 2)
            graph = csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
            graph.sum_duplicates()  # also sorts the columns of each row
            rows = np.split(graph.indices, graph.indptr[1:-1])
            return [near if len(near) else None for near in rows]  # None: not on the hull, so no cell
    return [[j for j in range(n) if j != i] for i in range(n)]


@dataclass
class _Solved:
    """The result of `_solve_exact`."""

    offsets: NDArray
    shares: NDArray  # of the land that the cells hold
    groups: NDArray  # of the cells that share a boundary on the land
    moments: NDArray  # the integrals of the unit vector over the cells
    start: NDArray  # the shares with the offsets that the solve started from


def _solve_exact(
    generators: NDArray,
    offsets: NDArray,
    home: NDArray,
    land: _Land,
    ellipsoid: bool,
    target: NDArray,
    tolerance: float,
    stall: int | None,
) -> _Solved:
    """Offsets whose exact cell areas, on the sphere or with *ellipsoid* on the authalic sphere, follow *target*.

    The solve starts from *offsets*.

    With ``w = offsets / 2`` (the logarithm of the factor of each generator) the cell of generator *i* is where
    ``w_i + log(cos_i)`` is largest, and the function

        F(w) = sum_i w_i t_i + integral over the land of  min_i( -log(cos_i) - w_i )

    is concave in ``w`` with the gradient ``t - A`` (``t_i`` the target and ``A_i`` the area of cell *i*): the dual of the
    optimal transport of the land to the generators with the cost ``-log(cos)``. Its negated Hessian is the derivative
    of the areas that :meth:`_Land.areas` returns, a graph Laplacian with the lengths of the shared boundaries on the
    land as weights. The solve maximizes ``F`` by Levenberg-Marquardt steps, which is where the gradient is steady. A
    step is accepted when the gradient at its end still has a positive component along it: ``F`` is then larger there,
    whatever the value of ``F`` is. The area of a cell with a tiny target responds to its offset over a range far smaller
    than the steps of the others, so after each step the offsets of the cells off their targets are moved one at a time
    to the maximum of ``F`` along them, which is where the area of the cell equals its target. A cell that lost all its
    land is brought back in the same way.

    When a region has no cell at the start, the solve starts from the plain Voronoi cells, with generators that are not
    on the land moved to *home*; *generators* is changed in place.
    """

    land_area = land.total(ellipsoid)

    def errors(share: NDArray) -> NDArray:
        return np.abs(share / target - 1.0)

    def evaluate(w: NDArray) -> tuple[NDArray, Any, NDArray]:
        areas, jacobian, moments = land.measure(generators, 2.0 * w, ellipsoid)
        return areas / land_area, jacobian / land_area, moments

    def merit() -> float:
        return float(np.mean(errors(current[0][0])))

    def fit(w: NDArray, which: NDArray, slope: NDArray) -> NDArray:
        """*w* with the offsets of the cells *which* moved, one by one, to where their areas follow the targets.

        A cell that is moved changes the areas of its neighbors, so the cells are fitted again while any is off.
        """
        w = w.copy()
        # while the other cells are far from their targets, a fit need not be closer than a tenth of their mean error
        accuracy = max(tolerance / 4.0, min(0.1 * merit(), 0.1))
        for _ in range(_FIT_PASSES):
            moved = False
            for i in which:

                def share_of(value: float, i: int = i) -> float:
                    w[i] = value
                    return float(land.areas(generators, 2.0 * w, ellipsoid, False, np.array([i]))[0][i]) / land_area

                before = w[i]
                w[i] = _fit_cell(share_of, before, target[i], accuracy, slope[i])
                moved |= w[i] != before
            if not moved:
                break
        return np.clip(w - w.mean(), -_W_LIMIT, _W_LIMIT)

    w = offsets / 2.0
    state = evaluate(w)
    start = state[0]
    current: list[Any] = [state]
    empty = np.flatnonzero(state[0] == 0.0)
    if len(empty) and w.any():
        # offsets of an earlier position of the generators: each generator gets back into its own cell, deeper where the
        # cell it had there holds no land
        stale = w
        for depth in _DEPTHS:
            w = _own_cells(generators, stale, depth)
            state = evaluate(w)
            current[0] = state
            empty = np.flatnonzero(state[0] == 0.0)
            if len(empty):
                w = fit(w, empty, state[1].diagonal())
                state = evaluate(w)
                empty = np.flatnonzero(state[0] == 0.0)
            if not len(empty):
                break
    if len(empty):
        # plain Voronoi cells, from which no step may remove a cell: every generator is on the land and in its cell
        lon = np.degrees(np.arctan2(generators[:, 1], generators[:, 0]))
        lat = np.degrees(np.arcsin(np.clip(generators[:, 2], -1, 1)))
        adrift = ~shapely.contains_xy(land.geometry, lon, lat) | (state[0] == 0)
        generators[adrift] = home[adrift]
        w = np.zeros_like(w)
        state = evaluate(w)
    best: list[Any] = [np.inf, None]
    history: list[float] = []

    def check(w: NDArray, state: tuple) -> bool:
        """Remember the best iterate, and stop at the tolerance or when the mean error has stalled."""
        current[0] = state
        share = state[0]
        error = merit()
        if error < best[0]:
            best[:] = [error, (w, state)]
        if errors(share).max() <= tolerance:
            return True
        # cells that share no boundary on the land with the others, as on an island, hold the same area while their
        # borders cross water toward other land: the error does not change until they reach it
        if _unbalanced(_groups(state[1]), share, target, tolerance):
            history.clear()
        history.append(error)
        return stall is not None and len(history) > stall and min(history[-stall:]) > 0.99 * min(history[:-stall])

    def trial(w: NDArray, step: NDArray, t: float) -> tuple[NDArray, tuple]:
        moved = np.clip(w + step, -_W_LIMIT, _W_LIMIT)
        state = evaluate(moved)
        # a cell that lost its land gets it back
        empty = np.flatnonzero(state[0] == 0.0)
        if len(empty):
            moved = fit(moved, empty, state[1].diagonal())
            state = evaluate(moved)
        return moved, state

    def after(w: NDArray, state: tuple, moved: NDArray, new: tuple) -> tuple[NDArray, tuple]:
        current[0] = new
        # F is concave along each offset, so moving an offset to the maximum along it raises F: those cells that are
        # off their targets are fitted one by one (the step of a cell with a small area and derivative is too small to
        # reach its target)
        off = np.flatnonzero(errors(new[0]) > tolerance)
        if len(off):
            moved = fit(moved, off, new[1].diagonal())
            new = evaluate(moved)
        return moved, new

    def direction(state: tuple, damping: float) -> NDArray:
        step = damped_solve(state[1], target - state[0], damping)
        return step * min(1.0, _LARGEST_STEP / max(float(np.abs(step).max()), 1e-300))

    def newton_trial(w: NDArray, step: NDArray, t: float) -> tuple[NDArray, tuple]:
        moved = np.clip(w + t * step, -_W_LIMIT, _W_LIMIT)
        return moved, evaluate(moved)

    # Newton's method, with steps short enough that no cell loses its land (Kitagawa, Merigot and Thibert 2019)
    floor = 0.5 * min(float(state[0].min()), float(target.min()))
    w, state, done = ascend(
        w,
        state,
        iterations=_EXACT_ITERATIONS,
        direction=direction,
        trial=newton_trial,
        target=target,
        areas=lambda state: state[0],
        done=check,
        tries=_NEWTON_TRIES,
        halvings=_HALVINGS,
        admissible=lambda old, new: bool(new[0].min() >= floor and not ((new[0] == 0.0) & (old[0] > 0.0)).any()),
    )
    if not done:
        # cells that Newton's method cannot move, as those whose land is only an island
        history.clear()
        w, state, _ = ascend(
            w,
            state,
            iterations=_EXACT_ITERATIONS,
            # a cell without a boundary on the land has no derivative: the damping alone sets its step
            direction=lambda state, damping: np.clip(
                damped_solve(state[1], target - state[0], damping), -_LARGEST_STEP, _LARGEST_STEP
            ),
            trial=trial,
            target=target,
            areas=lambda state: state[0],
            done=check,
            after=after,
            tries=_DAMPING_TRIES,
        )
    current[0] = state
    if errors(state[0]).max() > tolerance and merit() > best[0]:
        w, state = best[1]
    return _Solved(2.0 * w, state[0], _groups(state[1]), state[2], start)


def _follow(offsets: NDArray, middles: NDArray, before: NDArray, after: NDArray, occupied: NDArray) -> NDArray:
    """*offsets* for generators that moved from *before* to *after*, close to the ones that the new cells will have.

    The offset of each cell changes so that ``offset / 2 + log(cos(d))`` at the middle of the cell, where its generator
    competes for it, stays as it was. Without this, a generator that moves to the middle of a small cell takes far more
    than the cell held.
    """
    out = offsets.copy()
    # a middle 60 degrees or more from its generator is no estimate of the cell
    near = [np.maximum(np.sum(middles * points[occupied], axis=1), 0.5) for points in (before, after)]
    out[occupied] += 2.0 * np.log(near[0] / near[1])
    return out


def _own_cells(generators: NDArray, w: NDArray, depth: float) -> NDArray:
    """*w* raised until every generator lies inside its own cell, as ``nonempty_offsets`` does in the plane."""
    for _ in range(20):
        raised = kernels.own_cells(generators, w, depth)
        if np.array_equal(raised, w):
            break
        w = raised
    return w


#: Largest change of ``w`` (the logarithm of a factor) in a step of the exact solve.
_LARGEST_STEP = 0.3
#: Increases of the damping of a step, each tenfold, before the exact solve gives up.
_DAMPING_TRIES = 12
#: Evaluations of one cell when its area is fitted to its target.
_FIT_EVALUATIONS = 40
#: Passes over the cells of a fit.
_FIT_PASSES = 3
#: Largest ``w`` (the logarithm of a factor) of a cell, so a cell that cannot reach its target does not run away.
_W_LIMIT = 8.0


def _fit_cell(area: Callable[[float], float], w: float, target: float, tolerance: float, slope: float = 0.0) -> float:
    """The ``w`` within ``_W_LIMIT`` at which the increasing function *area* is within *tolerance* of *target*.

    The search starts from *w* with the step of Newton's method if the *slope* of the area there is known and the area
    is not 0, else with a small step. The bracket is widened by doubling steps, then narrowed by interpolation of the
    logarithm of the area (which a cell that has just appeared follows closely) and bisection where the area is 0. If
    the area cannot reach the target within the limits, the end of the range that is closest is returned.
    """
    low: tuple[float, float] | None = None  # (w, area) of the bracket: area below and above the target
    high: tuple[float, float] | None = None
    here = (w, area(w))
    step = min(abs(target - here[1]) / slope, _LARGEST_STEP) if slope > 0.0 and here[1] > 0.0 else 1e-5
    first = True
    for _ in range(_FIT_EVALUATIONS):
        if abs(here[1] / target - 1.0) <= tolerance:
            return here[0]
        if here[1] < target:
            low = here
        else:
            high = here
        if low is None or high is None:
            if not first:
                step *= 2.0
            first = False
            value = here[0] + (step if high is None else -step)
            if abs(value) > _W_LIMIT:
                return here[0] if abs(here[0]) >= _W_LIMIT else float(np.sign(value) * _W_LIMIT)
        elif low[1] > 0.0:
            fraction = (np.log(target) - np.log(low[1])) / (np.log(high[1]) - np.log(low[1]))
            value = low[0] + float(np.clip(fraction, 0.1, 0.9)) * (high[0] - low[0])
        else:
            value = 0.5 * (low[0] + high[0])
        here = (value, area(value))
    return here[0]


_GROUPS = (
    "The cells fall into groups with no shared boundary on the land, between which area cannot move, and the weights "
    "of some groups do not match the land they cover. Add the regions missing between them, morph the regions first "
    "(premorph=True), or use boundary='bbox'."
)


def _groups(jacobian: NDArray) -> NDArray:
    """The group of each cell: cells connected by a boundary on the land. Offsets only move area within a group."""
    adjacent = jacobian != 0
    return connected_components(adjacent + adjacent.T, directed=False)[1]


def _unbalanced(group: NDArray, share: NDArray, target: NDArray, tolerance: float) -> bool:
    total = np.bincount(group, weights=target)
    return bool((np.abs(np.bincount(group, weights=share) - total) > tolerance * total).any())


def _after(group: NDArray, share: NDArray, target: NDArray, tolerance: float, warned: bool) -> str:
    """The cause of a result that did not converge: groups of cells between which area cannot move."""
    if not _unbalanced(group, share, target, tolerance):
        return ""
    if warned:
        return " As warned before, the cells fall into groups with no shared boundary on the land."
    return " " + _GROUPS


def _sole_claims(
    samples: NDArray, generators: NDArray, target: NDArray, present: NDArray, index: Any, tolerance: float, advise: bool
) -> str:
    """The cause of a result that did not converge: land that only one region can take, as a sentence.

    A cell lies within one hemisphere, and a place more than 90 degrees from every generator but one goes to that
    one whatever the factors are. When that land is more than a region's target, no factors give the target.
    """
    claimed = np.zeros(len(generators))
    for start in range(0, len(samples), _CHUNK):
        cosine = samples[start : start + _CHUNK] @ generators.T
        sole = np.sum(cosine > 0.0, axis=1) == 1
        claimed += np.bincount(np.argmax(cosine[sole], axis=1), minlength=len(generators))
    claimed /= len(samples)
    over = np.flatnonzero(claimed > target * (1.0 + tolerance))
    if not len(over):
        return ""
    rows = ", ".join(repr(index[present[i]]) for i in over[np.argsort(-claimed[over] / target[over])][:3])
    return (
        f" Land more than 90 degrees from every generator but one goes to that generator whatever the factors are, and "
        f"that land alone is more than the target of row(s) {rows}, so no factors give them their targets."
        + (
            " With premorph=True the generators start at regions that a flow cartogram has already resized."
            if advise
            else ""
        )
    )


# the share of the land that may change hands between landmasses before the run warns
_LANDMASS_TRANSFER = 0.05


def _landmass_transfer(regions: Any, land: Any, present: NDArray, target: NDArray) -> tuple[float, str]:
    """The share of the land that must change hands between its separate parts, and a warning that says so.

    The cells tile the land. A part of the land, together with the parts and regions it is linked to by a region that
    meets both, is a landmass. Its cells hold as much land as its weight share only if they take land from other
    landmasses, or give land to them. The land of one part, such as the whole earth, never does.
    """
    parts = shapely.get_parts(land)
    n, m = len(regions), len(parts)
    area = np.array([_area(part) for part in parts])
    area /= area.sum()
    first, second = STRtree(parts).query(regions, predicate="intersects")
    graph = csr_matrix((np.ones(len(first)), (first, second + n)), shape=(n + m, n + m))
    _, mass = connected_components(graph, directed=False)
    difference = np.bincount(mass[:n], weights=target, minlength=mass.max() + 1) - np.bincount(
        mass[n:], weights=area, minlength=mass.max() + 1
    )
    transfer = float(np.abs(difference).sum() / 2.0)
    largest = int(np.argmax(np.abs(difference)))
    inside = np.flatnonzero(mass[:n] == largest)
    rows = inside[np.argsort(-target[inside])][:3]
    message = (
        f"About {transfer:.0%} of the land must change hands between parts of it that do not touch: some cells have to "
        "take land across the water, so a cell may hold land on another continent. The part with the largest "
        f"difference holds {np.sum(area[mass[n:] == largest]):.0%} of the land and {np.sum(target[inside]):.0%} of the "
        f"weight (regions with the largest weights: {', '.join(str(present[r]) for r in rows)}). To avoid this, add the "
        "regions between the parts, morph the regions first (premorph=True), or use a boundary "
        "in one piece, such as boundary='bbox'."
    )
    return transfer, message


def _cells(
    generators: NDArray, offsets: NDArray, land: Any, step: float = _STEP, drawn: list[NDArray] | None = None
) -> list:
    """The cells on the land as polygons in longitude and latitude, their great-circle edges at steps of *step*.

    With *drawn*, the points that the steps add between the corners of the cells are appended to it.
    """
    points = generators * np.exp(offsets / 2.0)[:, None]
    pieces: list = []
    owners: list[int] = []
    for i, neighbors in enumerate(_neighbors(points)):
        if neighbors is None:
            continue
        normals = points[i] - points[np.asarray(neighbors, dtype=np.int64)]
        # the sphere in eight triangles, each clipped by the half spaces of the cell
        corners, counts, planes = kernels.clip_cell(normals)
        eighths = [
            (
                _shared_corners(corners[k, : counts[k]], planes[k, : counts[k]], points, i, neighbors),
                90.0 * (k // 2) - 135.0,
            )
            for k in np.flatnonzero(counts >= 3)
        ]
        rings = [kernels.ring(vertices, middle, step) for vertices, middle in eighths]
        if drawn is not None:
            for ring, (vertices, middle) in zip(rings, eighths, strict=True):
                # a step longer than any edge leaves the corners
                corner = set(map(tuple, kernels.ring(vertices, middle, 4.0)))
                drawn.append(np.array([p for p in ring if tuple(p) not in corner]).reshape(-1, 2))
        for ring in rings:
            piece = shapely.make_valid(shapely.polygons(ring))
            parts = [p for p in shapely.get_parts(shapely.get_parts(piece)) if isinstance(p, Polygon)]
            pieces += parts
            owners += [i] * len(parts)
    cells = clip_together(np.array(pieces, dtype=object), np.array(owners, dtype=np.int64), len(generators), land)
    return [_polygons(cell) for cell in cells]


def _shared_corners(vertices: NDArray, planes: NDArray, points: NDArray, i: int, neighbors: list) -> NDArray:
    """The corners of a piece of cell *i*, each computed from the planes that meet there.

    A corner is the same for every cell that has it: it is taken from the generators in ascending order, not from the
    order in which the cell was clipped. A corner whose planes are nearly parallel stays as it is.
    """
    out = vertices.copy()
    for k in range(len(vertices)):
        meeting = (planes[k - 1], planes[k])
        axes = [int(-1 - h) for h in meeting if h < 0]
        others = sorted({i, *(int(neighbors[h]) for h in meeting if h >= 0)})
        if len(others) == 3:
            a, b, c = others
            point = np.cross(points[a] - points[b], points[a] - points[c])
        elif len(others) == 2 and len(axes) == 1:
            a, b = others
            point = np.cross(points[a] - points[b], np.eye(3)[axes[0]])
        elif len(axes) == 2 and axes[0] != axes[1]:
            point = np.eye(3)[3 - axes[0] - axes[1]]
        else:
            continue
        length = np.linalg.norm(point)
        if length == 0.0:
            continue
        point = point / (length if point @ vertices[k] >= 0 else -length)
        if np.abs(point - vertices[k]).max() < _SAME_CORNER:
            out[k] = point
    return out


def _cell_map(cells: NDArray, drawn: list[NDArray], land: Any) -> Map | None:
    """The cells as a map of the sphere, in which the border between two cells is a shortest path.

    The drawing points of the cell polygons (*drawn*) are left out. The points of the land are kept, and so are the
    poles, where a polygon in longitude and latitude needs both of its corners. None if a region has no cell polygon.
    """
    if not drawn or shapely.is_empty(cells).any():
        return None
    added = cKDTree(sphere.from_lonlat(np.vstack(drawn)))
    given = cKDTree(sphere.from_lonlat(shapely.get_coordinates(land)))
    tolerance = _SAME_POINT / sphere.RADIUS

    def ring(line: Any) -> NDArray:
        lonlat = np.asarray(line.coords)[:-1]
        unit = sphere.from_lonlat(lonlat)
        keep = (added.query(unit)[0] > tolerance) | (given.query(unit)[0] <= tolerance)
        keep |= np.abs(lonlat[:, 1]) >= 90.0 - 1e-9
        return lonlat[keep] if keep.sum() >= 3 else lonlat

    geometries = []
    for cell in cells:
        parts = [Polygon(ring(p.exterior), [ring(hole) for hole in p.interiors]) for p in shapely.get_parts(cell)]
        geometries.append(parts[0] if len(parts) == 1 else shapely.multipolygons(parts))
    map_ = read(gpd.GeoDataFrame(geometry=geometries, crs=_WGS84), SPHERE)
    return join(map_, _SAME_POINT / sphere.RADIUS)


class _Land:
    """The land as the arrays of the compiled area function.

    Its rings are densified in longitude and latitude at 0.5 degrees and joined by great-circle arcs, as unit
    vectors with the region to the left: exteriors counterclockwise, holes clockwise. Rings and chunks of 32 edges
    have a bounding cap, which lets a cell skip the rings and edges it cannot meet.
    """

    def __init__(self, land: Any) -> None:
        self.geometry = land
        polygons = [orient(p) for p in shapely.get_parts(shapely.segmentize(land, 0.5)) if isinstance(p, Polygon)]
        rings = [ring for p in polygons for ring in (p.exterior, *p.interiors)]
        hole = np.array([k > 0 for p in polygons for k in range(1 + len(p.interiors))])
        coordinates = [np.asarray(ring.coords)[:-1] for ring in rings]
        start = np.concatenate([[0], np.cumsum([len(c) for c in coordinates])])
        ll = np.ascontiguousarray(np.concatenate(coordinates))
        xyz = np.ascontiguousarray(_unit_vectors(ll[:, 0], ll[:, 1]))
        ring_of = np.arange(len(rings))
        ring_cap = kernels.caps(xyz, ll, start, ring_of, start[:-1], start[1:])
        # chunks of consecutive edges
        chunks = -(-np.diff(start) // _CHUNK_EDGES)
        chunk_ptr = np.concatenate([[0], np.cumsum(chunks)])
        chunk_ring = np.repeat(ring_of, chunks)
        first = start[chunk_ring] + _CHUNK_EDGES * (np.arange(chunk_ptr[-1]) - chunk_ptr[chunk_ring])
        last = np.minimum(first + _CHUNK_EDGES, start[chunk_ring + 1])
        chunk_cap = kernels.caps(xyz, ll, start, chunk_ring, first, last)
        # the area of each ring, on the sphere and the authalic sphere
        whole = np.array([kernels.ring_areas(xyz, start, hole, bool(ellipsoid)) for ellipsoid in (False, True)])
        self._total = whole.sum(axis=1)
        if _area(land) > 4.0 * np.pi - 1e-6:  # the earth: its ring is a meridian traveled both ways, with no area
            self._total[:] = 4.0 * np.pi
        moments = kernels.ring_moments(xyz, start)
        self._arrays = (xyz, ll, start, *ring_cap[:2], whole, chunk_ptr, first, last, *chunk_cap, moments)

    def total(self, ellipsoid: bool) -> float:
        """The area of the land, in steradians, on the sphere or with *ellipsoid* on the authalic sphere."""
        return float(self._total[int(ellipsoid)])

    def areas(
        self, generators: NDArray, offsets: NDArray, ellipsoid: bool, derivative: bool = True, which: Any = None
    ) -> tuple[NDArray, csr_matrix]:
        """The areas and the derivative of `measure`."""
        return self.measure(generators, offsets, ellipsoid, derivative, which)[:2]

    def measure(
        self, generators: NDArray, offsets: NDArray, ellipsoid: bool, derivative: bool = True, which: Any = None
    ) -> tuple[NDArray, csr_matrix, NDArray]:
        """The areas, in steradians, of the cells on the land, the derivative of the areas, and the integrals of the unit
        vector over the cells (their direction is the middle of each cell).

        The derivative is that of the areas with respect to half the offsets, a sparse graph Laplacian; with
        ``derivative=False`` it is empty. With *which*, the other cells have area 0.
        """
        points = generators * np.exp(offsets / 2.0)[:, None]
        n = len(points)
        if which is None:
            neighbors = _neighbors(points)
            cells = np.array([i for i in range(n) if neighbors[i] is not None], dtype=np.int64)
            near = [neighbors[i] for i in cells]
        else:
            cells = np.asarray(which, dtype=np.int64)
            near = [np.delete(np.arange(n), i) for i in cells]
        ptr = np.concatenate([[0], np.cumsum([len(j) for j in near])]).astype(np.int64)
        idx = np.concatenate(near).astype(np.int64) if len(near) else np.empty(0, dtype=np.int64)
        area, moment, rows, columns, values = kernels.cell_areas(
            points, generators, cells, ptr, idx, ellipsoid, derivative, self._arrays
        )
        return area, csr_matrix((values, (rows, columns)), shape=(n, n)), moment


#: Edges in a chunk of a ring of the land.
_CHUNK_EDGES = 32

_EMPTY = Polygon()


def _polygons(geometry: Any) -> Any:
    """The polygons of a geometry, without lines and points."""
    parts = shapely.get_parts(geometry)
    parts = [p for p in shapely.get_parts(parts) if isinstance(p, Polygon) and not p.is_empty and p.area > 1e-12]
    return parts[0] if len(parts) == 1 else shapely.multipolygons(parts) if parts else Polygon()
