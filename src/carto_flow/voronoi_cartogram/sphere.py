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

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError
from shapely import STRtree
from shapely.geometry import Point, Polygon, box

from ..geo_utils.plane import RADIUS, lonlat_to_plane, to_plane
from ..geo_utils.sphere import _central_point, _unit_vectors, to_lonlat, wrap_longitudes
from ..geo_utils.validity import check_input, point_polygon
from . import _sphere_kernels as kernels
from ._dual import ascend, damped_solve
from .options import VoronoiOptions
from .result import VoronoiCartogram

__all__ = ["SphereBackend"]

_WGS84 = "EPSG:4326"
#: Longest edge of a cell polygon, in radians, before it is converted to longitude and latitude.
_STEP = np.radians(0.5)
#: Iterations of the area solve on the exact cell polygons.
_EXACT_ITERATIONS = 200
_CHUNK = 20_000
#: Steps of the area solve on the grid points in each iteration.
_SAMPLE_STEPS = 20


@dataclass
class SphereBackend:
    """Voronoi cells on the sphere, for data that covers the whole earth or a large part of it.

    The input needs a coordinate system (longitude and latitude, or any projection), and the cells come out in
    longitude and latitude. With ``boundary="union"`` the cells are clipped to the union of the regions, with
    ``boundary="bbox"`` they cover the whole earth; a polygon in longitude and latitude clips to that polygon.
    ``group_by`` and, of the options, ``record_history``, ``record_cells``, ``fix_topology`` and ``simplify_tol`` are
    not supported; ``prescale_components`` is supported with ``premorph``, whose morph then scales the components.
    ``options.tol`` is a distance in meters.

    Longitudes may be given from -180 to 180 or from 0 to 360. A cell is bounded by great circles, so it lies within one
    hemisphere and cannot hold more than the share of the area of the boundary that a hemisphere holds. With
    ``boundary="bbox"`` that is half of the earth, and a weight that asks for more raises a ``ValueError``.

    A place more than 90 degrees from every generator but one goes to that generator whatever the factors are. Land
    that only one region's generator reaches, such as a continent far from the generators of the others, cannot be
    taken from it, so a region that has to shrink far below that land misses its area; the run warns and names the
    rows. ``premorph`` places the generators at regions already resized by a flow cartogram and avoids this.

    Parameters
    ----------
    resolution : int, default 400
        Rows of the grid of points that measures the areas during the relaxation, over the extent of the boundary.
    stall_iterations : int or None, default 20
        The solve for the cell areas stops when its mean error has not fallen by 1 % in this many iterations. A larger
        number gives a slowly converging solve more time; ``None`` runs the solve until no step raises the dual function or
        its 200 iterations are used.
    generator_anchor : float or None, default None
        Pull of each generator toward its starting position, in ``[0, 1]``: each relaxation step moves it toward
        ``(1 - a) * middle of its cell + a * start``, so the generators settle between the two. ``0`` is plain Lloyd
        relaxation. ``None`` is ``0.25`` with ``premorph``, which keeps each region near its morphed location, and ``0``
        otherwise.
    """

    resolution: int = 400
    stall_iterations: int | None = 20
    generator_anchor: float | None = None

    def __post_init__(self) -> None:
        if not (isinstance(self.resolution, int) and self.resolution >= 10):
            raise ValueError(f"resolution must be a whole number of 10 or more, got {self.resolution}")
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
) -> VoronoiCartogram:
    """The cartogram on the sphere. *premorph* runs a flow cartogram and returns it with the morphed regions in
    longitude and latitude, from which the cells then start; *premorph_anchor* is then the generator anchor, unless
    the backend sets one."""
    if gdf.crs is None:
        raise ValueError("projection='sphere' needs input with a coordinate system")
    if validate:
        check_input(to_plane(gdf), weights, coverage=True, zero="ok")
    lonlat = to_lonlat(gdf) if gdf.crs.is_projected else wrap_longitudes(gdf.to_crs(_WGS84))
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
    union = shapely.union_all(regions)
    if isinstance(boundary, str):
        if boundary not in ("union", "bbox"):
            raise ValueError("projection='sphere' takes boundary='union', 'bbox' (the whole earth) or a polygon")
        land = union if boundary == "union" else box(-180.0, -90.0, 180.0, 90.0)
    else:
        land = boundary
    shapely.prepare(land)
    samples = _samples(land, backend.resolution)

    start = np.array([_central_point(regions[i : i + 1]) for i in range(n)])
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
    land_area = _area(land)
    _check_feasible(samples, target, present, index=lonlat.index)
    transfer, message = _landmass_transfer(regions[present], land, present, target)
    warned = transfer > _LANDMASS_TRANSFER
    if warned:
        warnings.warn(message, RuntimeWarning, stacklevel=3)

    errors: list[float] = []
    converged = False
    # the offsets act like squared radii; the steps start at a part of that of a mean cell
    solver = _Offsets(len(present), 0.2 * land_area / (np.pi * len(present)))
    for iteration in range(options.n_iter):
        for _ in range(_SAMPLE_STEPS):
            owner = _owners(samples, generators, offsets)
            share = np.bincount(owner, minlength=len(present)) / len(samples)
            offsets = solver.update(offsets, target - share)
        owner = _owners(samples, generators, offsets)
        share = np.bincount(owner, minlength=len(present)) / len(samples)
        total = np.zeros_like(generators)
        np.add.at(total, owner, samples)
        occupied = np.linalg.norm(total, axis=1) > 0
        moved = generators.copy()
        target_points = _normalize(total[occupied])
        if anchor > 0.0:
            target_points = _normalize((1.0 - anchor) * target_points + anchor * anchors[occupied])
        moved[occupied] = target_points
        displacement = RADIUS * float(np.arccos(np.clip(np.sum(moved * generators, axis=1), -1, 1)).max())
        generators = moved
        errors.append(float(np.std(share / target)))
        if options.show_progress:
            print(f"  iter {iteration:3d}  max_disp={displacement:.4g}  area_cv={errors[-1]:.4f}")
        if (options.tol is not None and displacement < options.tol) or (
            options.area_cv_tol is not None and errors[-1] < options.area_cv_tol
        ):
            converged = True
            break
    else:
        converged = options.tol is None and options.area_cv_tol is None

    # a point of every region's largest part, where a region without a cell starts over
    home = _unit_vectors(*np.array([_point_of(regions[i]) for i in present]).T)
    tolerance = options.area_error_tol
    offsets, cells, share, group = _solve_exact(
        generators, offsets, home, land, _area, target, tolerance, backend.stall_iterations
    )
    # The solve treats latitudes as those of a sphere, which leaves areas off by some tenths of a percent on the
    # ellipsoid. A solution is refined with the areas of the authalic sphere; the solve itself is sensitive to the
    # measure, so it does not start with them.
    unrefined = np.array([_ellipsoid_area(cell) for cell in cells]) / _ellipsoid_area(land)
    if np.abs(share / target - 1.0).mean() <= tolerance:
        _, refined_cells, refined, refined_group = _solve_exact(
            generators, offsets, home, land, _ellipsoid_area, target, tolerance / 4, backend.stall_iterations
        )
        # the steps weigh the cells by their size, so a small cell can get worse
        before, after = np.abs(unrefined / target - 1.0), np.abs(refined / target - 1.0)
        if after.mean() < before.mean() and after.max() <= max(before.max(), tolerance):
            cells, unrefined, group = refined_cells, refined, refined_group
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
        positions[i] = _point_of(regions[i])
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
    )


def _ellipsoid_area(geometry: Any) -> float:
    """Area on the authalic sphere, in steradians, of a geometry in geodetic longitude and latitude."""

    def equal_area(coordinates: NDArray) -> NDArray:
        y = lonlat_to_plane(np.column_stack([np.zeros(len(coordinates)), coordinates[:, 1]]))[:, 1]
        return np.column_stack([np.radians(coordinates[:, 0]), y / RADIUS])

    return float(shapely.area(shapely.transform(shapely.segmentize(geometry, 0.5), equal_area)))


class _Offsets:
    """Moves each offset toward its target area; the step of a region grows while the sign of its error holds and is
    halved when it changes."""

    def __init__(self, n: int, step: float) -> None:
        self.steps = np.full(n, step)
        self.largest = 20.0 * step
        self.previous: NDArray = np.zeros(n)

    def update(self, offsets: NDArray, error: NDArray) -> NDArray:
        flipped = error * self.previous < 0
        self.steps = np.minimum(np.where(flipped, self.steps * 0.5, self.steps * 1.2), self.largest)
        self.previous = error
        offsets = offsets + np.sign(error) * self.steps
        return offsets - offsets.mean()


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


def _owners(samples: NDArray, generators: NDArray, offsets: NDArray) -> NDArray:
    return kernels.owners(samples, generators * np.exp(offsets / 2.0)[:, None])


def _neighbors(points: NDArray) -> list:
    """For every point the others whose cells can border its cell."""
    n = len(points)
    if n > 4:
        try:
            hull = ConvexHull(points)
        except QhullError:
            pass
        else:
            out: list[set[int]] = [set() for _ in range(n)]
            for simplex in hull.simplices:
                for i in simplex:
                    out[i].update(int(j) for j in simplex if j != i)
            return [sorted(near) if near else None for near in out]  # None: not on the hull, so no cell
    return [[j for j in range(n) if j != i] for i in range(n)]


def _point_of(region: Any) -> tuple[float, float]:
    parts = shapely.get_parts(region)
    point = shapely.point_on_surface(
        parts[np.argmax(shapely.area(parts) * np.cos(np.radians(shapely.get_y(shapely.centroid(parts)))))]
    )
    return point.x, point.y


def _solve_exact(
    generators: NDArray,
    offsets: NDArray,
    home: NDArray,
    land: Any,
    area: Callable[[Any], float],
    target: NDArray,
    tolerance: float,
    stall: int | None,
) -> tuple[NDArray, list, NDArray, NDArray]:
    """Offsets and cells whose exact areas, measured by *area*, follow *target*.

    With ``w = offsets / 2`` (the logarithm of the factor of each generator) the cell of generator *i* is where
    ``w_i + log(cos_i)`` is largest, and the function

        F(w) = sum_i w_i t_i + integral over the land of  min_i( -log(cos_i) - w_i )

    is concave in ``w`` with the gradient ``t - A`` (``t_i`` the target and ``A_i`` the area of cell *i*): the dual of the
    optimal transport of the land to the generators with the cost ``-log(cos)``. Its negated Hessian is the matrix that
    :func:`_cells` returns, a graph Laplacian with the lengths of the shared boundaries on the land as weights. The
    solve maximizes ``F`` by Levenberg-Marquardt steps, which is where the gradient is steady. A step is accepted when
    the gradient at its end still has a positive component along it: ``F`` is then larger there, whatever the value of
    ``F`` is. The area of a cell with a tiny target responds to its offset over a range far smaller than the steps of
    the others, so after each step the offsets of the cells off their targets are moved one at a time to the maximum
    of ``F`` along them, which is where the area of the cell equals its target. A cell that lost all its land is
    brought back in the same way.

    When a region has no cell at the start, the solve starts from the plain Voronoi cells, with generators that are not
    on the land moved to *home*; *generators* is changed in place.
    """

    land_area = area(land)

    def evaluate(w: NDArray) -> tuple[list, NDArray, NDArray]:
        cells, jacobian = _cells(generators, 2.0 * w, land)
        return cells, np.array([area(cell) for cell in cells]) / land_area, jacobian / land_area

    def merit() -> float:
        return float(np.mean(np.abs(current[0][1] / target - 1.0)))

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
                    return area(_cells(generators, 2.0 * w, land, False, np.array([i]))[0][i]) / land_area

                before = w[i]
                w[i] = _fit_cell(share_of, before, target[i], accuracy, slope[i])
                moved |= w[i] != before
            if not moved:
                break
        return np.clip(w - w.mean(), -_W_LIMIT, _W_LIMIT)

    w = offsets / 2.0
    cells, share, jacobian = evaluate(w)
    current: list[Any] = [None]
    if (share == 0).any():
        # plain Voronoi cells, from which no step may remove a cell: every generator is on the land and in its cell
        lon = np.degrees(np.arctan2(generators[:, 1], generators[:, 0]))
        lat = np.degrees(np.arcsin(np.clip(generators[:, 2], -1, 1)))
        adrift = ~shapely.contains_xy(land, lon, lat) | (share == 0)
        generators[adrift] = home[adrift]
        w = np.zeros_like(w)
        cells, share, jacobian = evaluate(w)
    best: list[Any] = [np.inf, None]
    history: list[float] = []

    def check(w: NDArray, state: tuple) -> bool:
        """Remember the best iterate, and stop at the tolerance or when the mean error has stalled."""
        current[0] = state
        share = state[1]
        error = merit()
        if error < best[0]:
            best[:] = [error, (w, state)]
        if np.abs(share / target - 1.0).max() <= tolerance:
            return True
        history.append(error)
        return stall is not None and len(history) > stall and min(history[-stall:]) > 0.99 * min(history[:-stall])

    def trial(w: NDArray, step: NDArray, t: float) -> tuple[NDArray, tuple]:
        moved = np.clip(w + step, -_W_LIMIT, _W_LIMIT)
        state = evaluate(moved)
        # a cell that lost its land gets it back
        empty = np.flatnonzero(state[1] == 0.0)
        if len(empty):
            moved = fit(moved, empty, np.diag(state[2]))
            state = evaluate(moved)
        return moved, state

    def accept(w: NDArray, state: tuple, step: NDArray, t: float, moved: NDArray, new: tuple) -> bool:
        # F is larger at the end of the step if the gradient there still points along it
        return bool((target - new[1]) @ (moved - w) >= 0.0)

    def after(w: NDArray, state: tuple, moved: NDArray, new: tuple) -> tuple[NDArray, tuple]:
        # the area of a cell that the step changes by a tenth or more, according to the derivative, is not linear in it
        _, share, jacobian = state
        change = np.abs(jacobian @ (moved - w))
        nonlinear = (change > 0.1 * share) | (np.diag(jacobian) == 0.0)
        current[0] = new
        # F is concave along each offset, so moving an offset to the maximum along it raises F: those cells that are
        # off their targets are fitted one by one
        off = np.flatnonzero((np.abs(new[1] / target - 1.0) > tolerance) & nonlinear)
        if len(off):
            moved = fit(moved, off, np.diag(new[2]))
            new = evaluate(moved)
        return moved, new

    w, (cells, share, jacobian), _ = ascend(
        w,
        (cells, share, jacobian),
        iterations=_EXACT_ITERATIONS,
        # a cell without a boundary on the land has no derivative: the damping alone sets its step
        direction=lambda state, damping: np.clip(
            damped_solve(state[2], target - state[1], damping), -_LARGEST_STEP, _LARGEST_STEP
        ),
        trial=trial,
        accept=accept,
        done=check,
        after=after,
        tries=_DAMPING_TRIES,
    )
    if np.abs(share / target - 1.0).max() > tolerance and merit() > best[0]:
        w, (cells, share, jacobian) = best[1]
    return 2.0 * w, cells, share, _groups(jacobian)


#: Largest change of ``w`` (the logarithm of a factor) in a step of the exact solve.
_LARGEST_STEP = 1.0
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
    return connected_components(csr_matrix(adjacent | adjacent.T), directed=False)[1]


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
    generators: NDArray, offsets: NDArray, land: Any, derivative: bool = True, which: NDArray | None = None
) -> tuple[list, NDArray]:
    """The cells on the land, and the derivative of their areas with respect to half the offsets.

    With ``derivative=False`` the derivative is not computed and the array is empty. With *which*, the other cells are
    left empty.
    """
    jacobian = np.zeros((len(generators), len(generators)) if derivative else (0, 0))
    points = generators * np.exp(offsets / 2.0)[:, None]
    parts = shapely.get_parts(land)
    tree = STRtree(parts) if len(parts) > 1 else None
    n = len(generators)
    pairs: Any = (
        enumerate(_neighbors(points)) if which is None else ((int(i), [j for j in range(n) if j != i]) for i in which)
    )
    out = [_EMPTY] * n
    for i, neighbors in pairs:
        if neighbors is None:
            continue
        near = np.asarray(neighbors, dtype=np.int64)
        normals = points[i] - points[near]
        # the sphere in eight triangles, each clipped by the half spaces of the cell
        corners, counts = kernels.clip_cell(normals)
        pieces = [
            shapely.make_valid(shapely.polygons(kernels.ring(corners[k, : counts[k]], 90.0 * (k // 2) - 135.0, _STEP)))
            for k in np.flatnonzero(counts >= 3)
        ]
        if derivative:
            edges, neighbor, length = kernels.shared_edges(corners, counts, _normalize(normals), _STEP)
        if derivative and len(edges):
            lat = np.degrees(np.arcsin(np.clip(edges[:, 2], -1.0, 1.0)))
            inside = shapely.contains_xy(land, np.degrees(np.arctan2(edges[:, 1], edges[:, 0])), lat)
            kernels.add_boundaries(jacobian, i, near, generators, edges, neighbor, length, inside)
        cell = shapely.union_all(pieces, grid_size=1e-9)
        # the parts of the land that the cell can meet; the others only slow down the intersection
        near_land = land if tree is None else shapely.multipolygons(parts[np.sort(tree.query(cell))])
        # and only their part inside the box of the cell: the intersection costs in proportion to the vertices of the land
        near_land = shapely.clip_by_rect(near_land, *cell.bounds)
        out[i] = _polygons(shapely.intersection(cell, near_land))
    return out, jacobian


_EMPTY = Polygon()


def _polygons(geometry: Any) -> Any:
    """The polygons of a geometry, without lines and points."""
    parts = shapely.get_parts(geometry)
    parts = [p for p in shapely.get_parts(parts) if isinstance(p, Polygon) and not p.is_empty and p.area > 1e-12]
    return parts[0] if len(parts) == 1 else shapely.multipolygons(parts) if parts else Polygon()
