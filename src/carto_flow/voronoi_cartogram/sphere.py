"""
Voronoi cartograms on the sphere (``projection="sphere"``).

Every region has a generator point on the earth and a positive weight factor. A place belongs to the generator with the
largest ``factor * cos(distance)``, so all boundaries between cells are great-circle arcs, longitude 180 and the poles
are ordinary places, and the cells cover the sphere. The generators move to the middle of their cells (Lloyd
relaxation), and the factors are adjusted until the cell areas follow the weights.
"""

from __future__ import annotations

import warnings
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

from ..geo_utils.plane import RADIUS, to_plane
from ..geo_utils.sphere import _central_point, _unit_vectors, to_lonlat, wrap_longitudes
from ..geo_utils.validity import check_input, point_polygon
from .options import VoronoiOptions
from .result import VoronoiCartogram

__all__ = ["SphereBackend"]

_WGS84 = "EPSG:4326"
#: Longest edge of a cell polygon, in radians, before it is converted to longitude and latitude.
_STEP = np.radians(0.5)
#: Iterations of the area solve on the exact cell polygons.
_EXACT_ITERATIONS = 200
# the exact solve stops when the error has not fallen by a percent in this many iterations
_STALL_ITERATIONS = 20
_CHUNK = 20_000
#: Steps of the area solve on the grid points in each iteration.
_SAMPLE_STEPS = 20


@dataclass
class SphereBackend:
    """Voronoi cells on the sphere, for data that covers the whole earth or a large part of it.

    The input needs a coordinate system (longitude and latitude, or any projection), and the cells come out in
    longitude and latitude. With ``boundary="union"`` the cells are clipped to the union of the regions, with
    ``boundary="bbox"`` they cover the whole earth; a polygon in longitude and latitude clips to that polygon.
    ``group_by``, ``premorph``, ``landmarks`` and, of the options, ``record_history``, ``record_cells``, ``fix_topology``,
    ``prescale_components`` and ``simplify_tol`` are not supported. ``options.tol`` is a distance in meters.

    Longitudes may be given from -180 to 180 or from 0 to 360. A cell is bounded by great circles, so it lies within one
    hemisphere and cannot hold more than the share of the area of the boundary that a hemisphere holds. With
    ``boundary="bbox"`` that is half of the earth, and a weight that asks for more raises a ``ValueError``.

    Parameters
    ----------
    resolution : int, default 400
        Rows of the grid of points that measures the areas during the relaxation, over the extent of the boundary.
    """

    resolution: int = 400

    def __post_init__(self) -> None:
        if not (isinstance(self.resolution, int) and self.resolution >= 10):
            raise ValueError(f"resolution must be a whole number of 10 or more, got {self.resolution}")


def _sphere_voronoi(
    gdf: Any,
    weights: str | NDArray | None,
    backend: SphereBackend,
    options: VoronoiOptions,
    boundary: Any,
    validate: bool,
) -> VoronoiCartogram:
    unsupported = [
        name
        for name in ("record_history", "record_cells", "fix_topology", "prescale_components", "simplify_tol")
        if getattr(options, name) not in (None, False)
    ]
    if unsupported:
        raise ValueError(f"projection='sphere' does not support the options: {', '.join(unsupported)}")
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

    regions = np.asarray(lonlat.geometry.values, dtype=object)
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
        moved[occupied] = _normalize(total[occupied])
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
    cells, share, group = _solve_exact(generators, offsets, home, land, land_area, target, options.area_error_tol)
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
            "reported as not converged." + _after(group, share, target, options.area_error_tol, warned),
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
    )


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
    scaled = (generators * np.exp(offsets / 2.0)[:, None]).T
    return np.concatenate([np.argmax(samples[i : i + _CHUNK] @ scaled, axis=1) for i in range(0, len(samples), _CHUNK)])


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
    land_area: float,
    target: NDArray,
    tolerance: float,
) -> tuple[list, NDArray, NDArray]:
    """Cells whose exact areas follow *target*, by damped Newton steps on the offsets.

    When a region has no cell at the start, the solve starts from the plain Voronoi cells, with generators that are not
    on the land moved to *home*; *generators* is changed in place.
    """

    def evaluate(offsets: NDArray) -> tuple[list, NDArray, NDArray]:
        cells, jacobian = _cells(generators, offsets, land)
        return cells, np.array([_area(cell) for cell in cells]) / land_area, jacobian / land_area

    cells, share, jacobian = evaluate(offsets)
    if (share == 0).any():
        # plain Voronoi cells, from which no step may remove a cell: every generator is on the land and in its cell
        lon = np.degrees(np.arctan2(generators[:, 1], generators[:, 0]))
        lat = np.degrees(np.arcsin(np.clip(generators[:, 2], -1, 1)))
        adrift = ~shapely.contains_xy(land, lon, lat) | (share == 0)
        generators[adrift] = home[adrift]
        offsets = np.zeros_like(offsets)
        cells, share, jacobian = evaluate(offsets)
    push: NDArray = np.full(len(target), 1e-4)
    history: list[float] = []
    for _ in range(_EXACT_ITERATIONS):
        if np.abs(share / target - 1.0).max() <= tolerance:
            break
        history.append(_residual(share, target))
        if len(history) > _STALL_ITERATIONS and history[-1] > 0.99 * history[-1 - _STALL_ITERATIONS]:
            break
        # a regularized Newton step on the errors relative to the targets; cells without a common boundary on the
        # land make the Jacobian singular
        scaled = jacobian / np.sqrt(target)[:, None]
        matrix = scaled.T @ scaled
        matrix += 1e-8 * np.diag(np.diag(matrix) + 1.0)
        step = np.linalg.lstsq(matrix, scaled.T @ ((target - share) / np.sqrt(target)), rcond=None)[0]
        step /= max(1.0, float(np.abs(step).max()) / 0.2)
        # a cell without a boundary on the land, such as a whole island, has no derivative: it is pushed until a
        # boundary reaches the land
        alone = (np.diag(jacobian) == 0) & (np.abs(share / target - 1.0) > tolerance)
        step[alone] = np.sign(target - share)[alone] * push[alone]
        push = np.where(alone, np.minimum(push * 2.0, 0.2), 1e-4)
        error = _residual(share, target)
        for _ in range(12):  # shorten the step until no cell disappears and the error falls
            trial = offsets + step - (offsets + step).mean()
            new = evaluate(trial)
            if ((new[1] > 0) | (share == 0)).all() and _residual(new[1], target) <= error:
                offsets, (cells, share, jacobian) = trial, new
                break
            step = step / 2.0
        else:
            break
    return cells, share, _groups(jacobian)


_GROUPS = (
    "The cells fall into groups with no shared boundary on the land, between which area cannot move, and the weights "
    "of some groups do not match the land they cover. Add the regions missing between them, morph the regions first "
    "(for example with a flow cartogram), or use boundary='bbox'."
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
        "regions between the parts, morph the regions first (for example with a flow cartogram), or use a boundary "
        "in one piece, such as boundary='bbox'."
    )
    return transfer, message


def _residual(share: NDArray, target: NDArray) -> float:
    return float(np.sum((share - target) ** 2 / target))


def _cells(generators: NDArray, offsets: NDArray, land: Any) -> tuple[list, NDArray]:
    """The cells on the land, and the derivative of their areas with respect to half the offsets."""
    jacobian = np.zeros((len(generators), len(generators)))
    points = generators * np.exp(offsets / 2.0)[:, None]
    out = []
    for i, near in enumerate(_neighbors(points)):
        if near is None:
            out.append(Polygon())
            continue
        near = np.asarray(near, dtype=int)
        normals = points[i] - points[near]
        pieces = []
        # the sphere in eight triangles, each clipped by the half spaces of the cell
        for east in (-180.0, -90.0, 0.0, 90.0):
            for pole in (-1.0, 1.0):
                corners = _unit_vectors(np.array([east, east + 90.0]), np.zeros(2))
                piece = [*corners, np.array([0.0, 0.0, pole])]
                for normal in normals:
                    piece = _clip(piece, normal)
                    if len(piece) < 3:
                        break
                if len(piece) >= 3:
                    pieces.append(_to_polygon(piece, east + 45.0))
                    _add_boundaries(jacobian, piece, i, near, normals, generators, land)
        cell = shapely.union_all(pieces, grid_size=1e-9)
        out.append(_polygons(shapely.intersection(cell, land)))
    return out, jacobian


def _add_boundaries(
    jacobian: NDArray, piece: list, i: int, near: NDArray, normals: NDArray, generators: NDArray, land: Any
) -> None:
    """Add the edges that a piece of cell *i* shares with a neighbor, as far as they run over the land."""
    vertices = np.array(piece)
    unit = _normalize(normals)
    on = np.abs(vertices @ unit.T) < 1e-9
    for k in range(len(vertices)):
        shared = np.flatnonzero(on[k] & on[(k + 1) % len(vertices)])
        if not len(shared):
            continue
        j = near[shared[0]]
        a, b = vertices[k], vertices[(k + 1) % len(vertices)]
        angle = float(np.arccos(np.clip(a @ b, -1.0, 1.0)))
        count = int(angle / _STEP) + 1
        t = ((np.arange(count) + 0.5) / count)[:, None]
        middle = _normalize((1 - t) * a + t * b)
        lat = np.degrees(np.arcsin(np.clip(middle[:, 2], -1.0, 1.0)))
        inside = shapely.contains_xy(land, np.degrees(np.arctan2(middle[:, 1], middle[:, 0])), lat)
        if not inside.any():
            continue
        middle = middle[inside]
        # gradient on the sphere of the difference of the two scores
        gradient = 0.0
        for index, sign in ((i, 1.0), (j, -1.0)):
            cosine = np.maximum(middle @ generators[index], 1e-3)[:, None]
            gradient = gradient + sign * (generators[index] - cosine * middle) / cosine
        weight = float(np.sum(angle / count / np.maximum(np.linalg.norm(gradient, axis=1), 1e-9)))
        jacobian[i, i] += weight
        jacobian[i, j] -= weight


def _clip(polygon: list, normal: NDArray) -> list:
    side = np.array(polygon) @ normal
    if (side >= 0).all():
        return polygon
    out = []
    for k, (a, b) in enumerate(zip(polygon, polygon[1:] + polygon[:1], strict=True)):
        da, db = side[k], side[(k + 1) % len(polygon)]
        if da >= 0:
            out.append(a)
        if (da >= 0) != (db >= 0):
            x = a + da / (da - db) * (b - a)
            out.append(x / np.linalg.norm(x))
    return out


def _to_polygon(vertices: list, middle: float) -> Polygon:
    """A spherical polygon inside one eighth of the sphere, with great-circle edges, in longitude and latitude."""
    points = []
    for a, b in zip(vertices, vertices[1:] + vertices[:1], strict=True):
        angle = np.arccos(np.clip(a @ b, -1.0, 1.0))
        t = np.linspace(0.0, 1.0, int(angle / _STEP) + 2)[:-1, None]
        points.append((1 - t) * a + t * b)
    xyz = _normalize(np.vstack(points))
    lon = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    lon = middle + (lon - middle + 180.0) % 360.0 - 180.0
    lat = np.degrees(np.arcsin(np.clip(xyz[:, 2], -1.0, 1.0)))
    ring: list[tuple[float, float]] = []
    pole = np.abs(xyz[:, 2]) > 1.0 - 1e-12
    count = len(xyz)
    for k in range(count):
        if pole[k]:  # a pole is a whole edge in longitude and latitude
            ring.append((float(lon[k - 1]), float(np.copysign(90.0, xyz[k, 2]))))
            ring.append((float(lon[(k + 1) % count]), float(np.copysign(90.0, xyz[k, 2]))))
        else:
            ring.append((float(lon[k]), float(lat[k])))
    return shapely.make_valid(Polygon(ring))


def _polygons(geometry: Any) -> Any:
    """The polygons of a geometry, without lines and points."""
    parts = shapely.get_parts(geometry)
    parts = [p for p in shapely.get_parts(parts) if isinstance(p, Polygon) and not p.is_empty and p.area > 1e-12]
    return parts[0] if len(parts) == 1 else shapely.multipolygons(parts) if parts else Polygon()
