"""Power diagrams clipped to a boundary, and the offset solve that fits their areas.

A power diagram assigns a point ``x`` to the generator ``i`` that minimizes
``|x - p_i|^2 - lambda_i``.  Every cell is the intersection of half-planes,
so it is a convex polygon with straight edges (before clipping to the
boundary), and adjacent cells share their edges exactly.  Raising
``lambda_i`` grows cell *i*.

For fixed generators and positive target areas that sum to the boundary
area, offsets that realize the targets exist and are unique up to a common
constant.  :meth:`ClippedPowerDiagram.fit` finds them by maximizing the concave
dual function

    F(lambda) = sum_i lambda_i (t_i - A_i) + sum_i  integral over cell i of |x - p_i|^2,

whose gradient is ``t_i - A_i`` (``t_i`` the target and ``A_i`` the clipped
cell area).  Newton's method gives the direction: the derivative of area *i*
with respect to ``lambda_j`` is ``-L_ij / (2 |p_i - p_j|)``, where ``L_ij`` is
the length of the shared edge inside the boundary.  The direction is damped
(Levenberg-Marquardt) where the areas are nearly flat in a combination of
offsets, and a step is accepted if it increases ``F`` or brings the areas much
closer to their targets.  This also holds for a boundary of separate parts
(islands), where a cell that does not reach its own land or other land has no
edge and no area to differentiate.

The cells are built by compiled code (:mod:`._diagram_kernels`), and by Qhull
where rounding could decide that construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely as sh
from numpy.typing import NDArray
from scipy.sparse import coo_matrix
from scipy.spatial import ConvexHull, QhullError

from .._clip import clip_together
from .._dual import ascend, damped_solve
from ._diagram_kernels import insertion_order, lowest_powers, power_cells
from ._moment_kernels import measure_cells, outside_counts, walk_cells


@dataclass
class PowerFit:
    """Result of :meth:`ClippedPowerDiagram.fit`.

    Attributes
    ----------
    offsets : ndarray, shape (G,)
        Power offsets ``lambda_i`` in squared map units.
    cells : ndarray of shapely Geometry, shape (G,)
        Power cells clipped to the boundary.
    areas : ndarray, shape (G,)
        Cell areas.
    centroids : ndarray, shape (G, 2)
        Centroid of each cell inside the boundary; the generator stands for the centroid of a cell without area.
    converged : bool
        ``True`` when every cell is within the relative tolerance of its target.
    """

    offsets: np.ndarray
    cells: np.ndarray
    areas: np.ndarray
    centroids: np.ndarray
    converged: bool


@dataclass
class _Cells:
    """The unclipped convex cells of a power diagram."""

    vertices: np.ndarray  # corners of all cells, counterclockwise
    start: np.ndarray  # corners of cell k are vertices[start[k]:start[k + 1]]; none for an empty cell
    owner: np.ndarray  # cell of each corner
    across: np.ndarray  # generator on the other side of the side that starts at each corner

    def polygons(self) -> np.ndarray:
        """The cells as shapely polygons, an empty one for an empty cell."""
        counts = np.diff(self.start)
        out = np.full(len(counts), sh.Polygon(), dtype=object)
        full = np.flatnonzero(counts)
        if len(full):
            rings = sh.linearrings(self.vertices, indices=np.searchsorted(full, self.owner))
            out[full] = sh.polygons(rings)
        return out


@dataclass
class _Diagram:
    cells: _Cells
    areas: np.ndarray  # areas inside the boundary
    edge_i: np.ndarray
    edge_j: np.ndarray
    edge_len: np.ndarray  # shared-edge lengths inside the boundary
    moments: np.ndarray  # area and the integrals of x - p_i over the part of cell i inside the boundary


class ClippedPowerDiagram:
    """Power diagrams of varying generators and offsets inside one fixed boundary.

    The boundary is cut into a grid of tiles once. Areas, centroids and the
    lengths of shared edges are computed on the vertex coordinates of the cells
    and of the tiles' rings (see :mod:`._moment_kernels`).
    """

    def __init__(self, boundary) -> None:
        self.boundary = boundary
        sh.prepare(boundary)
        minx, miny, maxx, maxy = boundary.bounds
        self._center = np.array([(minx + maxx) / 2.0, (miny + maxy) / 2.0])
        self._scale = max(maxx - minx, maxy - miny)
        k = max(4, int(np.ceil(np.sqrt(sh.get_num_coordinates(boundary) / 50.0))))
        xs = np.linspace(minx, maxx, k + 1)
        ys = np.linspace(miny, maxy, k + 1)
        tiles = [sh.clip_by_rect(boundary, xs[a], ys[b], xs[a + 1], ys[b + 1]) for a in range(k) for b in range(k)]
        parts = sh.get_parts(np.array([t for t in tiles if not t.is_empty], dtype=object))
        polygons = parts[(sh.get_type_id(parts) == 3) & (sh.area(parts) > 0.0)]
        # The rings of the tiles, not closed: shells counterclockwise, holes clockwise.
        rings = sh.get_rings(sh.orient_polygons(polygons))
        xy, ring = sh.get_coordinates(rings, return_index=True)
        closing = np.r_[ring[1:] != ring[:-1], True]
        xy, ring = xy[~closing], ring[~closing]
        start = np.searchsorted(ring, np.arange(len(rings) + 1)).astype(np.int64)
        self._rings = (np.ascontiguousarray(xy), start, sh.bounds(rings))
        self._grid: tuple[np.ndarray, np.ndarray] | None = None
        self._order: tuple[np.ndarray, np.ndarray] | None = None  # points and their order of insertion

    # -- geometry ---------------------------------------------------------

    def _land_grid(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """The grid that tells :func:`~._moment_kernels.measure_cells` which of *n* cells need no clipping.

        A grid cell is entirely on land if no edge of the boundary reaches it and its center is on land. The grid has
        several cells across one of the *n* map cells.
        """
        if self._grid is None:
            minx, miny, maxx, maxy = self.boundary.bounds
            size = int(np.clip(6.0 * np.sqrt(n), 16, 512))
            origin = np.array([minx, miny])
            spacing = np.maximum(np.array([maxx - minx, maxy - miny]) / size, 1e-12 * self._scale)
            rings = sh.get_rings(sh.get_parts(self.boundary))
            # no edge longer than a grid cell, so that its bounding box marks no more cells than it has to
            xy, ring = sh.get_coordinates(sh.segmentize(rings, spacing.min()), return_index=True)
            same = ring[1:] == ring[:-1]
            a, b = (xy[:-1][same] - origin) / spacing, (xy[1:][same] - origin) / spacing
            low = np.clip(np.floor(np.minimum(a, b) - 1e-6).astype(np.intp), 0, size - 1)
            high = np.clip(np.floor(np.maximum(a, b) + 1e-6).astype(np.intp), 0, size - 1)
            outside = np.zeros((size, size), dtype=bool)
            for dx in range(int((high - low)[:, 0].max()) + 1):
                for dy in range(int((high - low)[:, 1].max()) + 1):
                    cell = low + np.array([dx, dy])
                    cell = cell[(cell <= high).all(axis=1)]
                    outside[cell[:, 0], cell[:, 1]] = True
            free = np.argwhere(~outside)
            centers = origin + (free + 0.5) * spacing
            outside[free[:, 0], free[:, 1]] = ~sh.contains_xy(self.boundary, centers[:, 0], centers[:, 1])
            self._grid = np.r_[origin, 1.0 / spacing], outside_counts(outside)
        return self._grid

    def _measure(
        self, cells: _Cells, points: np.ndarray, which: np.ndarray | None = None, collect: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """:func:`~._moment_kernels.measure_cells` of *cells* inside the boundary."""
        if which is None:
            which = np.ones(len(points), dtype=bool)
        return measure_cells(
            cells.vertices,
            cells.start,
            np.ascontiguousarray(points),
            *self._rings,
            which,
            collect,
            *self._land_grid(len(points)),
        )

    def _cells(self, points: np.ndarray, offsets: np.ndarray) -> _Cells:
        """Unclipped convex cells."""
        s = self._scale
        p = (points - self._center) / s
        lam = offsets / (s * s)
        lam = lam - lam.mean()
        # Four far-away generators bound the outer cells.
        far = 10.0
        ghosts = np.array([[-far, -far], [far, -far], [far, far], [-far, far]])
        allp = np.vstack([p, ghosts])
        weight = np.concatenate([lam, np.zeros(4)])
        # The order only affects how long the construction takes, and many offsets are tried for the same points.
        if self._order is None or self._order[0] is not points:
            self._order = points, insertion_order(p)
        ok, vertices, start, owner, across = power_cells(allp[:, 0].copy(), allp[:, 1].copy(), weight, self._order[1])
        if ok:
            return _Cells(vertices * s + self._center, start, owner, across)
        return self._cells_of_hull(allp, weight)

    def _cells_of_hull(self, allp: np.ndarray, weight: np.ndarray) -> _Cells:
        """:meth:`_cells` via the lower convex hull of the lifted generators, which Qhull builds.

        For the degenerate inputs on which the compiled construction gives up. *allp* and *weight* are the scaled
        generators with the four far-away ones at the end.
        """
        n = len(allp) - 4
        s = self._scale
        z = np.einsum("ij,ij->i", allp, allp) - weight
        try:
            hull = ConvexHull(np.column_stack([allp, z]))
        except QhullError:
            hull = ConvexHull(np.column_stack([allp, z]), qhull_options="QJ")
        eq = hull.equations
        lower = np.flatnonzero(eq[:, 2] < 0.0)
        # Each lower facet is dual to a vertex of the power diagram.
        vertices = -eq[lower, :2] / (2.0 * eq[lower, 2:3]) * s + self._center

        # Around generator i, the facet (i, j, k), counterclockwise in the plane, is followed by the one on the other
        # side of its edge (i, k); the side of cell i between their two vertices is the bisector of i and k.
        triangles = hull.simplices[lower]
        a, b, c = allp[triangles[:, 0]], allp[triangles[:, 1]], allp[triangles[:, 2]]
        clockwise = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) < (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        triangles = np.where(clockwise[:, None], triangles[:, [0, 2, 1]], triangles)
        owner: NDArray = triangles.ravel()
        here: NDArray = triangles[:, [1, 2, 0]].ravel()
        across: NDArray = triangles[:, [2, 0, 1]].ravel()
        facet: NDArray = np.repeat(np.arange(len(lower)), 3)
        real = owner < n
        owner, here, across, facet = owner[real], here[real], across[real], facet[real]
        key = owner.astype(np.int64) * (n + 4) + here
        order = np.argsort(key)
        owner, across, facet, key = owner[order], across[order], facet[order], key[order]
        following = np.minimum(np.searchsorted(key, owner.astype(np.int64) * (n + 4) + across), max(len(key) - 1, 0))
        start = np.searchsorted(owner, np.arange(n + 1)).astype(np.int64)
        walk = walk_cells(start, following.astype(np.int64))
        owner, across, facet = owner[walk], across[walk], facet[walk]
        return _Cells(np.ascontiguousarray(vertices[facet]), start, owner, across)

    def _diagram(self, points: np.ndarray, offsets: np.ndarray) -> _Diagram:
        """Power diagram with the areas, moments and edge lengths inside the boundary."""
        cells = self._cells(points, offsets)
        moments, side_length = self._measure(cells, points)[:2]
        # Every shared edge once; a side towards a far-away generator lies outside the boundary.
        shared = (cells.across < len(points)) & (cells.owner < cells.across)
        return _Diagram(
            cells,
            np.maximum(moments[0], 0.0),
            cells.owner[shared],
            cells.across[shared],
            np.maximum(side_length[shared], 0.0),
            moments,
        )

    @staticmethod
    def _centroids(points: np.ndarray, moments: np.ndarray) -> np.ndarray:
        """Centroid of each cell; the generator for a cell without area."""
        centroids = points.copy()
        sized = moments[0] > 0.0
        centroids[sized] += (moments[1:, sized] / moments[0, sized]).T
        return centroids

    def centroids(self, points: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Area and centroid of each power cell inside the boundary; the generator stands for the centroid of a cell
        without area."""
        points = self._separate_duplicates(points)
        moments = self._measure(self._cells(points, offsets), points)[0]
        return np.maximum(moments[0], 0.0), self._centroids(points, moments)

    def cells(self, points: np.ndarray, offsets: np.ndarray) -> np.ndarray:
        """The power cells inside the boundary."""
        return self._clip(self._cells(self._separate_duplicates(points), offsets).polygons())

    def _clip(self, raw: np.ndarray) -> np.ndarray:
        return clip_together(raw, np.arange(len(raw)), len(raw), self.boundary)

    # -- solve ------------------------------------------------------------

    def _separate_duplicates(self, points: np.ndarray) -> np.ndarray:
        """Move coincident generators apart by a negligible distance.

        Two generators at the same position cannot be told apart by any
        offsets, so one of them would keep an empty cell.
        """
        _, counts = np.unique(points, axis=0, return_counts=True)
        if (counts == 1).all():
            return points
        points = points.copy()
        eps = 1e-9 * self._scale
        seen: dict[tuple[float, float], int] = {}
        for i, xy in enumerate(map(tuple, points)):
            k = seen.get(xy, 0)
            if k:
                points[i] += eps * k * np.array([np.cos(k), np.sin(k)])
            seen[xy] = k + 1
        return points

    def _step(self, points: np.ndarray, d: _Diagram, residual: np.ndarray, damping: float) -> np.ndarray:
        """Damped Newton direction; the (negated) Hessian of ``F`` has the shared edge lengths inside the boundary."""
        n = len(points)
        dist = np.linalg.norm(points[d.edge_i] - points[d.edge_j], axis=1)
        c = d.edge_len / (2.0 * np.maximum(dist, 1e-300))
        rows = np.concatenate([d.edge_i, d.edge_j, d.edge_i, d.edge_j])
        cols = np.concatenate([d.edge_j, d.edge_i, d.edge_i, d.edge_j])
        vals = np.concatenate([-c, -c, c, c])
        return damped_solve(coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr(), residual, damping)

    def _revive(
        self, points: np.ndarray, targets: np.ndarray, lam: np.ndarray, d: _Diagram
    ) -> tuple[np.ndarray, _Diagram]:
        """Raise the offset of each cell without area until it holds some land.

        A cell has area as soon as its offset exceeds the lowest value ``psi_i(v)`` over the
        vertices ``v`` of the clipped cells (``psi_i`` is the largest offset at which
        ``v`` still belongs to another cell, a piecewise linear function of ``v`` whose
        minimum over the land lies at such a vertex).  The offset is raised past that
        level by the largest fraction of its distance that leaves the area below the
        target, so ``F`` increases.  Raising a cell can empty another one; the pass
        repeats a few times.
        """
        # The passes only need the cells and their areas; the whole diagram is built once at the end.
        cells, areas, start_lam = d.cells, d.areas, lam
        for _ in range(6):
            empty = np.flatnonzero(areas <= 0.0)
            if not len(empty):
                break
            verts, cell, at_corner = self._measure(cells, points, collect=True)[2:]
            # Where two sides of a cell meet, the clipping can leave a vertex that is off the land.
            on_land = np.ones(len(verts), dtype=bool)
            on_land[at_corner] = sh.intersects_xy(self.boundary, verts[at_corner, 0], verts[at_corner, 1])
            verts, cell = verts[on_land], cell[on_land]
            # The power of a vertex to the cell that it is a vertex of is the lowest of its powers to all cells.
            nearest = ((verts - points[cell]) ** 2).sum(axis=1) - lam[cell]
            level = lowest_powers(verts, nearest, np.ascontiguousarray(points[empty]))
            gap = level - lam[empty]
            frac = np.full(len(empty), 0.5)
            which = np.zeros(len(points), dtype=bool)
            which[empty] = True
            trial_lam = lam
            for _ in range(40):
                trial_lam = lam.copy()
                trial_lam[empty] = level + frac * gap
                area = self._measure(self._cells(points, trial_lam), points, which)[0][0, empty]
                over = area > targets[empty]
                if not over.any():
                    break
                # A cell's area grows about quadratically with its offset above the level.
                frac[over] *= np.minimum(0.5, 0.7 * np.sqrt(targets[empty][over] / area[over]))
            lam = trial_lam
            cells = self._cells(points, lam)
            areas = np.maximum(self._measure(cells, points)[0][0], 0.0)
        if lam is not start_lam:
            d = self._diagram(points, lam)
        return lam, d

    def _solve(
        self, points: np.ndarray, targets: np.ndarray, lam: np.ndarray, d: _Diagram, rtol: float, max_iter: int
    ) -> tuple[np.ndarray, _Diagram, bool]:
        """Ascent on the dual function from ``lam``; returns the offsets, the diagram and whether it converged."""
        lam, d = self._revive(points, targets, lam, d)

        def trial(lam: np.ndarray, step: np.ndarray, t: float) -> tuple[np.ndarray, _Diagram]:
            return lam + t * step, self._diagram(points, lam + t * step)

        def after(lam0: np.ndarray, d0: _Diagram, lam1: np.ndarray, d1: _Diagram) -> tuple[np.ndarray, _Diagram]:
            lam1, d1 = self._revive(points, targets, lam1, d1)
            return lam1, d1

        return ascend(
            lam,
            d,
            iterations=max_iter,
            direction=lambda d, damping: self._step(points, d, targets - d.areas, damping),
            trial=trial,
            target=targets,
            areas=lambda d: d.areas,
            done=lambda lam, d: bool(np.max(np.abs(targets - d.areas) / targets) <= rtol),
            after=after,
            halvings=3,
            smaller_residual=True,
        )

    def fit(
        self,
        points: np.ndarray,
        targets: np.ndarray,
        offsets: np.ndarray | None = None,
        *,
        rtol: float = 0.01,
        max_iter: int = 500,
        want_cells: bool = True,
    ) -> PowerFit:
        """Solve the offsets whose clipped power cells have the target areas.

        Parameters
        ----------
        points : ndarray, shape (G, 2)
            Generators, held fixed.
        targets : ndarray, shape (G,)
            Positive target areas; they should sum to the boundary area.
        offsets : ndarray or None
            Starting offsets (warm start).  ``None`` starts from zero.
        rtol : float
            Stop once every cell is within this relative error of its target.
        max_iter : int
            Maximum number of Newton steps.  A start far from the solution, with many cells of very different
            targets, needs about a hundred; the ascent ends earlier when no step is accepted.

        Returns
        -------
        PowerFit
        """
        lam = np.zeros(len(points)) if offsets is None else np.asarray(offsets, dtype=float).copy()
        points = self._separate_duplicates(points)
        lam, d, converged = self._solve(points, targets, lam, self._diagram(points, lam), rtol, max_iter)
        cells = self._clip(d.cells.polygons()) if want_cells else np.empty(0, dtype=object)
        centroids = self._centroids(points, d.moments)
        return PowerFit(offsets=lam, cells=cells, areas=d.areas, centroids=centroids, converged=converged)
