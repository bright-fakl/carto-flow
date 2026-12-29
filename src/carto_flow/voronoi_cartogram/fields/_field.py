"""Lloyd relaxation of exact polygon cells inside a boundary.

A cell is a power cell: a place belongs to the generator that minimizes ``|x - p_i|^2 - lambda_i``. With area control
the offsets ``lambda_i`` are solved for the target areas; without it they stay zero, which gives plain Voronoi cells.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import shapely
from shapely.geometry import Point

from ...geo_utils.interior import interior_point
from ._geometry import drop_sliver_holes
from ._moment_kernels import nearest_on_segments
from ._outline import ElasticOutline
from ._power import ClippedPowerDiagram, PowerFit

# Relative area tolerance of the offset solve of each relaxation step (or the
# tolerance of the final cells, if that is tighter).  The positions that the
# steps lead to depend on how far the areas are off: with 0.01 and more, start
# points moved by a meter rearranged parts of a map.
STEP_AREA_TOL = 1e-3
#: Moves in a row that reverse a point's previous move after which its step is halved at each further reversal; after as
#: many moves in a row that do not, it doubles again.
BOUNCE_MOVES = 8


class CellField:
    """Generators and their cells inside a boundary, relaxed one Lloyd step at a time.

    Parameters
    ----------
    points : np.ndarray, shape (n, 2)
        Initial generator positions.
    boundary : shapely.Geometry
        Outer boundary polygon (or MultiPolygon).
    weights : array-like of float or None
        One value per generator, zero or positive with at least one positive. With area control the cell areas follow
        them (None: equal areas). They also drive an elastic outline.
    area_control : bool
        ``True`` solves the offsets for the target areas; ``False`` gives plain Voronoi cells.
    area_tol : float
        Relative area tolerance of the final power cells.
    adj_pairs, intra_adj_pairs : list of (int, int) or None
        Adjacent generator pairs of the two topology springs.
    adjacency_spring, intra_group_spring : float
        Strengths of the springs over ``adj_pairs`` and ``intra_adj_pairs``.
    generator_anchor : float
        In ``[0, 1]``: each step moves the generators toward
        ``(1 - generator_anchor) * centroid + generator_anchor * start``. ``0`` is plain Lloyd relaxation.
    elasticity : float
        In ``[0, 1]``; above ``0`` the boundary is deformed by an :class:`ElasticOutline`.
    geometries : sequence of shapely Geometry or None
        Input regions, one per generator. Required with ``elasticity > 0``.
    grid_resolution : int
        Grid of the elastic outline.
    """

    def __init__(
        self,
        points: np.ndarray,
        boundary,
        *,
        weights=None,
        area_control: bool = True,
        area_tol: float = 0.01,
        adj_pairs: list[tuple[int, int]] | None = None,
        intra_adj_pairs: list[tuple[int, int]] | None = None,
        adjacency_spring: float = 0.0,
        intra_group_spring: float = 0.0,
        generator_anchor: float = 0.0,
        elasticity: float = 0.0,
        geometries=None,
        grid_resolution: int = 300,
    ) -> None:
        if not isinstance(points, np.ndarray) or points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("points must be a numpy array of shape (n, 2)")
        self.points = points.astype(float).copy()
        # share of its move that each point takes, and what decides it
        self._step_size = np.ones(len(self.points))
        self._last_move = np.zeros_like(self.points)
        self._reversals: np.ndarray = np.zeros(len(self.points), dtype=np.int64)  # in a row; negative: not reversing
        n = len(points)
        # Degenerate interior rings left over from the coverage union break GEOS overlay at cell-clipping time (see
        # drop_sliver_holes).
        self._boundary = drop_sliver_holes(boundary)
        shapely.prepare(self._boundary)
        values = None
        if weights is not None:
            w = np.asarray(weights, dtype=np.float64).ravel()
            if w.shape != (n,):
                raise ValueError(f"weights must have length {n}, got {w.shape}")
            if (w < 0).any() or not (w > 0).any():
                raise ValueError("weights must not be negative, and at least one must be positive")
            values = w / w.mean()
        # Cell weights: the areas that the offsets are solved for; None without area control.
        self._weights = (np.ones(n) if values is None else values) if area_control else None
        self._area_tol = float(area_tol)
        self._offsets = np.zeros(n, dtype=np.float64)
        self.power_fit: PowerFit | None = None
        self._power_diagram: ClippedPowerDiagram | None = None

        # Springs: pairs, strength and, with values that the cell areas follow, rest lengths from the cell sizes.
        sizes = values if area_control else None
        self._springs = []
        for pairs, strength in ((adj_pairs, adjacency_spring), (intra_adj_pairs, intra_group_spring)):
            if pairs and strength != 0.0:
                i, j = np.asarray(pairs, dtype=np.intp).T
                rest = None if sizes is None else np.sqrt(sizes)[i] + np.sqrt(sizes)[j]
                self._springs.append((i, j, rest, strength))

        if not (0.0 <= generator_anchor <= 1.0):
            raise ValueError(f"generator_anchor must be in [0, 1], got {generator_anchor}")
        self._generator_anchor = float(generator_anchor)
        # Anchor positions: the initial generators, carried along by the flow of an elastic outline.
        self._anchors = self.points.copy() if self._generator_anchor > 0.0 else None

        self.outline: ElasticOutline | None = None
        if elasticity > 0.0:
            if geometries is None:
                raise ValueError("an elastic outline needs the input geometries")
            self.outline = ElasticOutline(
                self._boundary,
                geometries,
                np.ones(n) if values is None else values,
                elasticity=elasticity,
                resolution=grid_resolution,
                cell_radius=np.sqrt(float(self._boundary.area) / n),
            )

    @property
    def area_control(self) -> bool:
        """Whether the cells have target areas."""
        return self._weights is not None

    @property
    def boundary(self):
        """The current boundary of the cells."""
        return self._boundary if self.outline is None else self.outline.boundary

    def get_points(self) -> np.ndarray:
        """Return current point positions, shape (n, 2)."""
        return self.points.copy()

    def in_transition(self) -> bool:
        """Whether the run is still changing what the points settle to."""
        return self.outline is not None and not self.outline.done

    # -- Cells ------------------------------------------------------------

    def _diagram(self) -> ClippedPowerDiagram:
        """Power diagrams inside the current boundary."""
        boundary = self.boundary
        if self._power_diagram is None or self._power_diagram.boundary is not boundary:
            self._power_diagram = ClippedPowerDiagram(boundary)
        return self._power_diagram

    def _targets(self) -> tuple[np.ndarray, np.ndarray]:
        """Target area of each cell, a share of the current boundary, and the cells that have one (a generator of
        weight zero has no cell)."""
        weights = cast(np.ndarray, self._weights)
        targets = weights / weights.sum() * float(self.boundary.area)
        return targets, targets > 0.0

    def _solve_offsets(self, rtol: float, want_cells: bool) -> PowerFit:
        """Offsets of the cells with a target, from the current ones."""
        targets, sized = self._targets()
        return self._diagram().fit(
            self.points[sized], targets[sized], self._offsets[sized], rtol=rtol, want_cells=want_cells
        )

    def get_cells(self) -> np.ndarray:
        """The cells inside the current boundary.

        With area control they are solved to ``area_tol``, starting from the relaxation's offsets, without changing
        the relaxation state; the solve is stored in :attr:`power_fit`. A generator without a target has an empty
        cell. Plain cells that hold no land are points.
        """
        if not self.area_control:
            cells = self._diagram().cells(self.points, self._offsets)
            for i in np.flatnonzero(shapely.area(cells) == 0.0):
                cells[i] = Point(self.points[i])
            return cells
        sized = self._targets()[1]
        self.power_fit = self._solve_offsets(self._area_tol, want_cells=True)
        if sized.all():
            return self.power_fit.cells
        cells = np.full(len(sized), shapely.Polygon(), dtype=object)
        cells[sized] = self.power_fit.cells
        return cells

    # -- Lloyd step ---------------------------------------------------------

    def relax(self) -> None:
        """Run one Lloyd step: move every generator toward the centroid of its cell.

        With area control, the offsets are solved first, so that the cells whose centroids are taken have their target
        areas. An elastic outline moves first, so that the cells lie in the updated boundary.
        """
        if self.outline is not None:
            self.points, self._anchors = self.outline.step(self.points, self._anchors)

        if self.area_control:
            sized = self._targets()[1]
            fit = self._solve_offsets(min(STEP_AREA_TOL, self._area_tol), want_cells=False)
            self._offsets[sized] = fit.offsets
            centroids = self.points.copy()
            centroids[sized] = fit.centroids
        else:
            centroids = self._diagram().centroids(self.points, self._offsets)[1]
        target = centroids
        if self._anchors is not None:
            target = (1.0 - self._generator_anchor) * target + self._generator_anchor * self._anchors

        before = self.points
        spring = self._spring_displacement()
        move = (target - before) + spring
        # A point that keeps reversing its move bounces between two spots without getting nearer to the one between
        # them: its steps get shorter until it stops, and longer again once it moves on.
        reversed_ = (move * self._last_move).sum(axis=1) < 0
        self._reversals = np.where(reversed_, np.maximum(self._reversals, 0) + 1, np.minimum(self._reversals, 0) - 1)
        lengthen = self._reversals <= -BOUNCE_MOVES
        self._step_size[self._reversals >= BOUNCE_MOVES] /= 2.0
        self._step_size[lengthen] = np.minimum(2.0 * self._step_size[lengthen], 1.0)
        self._reversals[lengthen] = 0
        self.points = before + (target - before) + spring - (1.0 - self._step_size)[:, None] * move
        self._constrain_points()
        self._last_move = self.points - before

        if self.area_control:
            # The offsets move with the generators: a generator keeps its power
            # |x - p|^2 - lambda at the centroid of its cell, so the next solve
            # starts close to its solution.
            moved = ((centroids - self.points) ** 2).sum(axis=1) - ((centroids - before) ** 2).sum(axis=1)
            self._offsets[sized] += moved[sized]

    def _spring_displacement(self) -> np.ndarray:
        """Displacement of the generators by the topology springs.

        A spring only pulls. Its rest length follows the cell sizes where the pair has them, else it is the median
        distance of the pairs.
        """
        n = len(self.points)
        result = np.zeros_like(self.points)
        for i, j, rest_raw, strength in self._springs:
            vecs = self.points[j] - self.points[i]
            dist = np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-10)
            rest: np.ndarray | float
            if rest_raw is not None:
                alpha = float(dist.mean()) / float(rest_raw.mean())
                rest = (alpha * rest_raw)[:, None]
            else:
                rest = float(np.median(dist))
            force = np.maximum(dist - rest, 0.0) / dist * vecs
            delta = np.zeros_like(self.points)
            np.add.at(delta, i, force)
            np.add.at(delta, j, -force)
            delta /= np.bincount(np.concatenate([i, j]), minlength=n).clip(min=1)[:, None]
            result += strength * delta
        return result

    def _constrain_points(self) -> None:
        """Hard-snap any point outside the active boundary back to its edge."""
        check = self.boundary
        outside = np.flatnonzero(~shapely.contains_xy(check, self.points[:, 0], self.points[:, 1]))
        if not len(outside):
            return
        cache = getattr(self, "_edges", None)
        if cache is None or cache[0] is not check:
            # The edges of every ring, the part of each and a point inside each part.
            parts = shapely.get_parts(check)
            rings, part = shapely.get_rings(parts, return_index=True)
            xy, ring = shapely.get_coordinates(rings, return_index=True)
            same = ring[1:] == ring[:-1]
            references = np.array([interior_point(p).coords[0] for p in parts])
            cache = self._edges = (check, xy[:-1][same], xy[1:][same], part[ring[:-1][same]], references)
        _, starts, ends, part, references = cache
        nearest, segment = nearest_on_segments(self.points[outside], starts, ends)
        # Nudge inward: toward the point inside the part that owns the edge.
        inward = references[part[segment]] - nearest
        length = np.linalg.norm(inward, axis=1)
        nudge = np.where(length[:, None] > 1e-10, inward / np.maximum(length, 1e-300)[:, None] * 1e-6, 0.0)
        self.points[outside] = nearest + nudge
