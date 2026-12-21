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
offsets, and a step is accepted only if it increases ``F``.  This also holds
for a boundary of separate parts (islands), where a cell that does not reach
its own land or other land has no edge and no area to differentiate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
import shapely as sh
from scipy.sparse import coo_matrix
from scipy.sparse import identity as sparse_identity
from scipy.sparse.linalg import spsolve
from scipy.spatial import ConvexHull, QhullError

from ._base import _keep_polygonal


def nonempty_offsets(points: np.ndarray, offsets: np.ndarray, max_passes: int = 5, margin: float = 0.0) -> np.ndarray:
    """Raise offsets until every generator lies inside its own power cell.

    A generator's cell becomes empty once its offset falls far enough below a
    neighbor's.  ``lambda_i >= max_j(lambda_j - (1 - margin) |p_i - p_j|^2)``
    keeps ``p_i`` inside cell *i*; raising one offset raises other generators'
    floors, hence the (usually single-pass) repetition.  With ``margin > 0``
    the generator lies strictly inside, so the cell has positive area; the
    repetition then reaches a fixed point (a longer chain of raised offsets
    needs more passes).
    """
    sq = np.einsum("ij,ij->i", points, points)
    d2 = (1.0 - margin) * (sq[:, None] + sq[None, :] - 2.0 * (points @ points.T))
    np.fill_diagonal(d2, np.inf)
    for _ in range(max_passes):
        floor = (offsets[None, :] - d2).max(axis=1)
        raised = np.maximum(offsets, floor)
        if np.array_equal(raised, offsets):
            break
        offsets = raised
    return offsets


def _area(geoms: np.ndarray, centers: np.ndarray | None) -> np.ndarray:
    return sh.area(geoms)


def _length(geoms: np.ndarray, centers: np.ndarray | None) -> np.ndarray:
    return sh.length(geoms)


def _second_moment(geoms: np.ndarray, centers: np.ndarray | None) -> np.ndarray:
    """Integral of ``|x - c|^2`` over each geometry, ``c`` its row of ``centers`` (non-polygonal parts add 0)."""
    centers = cast(np.ndarray, centers)
    parts, owner = sh.get_parts(geoms, return_index=True)
    polygons = sh.get_type_id(parts) == 3
    parts, owner = parts[polygons], owner[polygons]
    out = np.zeros(len(geoms))
    if not len(parts):
        return out
    rings, ring_part = sh.get_rings(parts, return_index=True)
    coords, ring_of = sh.get_coordinates(rings, return_index=True)
    xy = coords - centers[owner[ring_part[ring_of]]]
    same = ring_of[1:] == ring_of[:-1]
    x0, y0, x1, y1 = xy[:-1, 0], xy[:-1, 1], xy[1:, 0], xy[1:, 1]
    cross = x0 * y1 - x1 * y0
    second = cross * (x0 * x0 + x0 * x1 + x1 * x1 + y0 * y0 + y0 * y1 + y1 * y1) / 12.0
    k = ring_of[:-1][same]
    moment = np.bincount(k, weights=second[same], minlength=len(rings))
    twice_area = np.bincount(k, weights=cross[same], minlength=len(rings))
    # Orientation-free value of each ring; the first ring of a polygon is its shell, the others are holes.
    moment *= np.sign(twice_area)
    shell = np.r_[True, ring_part[1:] != ring_part[:-1]]
    return np.bincount(owner[ring_part], weights=np.where(shell, moment, -moment), minlength=len(geoms))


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
    converged : bool
        ``True`` when every cell is within the relative tolerance of its target.
    """

    offsets: np.ndarray
    cells: np.ndarray
    areas: np.ndarray
    converged: bool


@dataclass
class _Diagram:
    raw: np.ndarray  # unclipped convex cells (empty Polygon for an empty cell)
    areas: np.ndarray  # areas inside the boundary
    edge_i: np.ndarray
    edge_j: np.ndarray
    edge_len: np.ndarray  # shared-edge lengths inside the boundary
    moment: np.ndarray  # integral of |x - p_i|^2 over the part of cell i inside the boundary


class ClippedPowerDiagram:
    """Power diagrams of varying generators and offsets inside one fixed boundary.

    Areas and edge lengths inside the boundary are measured on a grid of
    boundary tiles, so a cell is only intersected with the few tiles it
    overlaps; cells and edges that lie inside the boundary are measured
    directly.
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
        self._tiles = np.array([t for t in tiles if not t.is_empty and t.area > 0.0], dtype=object)
        self._tree = sh.STRtree(self._tiles)

    # -- geometry ---------------------------------------------------------

    def _measure(self, geoms: np.ndarray, *measures, centers: np.ndarray | None = None) -> np.ndarray:
        """Each measure of each geometry inside the boundary, shape (len(measures), n).

        A measure maps geometries (and their ``centers``, the generator of each) to
        values, e.g. area or length, or the second moment about the generator.
        """
        inside = sh.contains_properly(self.boundary, geoms)
        out = np.array([np.where(inside, m(geoms, centers), 0.0) for m in measures])
        idx = np.where(~inside)[0]
        if len(idx):
            gi, ti = self._tree.query(geoms[idx], predicate="intersects")
            parts = sh.intersection(geoms[idx][gi], self._tiles[ti])
            part_centers = None if centers is None else centers[idx][gi]
            for k, m in enumerate(measures):
                out[k, idx] += np.bincount(gi, weights=m(parts, part_centers), minlength=len(idx))
        return out

    def _diagram(self, points: np.ndarray, offsets: np.ndarray) -> _Diagram:
        """Power diagram with the areas, moments and edge lengths inside the boundary."""
        raw, a, b, ends = self._hull(points, offsets)
        edge_len = self._measure(sh.linestrings(ends), _length)[0] if len(a) else np.zeros(0)
        areas, moment = self._measure(raw, _area, _second_moment, centers=points)
        return _Diagram(raw, areas, a, b, edge_len, moment)

    def _areas_of(self, points: np.ndarray, offsets: np.ndarray, which: np.ndarray) -> np.ndarray:
        """Areas inside the boundary of the power cells ``which`` only."""
        raw = self._hull(points, offsets)[0]
        return self._measure(raw[which], _area)[0]

    def _hull(self, points: np.ndarray, offsets: np.ndarray):
        """Unclipped cells and the generator pairs and end points of their shared edges, via the lower convex hull of the lifted generators."""
        n = len(points)
        s = self._scale
        p = (points - self._center) / s
        lam = offsets / (s * s)
        lam = lam - lam.mean()
        # Four far-away generators bound the outer cells.
        far = 10.0
        ghosts = np.array([[-far, -far], [far, -far], [far, far], [-far, far]])
        allp = np.vstack([p, ghosts])
        z = np.einsum("ij,ij->i", allp, allp) - np.concatenate([lam, np.zeros(4)])
        try:
            hull = ConvexHull(np.column_stack([allp, z]))
        except QhullError:
            hull = ConvexHull(np.column_stack([allp, z]), qhull_options="QJ")
        eq = hull.equations
        lower = eq[:, 2] < 0.0
        simplices = hull.simplices
        # Each lower facet is dual to a power-diagram vertex.
        vertices = -eq[:, :2] / (2.0 * eq[:, 2:3]) * s + self._center

        lower_idx = np.where(lower)[0]
        owner = simplices[lower_idx].ravel()
        facet = np.repeat(lower_idx, 3)
        order = np.argsort(owner, kind="stable")
        owner, facet = owner[order], facet[order]
        starts = np.searchsorted(owner, np.arange(n + 1))
        counts = np.diff(starts)
        real_owner = owner < n
        owner, facet = owner[real_owner], facet[real_owner]
        v = vertices[facet]
        mean = (
            np.column_stack([np.bincount(owner, weights=v[:, k], minlength=n) for k in (0, 1)])
            / np.maximum(counts, 1)[:, None]
        )
        angle = np.arctan2(v[:, 1] - mean[owner, 1], v[:, 0] - mean[owner, 0])
        order = np.lexsort((angle, owner))
        v, owner = v[order], owner[order]
        keep = counts[owner] >= 3
        raw = np.full(n, sh.Polygon(), dtype=object)
        full = np.where(counts >= 3)[0]
        if len(full):
            raw[full] = sh.polygons(sh.linearrings(v[keep], indices=np.searchsorted(full, owner[keep])))

        # Edge between generators a and b: the segment joining the vertices of
        # the two lower facets that share the hull edge (a, b).
        nb = hull.neighbors[lower_idx]  # (F, 3): facet opposite each vertex
        f_idx = np.repeat(lower_idx, 3)
        g_idx = nb.ravel()
        k_idx = np.tile(np.arange(3), len(lower_idx))
        keep = lower[g_idx] & (g_idx > f_idx)
        f_idx, g_idx, k_idx = f_idx[keep], g_idx[keep], k_idx[keep]
        tri = simplices[f_idx]
        a = tri[np.arange(len(tri)), (k_idx + 1) % 3]
        b = tri[np.arange(len(tri)), (k_idx + 2) % 3]
        real = (a < n) & (b < n)
        a, b, f_idx, g_idx = a[real], b[real], f_idx[real], g_idx[real]
        return raw, a, b, np.stack([vertices[f_idx], vertices[g_idx]], axis=1)

    def _land_vertices(self, raw: np.ndarray) -> np.ndarray:
        """Vertices of the cells inside the boundary (of the boundary tiles they overlap; every one lies on land)."""
        inside = sh.contains_properly(self.boundary, raw)
        out = [sh.get_coordinates(raw[inside])]
        idx = np.where(~inside)[0]
        if len(idx):
            gi, ti = self._tree.query(raw[idx], predicate="intersects")
            out.append(sh.get_coordinates(sh.intersection(raw[idx][gi], self._tiles[ti])))
        return np.vstack(out)

    def _clip(self, raw: np.ndarray) -> np.ndarray:
        inside = sh.contains_properly(self.boundary, raw)
        cells = raw.copy()
        need = np.where(~inside)[0]
        if len(need):
            cells[need] = [_keep_polygonal(c) for c in sh.intersection(raw[need], self.boundary)]
        return cells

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

    @staticmethod
    def _dual(lam: np.ndarray, targets: np.ndarray, d: _Diagram) -> float:
        """The concave dual function ``F`` at ``lam`` (its gradient is ``targets - d.areas``)."""
        return float(np.dot(lam - lam.mean(), targets - d.areas) + d.moment.sum())

    def _step(self, points: np.ndarray, d: _Diagram, residual: np.ndarray, damping: float) -> np.ndarray:
        """Damped Newton direction ``(H + damping * h I) step = residual``.

        ``H`` is the (negated) Hessian of ``F``; ``h`` is the median of its positive diagonal
        entries.  A cell without an edge inside the boundary has no diagonal entry, so
        the damping alone sets its step.
        """
        n = len(points)
        dist = np.linalg.norm(points[d.edge_i] - points[d.edge_j], axis=1)
        c = d.edge_len / (2.0 * np.maximum(dist, 1e-300))
        rows = np.concatenate([d.edge_i, d.edge_j, d.edge_i, d.edge_j])
        cols = np.concatenate([d.edge_j, d.edge_i, d.edge_i, d.edge_j])
        vals = np.concatenate([-c, -c, c, c])
        hess = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        diag = hess.diagonal()
        typical = float(np.median(diag[diag > 0.0])) if (diag > 0.0).any() else 1.0
        # The Laplacian is singular (a common offset shift changes nothing); the tiny
        # ridge selects one solution.
        shift = (1e-12 + damping) * typical
        step = spsolve((hess + shift * sparse_identity(n)).tocsc(), residual - residual.mean())
        return step - step.mean()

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
        for _ in range(6):
            empty = np.where(d.areas <= 0.0)[0]
            if not len(empty):
                break
            verts = self._land_vertices(d.raw)
            others = np.setdiff1d(np.arange(len(points)), empty)
            level = np.full(len(empty), np.inf)
            centre = points.mean(axis=0)
            shifted = points - centre
            sq = (shifted**2).sum(axis=1)
            for start in range(0, len(verts), 20000):
                v = verts[start : start + 20000]
                d2 = ((v - centre) ** 2).sum(axis=1)[:, None] + sq[None, :] - 2.0 * (v - centre) @ shifted.T
                nearest = (d2[:, others] - lam[None, others]).min(axis=1)
                level = np.minimum(level, (d2[:, empty] - nearest[:, None]).min(axis=0))
            gap = level - lam[empty]
            frac = np.full(len(empty), 0.5)
            trial_lam = lam
            for _ in range(40):
                trial_lam = lam.copy()
                trial_lam[empty] = level + frac * gap
                area = self._areas_of(points, trial_lam, empty)
                over = area > targets[empty]
                if not over.any():
                    break
                # A cell's area grows about quadratically with its offset above the level.
                frac[over] *= np.minimum(0.5, 0.7 * np.sqrt(targets[empty][over] / area[over]))
            lam = trial_lam
            d = self._diagram(points, lam)
        return lam, d

    def _solve(
        self, points: np.ndarray, targets: np.ndarray, lam: np.ndarray, d: _Diagram, rtol: float, max_iter: int
    ) -> tuple[np.ndarray, _Diagram, bool]:
        """Ascent on the dual function from ``lam``; returns the offsets, the diagram and whether it converged."""
        lam, d = self._revive(points, targets, lam, d)
        f = self._dual(lam, targets, d)
        damping = 1e-6
        for it in range(max_iter + 1):
            residual = targets - d.areas
            if np.max(np.abs(residual) / targets) <= rtol:
                return lam, d, True
            if it == max_iter:
                break
            accepted = None
            noise = 1e-14 * (abs(f) + d.moment.sum())
            for _ in range(10):
                step = self._step(points, d, residual, damping)
                slope = float(residual @ step)
                t = 1.0
                while t > 0.1 and accepted is None:
                    trial = self._diagram(points, lam + t * step)
                    f_trial = self._dual(lam + t * step, targets, trial)
                    if f_trial >= f + 1e-4 * t * slope - noise:
                        accepted = (t, trial)
                    else:
                        t *= 0.5
                if accepted is not None:
                    break
                damping *= 10.0
            if accepted is None:
                break
            t, d = accepted
            lam = lam + t * step
            lam, d = self._revive(points, targets, lam, d)
            f = self._dual(lam, targets, d)
            damping = damping * 0.3 if t == 1.0 else damping
        return lam, d, False

    def fit(
        self,
        points: np.ndarray,
        targets: np.ndarray,
        offsets: np.ndarray | None = None,
        *,
        rtol: float = 0.01,
        max_iter: int = 50,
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
            Maximum number of Newton steps.

        Returns
        -------
        PowerFit
        """
        lam = np.zeros(len(points)) if offsets is None else np.asarray(offsets, dtype=float).copy()
        points = self._separate_duplicates(points)
        lam, d, converged = self._solve(points, targets, lam, self._diagram(points, lam), rtol, max_iter)
        cells = self._clip(d.raw) if want_cells else np.empty(0, dtype=object)
        return PowerFit(offsets=lam, cells=cells, areas=d.areas, converged=converged)
