"""Energy, area constraints and step safety of one mesh.

The vertex positions minimize

    (1 - strength) * anchor + strength * tension + coast_weight * coast

subject to one area constraint per polygon part. ``anchor`` is the mean squared vertex displacement from the
original positions and ``coast`` the mean squared distance of the coast vertices from the original outline, both in
units of the local target region area. ``tension`` is the boundary length, with shared borders weighted by
(2 - stickiness) / 2 in each of their two regions, divided by the total perimeter of disks with the target areas.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import shapely

from . import _kernels as K
from .mesh import WATER, Mesh, topology


class Factorization:
    """Sparse LU factorization with compiled triangular solves. With q, the factors are those of A[q][:, q]."""

    def __init__(self, A: sp.csc_matrix, q: np.ndarray | None = None):
        # small supernodes are faster on these nearly one-dimensional meshes
        lu = spla.splu(
            A, permc_spec="MMD_AT_PLUS_A" if q is None else "NATURAL", diag_pivot_thresh=0.01, relax=1, panel_size=1
        )
        L, U = lu.L.tocsc(), lu.U.tocsc()
        self.args = (L.indptr, L.indices, L.data, U.indptr, U.indices, U.data, lu.perm_r, lu.perm_c)
        self.q = q

    def solve(self, b: np.ndarray) -> np.ndarray:
        if self.q is None:
            return K.lu_solve(*self.args, b)
        x = np.empty_like(b)
        x[self.q] = K.lu_solve(*self.args, b[self.q])
        return x


class Problem:
    """Minimization on a fixed mesh.

    Parameters
    ----------
    mesh : Mesh
    targets : ndarray
        Target area of each region, islands included.
    anchor : ndarray
        Original position of each vertex.
    coast : ndarray of bool
        Vertices pulled to the original outline.
    outline : tuple
        (STRtree, starts, ends) of the segments of the original outline.
    strength, coast_weight, stickiness : float
        Weights of the energy.
    allow_split : bool
        Whether the last land connection between two regions may be released.
    protected : set
        Keys (see :meth:`arc_key`) of borders that must not be released.
    release_rel : float
        A releasable border shorter than this fraction of the square root of the smaller adjacent target area is
        released.
    """

    def __init__(
        self,
        mesh: Mesh,
        targets: np.ndarray,
        anchor: np.ndarray,
        coast: np.ndarray,
        outline: tuple,
        strength: float,
        coast_weight: float,
        stickiness: float,
        allow_split: bool = False,
        protected: set | frozenset = frozenset(),
        release_rel: float = 0.05,
    ):
        self.mesh, self.strength, self.coast_weight = mesh, float(strength), float(coast_weight)
        X0 = mesh.X
        self.n = n = len(X0)
        self.anchor = anchor
        self.h = mesh.spacing
        self.ei = np.concatenate([ids for *_, ids in mesh.rings])
        self.ej = np.concatenate([np.roll(ids, -1) for *_, ids in mesh.rings])
        self.eprev = np.concatenate([np.roll(ids, 1) for *_, ids in mesh.rings])
        self.ep = np.concatenate([np.full(len(ids), p) for _, p, ids in mesh.rings])
        und = np.column_stack([np.minimum(self.ei, self.ej), np.maximum(self.ei, self.ej)])
        und, inverse, count = np.unique(und, axis=0, return_inverse=True, return_counts=True)
        self.ua, self.ub = und[:, 0], und[:, 1]
        self.shared = count[inverse.ravel()] == 2  # per directed ring edge
        self.tension = np.where(self.shared, (2.0 - stickiness) / 2, 1.0)

        # target areas: islands keep their area, the parts of a region share the rest in proportion to their areas
        areas = self.part_area(X0)
        region_areas = np.bincount(mesh.part_region, areas, minlength=mesh.n_regions)
        island_areas = np.zeros(mesh.n_regions)
        for r, poly in mesh.islands:
            island_areas[r] += poly.area
        self.Tr = np.asarray(targets, float)
        self.norm = float(np.sum(2 * np.sqrt(np.pi * self.Tr)))
        # (a region whose islands exceed its target keeps a small meshed share)
        meshed = np.maximum(self.Tr - island_areas, np.minimum(0.05 * self.Tr, region_areas))
        self.Tp = meshed[mesh.part_region] * areas / region_areas[mesh.part_region]
        total, count_v = np.zeros(n), np.zeros(n)
        np.add.at(total, self.ei, self.Tr[mesh.part_region[self.ep]])
        np.add.at(count_v, self.ei, 1)
        self.Av = total / count_v  # target area scale at each vertex

        self.outline = outline
        self.coast_ids = np.where(coast)[0]
        self._candidates: tuple | None = None
        self._order: tuple | None = None

        # borders: releasable or protected
        self.owner, self.sides, self.phases, self.open_sea = topology(mesh)
        self.L0 = np.array([np.sum(np.linalg.norm(np.diff(X0[ids], axis=0), axis=1)) for ids in mesh.arcs])
        scale = np.array([np.sqrt(self.Av[ids].mean()) for ids in mesh.arcs])
        self.kind = [self._arc_kind(i, allow_split) for i in range(len(mesh.arcs))]
        for i in range(len(mesh.arcs)):
            if self.kind[i] is not None and self.arc_key(i) in protected:
                self.kind[i] = None
        self.releasable = np.array([k is not None for k in self.kind])
        smaller = [min((self.Tr[mesh.part_region[p]] for p in sd if p != WATER), default=1.0) for sd in self.sides]
        self.release_length = release_rel * np.sqrt(smaller)
        self.arc_min = np.where(self.releasable, 0.0, 0.5 * np.minimum(self.L0, 0.1 * scale))
        self.arc_row = np.concatenate([np.full(len(ids) - 1, i) for i, ids in enumerate(mesh.arcs)])
        self.arc_a = np.concatenate([ids[:-1] for ids in mesh.arcs])
        self.arc_b = np.concatenate([ids[1:] for ids in mesh.arcs])

    # ---------------------------------------------------------------- borders
    def arc_key(self, i: int) -> tuple:
        """The pair of regions (or water) on the two sides of arc i."""
        return tuple(sorted(self.mesh.part_region[p] if p != WATER else WATER for p in self.sides[i]))

    def _arc_kind(self, i: int, allow_split: bool) -> tuple | None:
        """None if arc i must stay, else (left part, right part, phase at its start, phase at its end). Only borders
        between two different regions can be released."""
        ids = self.mesh.arcs[i]
        left, right = self.sides[i]
        region = self.mesh.part_region
        if left == WATER or right == WATER or ids[0] == ids[-1] or region[left] == region[right]:
            return None
        ends = []
        for v in (ids[0], ids[-1]):
            others = self.phases[v] - {left, right}
            if len(others) != 1 or len(self.phases[v]) != 3:
                return None
            (k,) = others
            if k == WATER and not self.open_sea[v]:
                return None  # never open an enclosed gap
            ends.append(k)
        start, end = ends
        if start == WATER and end == WATER and not allow_split:
            return None  # a land connection
        if start == end or (WATER not in ends and region[start] == region[end]):
            return None
        return (left, right, start, end)

    # ---------------------------------------------------------------- geometry and energy
    def part_area(self, X: np.ndarray) -> np.ndarray:
        return K.part_area(X, self.ei, self.ej, self.ep, self.mesh.n_parts)

    def arc_lengths(self, X: np.ndarray) -> np.ndarray:
        return K.arc_lengths(X, self.arc_a, self.arc_b, self.arc_row, len(self.mesh.arcs))

    def arcs_ok(self, X: np.ndarray) -> bool:
        if np.any(self.part_area(X) <= 0):
            return False
        short = self.arc_lengths(X) < self.arc_min
        return not np.any(short & ~self.releasable)

    def coast_offset(self, X: np.ndarray) -> np.ndarray:
        """Offset of each coast vertex from the nearest point of the original outline, so that vertices can slide
        along it. The candidate segments are cached until a vertex has moved by half the spacing."""
        tree, A, B = self.outline
        out = np.zeros_like(X)
        ids = self.coast_ids
        if len(ids) == 0:
            return out
        P = X[ids]
        margin = 0.5 * self.h
        if self._candidates is None or K.max_norm(P - self._candidates[0]) > margin:
            points = shapely.points(P)
            (qi, _), d = tree.query_nearest(points, all_matches=False, return_distance=True)
            nearest = np.empty(len(P))
            nearest[qi] = d
            i, j = tree.query(points, predicate="dwithin", distance=nearest + 2.001 * margin)
            order = np.argsort(i, kind="stable")
            start = np.concatenate([[0], np.cumsum(np.bincount(i, minlength=len(P)))])
            self._candidates = (P.copy(), start, j[order])
        out[ids] = K.nearest_offset(P, self._candidates[1], self._candidates[2], A, B)
        return out

    def energy(self, X: np.ndarray) -> tuple[float, np.ndarray]:
        """Energy and gradient."""
        if not np.all(np.isfinite(X)):
            return np.inf, np.zeros_like(X)
        return K.energy(
            X,
            self.anchor,
            self.coast_offset(X),
            self.Av,
            self.ei,
            self.ej,
            self.tension,
            self.strength,
            self.coast_weight,
            self.norm,
            self.arc_a,
            self.arc_b,
            self.arc_row,
            ~self.releasable,
            self.arc_min,
            self.mesh.n_regions,
        )

    # ---------------------------------------------------------------- step safety
    def near_pairs(self, X: np.ndarray, radius: float) -> tuple:
        """(vertex, segment start, segment end) of all vertex-edge pairs closer than radius."""
        a, b = self.ua, self.ub
        lo = np.minimum(X[a], X[b]) - radius / 2
        hi = np.maximum(X[a], X[b]) + radius / 2
        boxes = shapely.box(lo[:, 0], lo[:, 1], hi[:, 0], hi[:, 1])
        i, j = shapely.STRtree(boxes).query(boxes)
        i, j = i[i < j], j[i < j]
        p = np.concatenate([a[i], b[i], a[j], b[j]])
        sa = np.concatenate([a[j], a[j], a[i], a[i]])
        sb = np.concatenate([b[j], b[j], b[i], b[i]])
        edge = np.concatenate([j, j, i, i])
        keep = (p != sa) & (p != sb)
        p, sa, sb, edge = p[keep], sa[keep], sb[keep], edge[keep]
        _, first = np.unique(p.astype(np.int64) * len(a) + edge, return_index=True)
        p, sa, sb = p[first], sa[first], sb[first]
        keep = K.pair_dist(X, p, sa, sb) < radius
        return p[keep], sa[keep], sb[keep]

    # ---------------------------------------------------------------- linear system
    # The descent direction and the area projection solve the same sparse saddle-point system
    #     [H  J^T] [dx]   [rhs]
    #     [J   0 ] [mu] = [c  ]
    def prepare(self, X: np.ndarray, clearance: np.ndarray) -> tuple:
        """Factorize the saddle-point system at X."""
        sig = self.h**2  # scales H to order one
        r, c, v, size, free, act, rowscale = K.saddle_matrix(
            X,
            clearance,
            self.h,
            self.ua,
            self.ub,
            self.Av,
            self.ei,
            self.eprev,
            self.ej,
            self.ep,
            self.Tp,
            self.mesh.n_parts,
            sig,
        )
        order = self._order
        if order is not None and np.array_equal(order[0], free) and np.array_equal(order[1], act):
            # the same unknowns as at the last ordering: reuse it (the fill-reducing ordering is half the cost)
            q, qinv = order[2], order[3]
            lu = Factorization(sp.csc_matrix((v, (qinv[r], qinv[c])), shape=(size, size)), q)
        else:
            lu = Factorization(sp.csc_matrix((v, (r, c)), shape=(size, size)))
            q = np.argsort(lu.args[7])
            qinv = np.empty_like(q)
            qinv[q] = np.arange(len(q))
            self._order = (free.copy(), act.copy(), q, qinv)
        columns = (2 * free[:, None] + np.arange(2)).ravel()
        return lu, free, columns, act, rowscale, sig

    def project(self, X: np.ndarray, targets: np.ndarray, prepared: tuple, iterations: int = 12) -> np.ndarray:
        """Move X until the part areas match targets (simplified Newton iteration)."""
        lu, free, columns, act, rowscale, _ = prepared
        n = len(columns)
        rhs = np.zeros(n + len(act))
        for _ in range(iterations):
            c = self.part_area(X) - targets
            if np.max(np.abs(c) / targets) < 1e-7:
                break
            rhs[n:] = -rowscale * c[act] / self.Tp[act]
            X = X.copy()
            X[free] += lu.solve(rhs)[:n].reshape(-1, 2)
        return X

    def tangent(self, gradient: np.ndarray, prepared: tuple) -> np.ndarray:
        """The gradient in the smoothing metric, restricted to area-preserving directions."""
        lu, free, columns, act, _, sig = prepared
        n = len(columns)
        rhs = np.zeros(n + len(act))
        rhs[:n] = sig * gradient[free].ravel()
        out = np.zeros_like(gradient)
        out[free] = lu.solve(rhs)[:n].reshape(-1, 2)
        return out
