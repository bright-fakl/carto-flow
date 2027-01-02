"""Energy, area constraints and step safety of one mesh.

Problem: given a mesh (see ``mesh.py``), define what "better" means and what is not allowed, in numbers that the solver
can use.

The vertex positions minimize

    (1 - strength) * anchor + strength * tension + coast_weight * (coast + lost land)

subject to one area constraint per polygon part. ``anchor`` is the mean squared vertex displacement from the
original positions, in units of the local target region area. ``coast`` is the squared distance of the coast from the
original outline, integrated along the coast, in units of the target area of its region, and divided by the length of
all boundaries at the start of the round. ``tension`` is the boundary length, with shared borders weighted by
border_cost / 2 in each of their two regions, divided by the total perimeter of disks with the target areas. ``lost land`` is the squared distance from the original outline to the coast,
integrated along the original outline where no land covers it, divided by the same length.

Terms:

- *Anchor*: the original position of each vertex. The anchor term keeps the map from drifting.
- *Coast*: the distance is integrated along the coast edges, not averaged over the vertices, so that moving vertices
  along the coast cannot lower it while the lines between them stay away from the outline. It is evaluated with
  Simpson's rule on every edge; an edge that has grown longer than ``COAST_STRETCH`` spacings is measured in several
  such stretches (:meth:`Problem.refine_coast`). Dividing by the boundary length makes it an average over the
  boundaries, like the position term, so that it does not grow with the size or number of regions.
- *Lost land*: the coast term measures from the coast to the original outline, and hardly notices an arm that is
  pulled in: the new coast across its base is close to its walls. The term of lost land measures the other way, from
  points along the original outline. A point that lies inside land costs nothing, so a filled bay is free; a point
  in open water costs the squared distance to the coast. Land and coast are those of the landmass of the point
  (``Mesh.part_land``), so another landmass neither covers lost land nor is pulled toward it. The distance to the land
  is zero on the coast, so the term and its gradient are continuous where a point changes from covered to lost.
  A collapsed arm is zipped only if that does not raise the energy (:meth:`Problem.energy_rise`).
- *Tension*: the length of all boundaries. Shortening it makes shapes rounder, as in a soap film. Each ring edge is
  counted for the ring it belongs to, so a shared edge is counted twice, once for each region, with weight
  border_cost / 2 each, that is border_cost in all, and a coast edge once with weight 1.
- *Normalization*: the tension is divided by the sum over regions of 2 * sqrt(pi * target area), the circumference of a
  disk of that area. A map of regions that are all disks that do not touch would have tension 1. The other terms
  are divided by a target area, so that all terms are dimensionless and the weights do not depend on
  the units of the map.
- *Constraint*: the area of each part is held at its target. The solver uses the Jacobian of the areas (how the
  area of a part changes when one vertex moves) to move only in directions that keep the areas.
- *Release*: a shared border between two regions that has become very short is removed, and the regions that lie at
  its two ends become neighbors (see ``surgery.py``). This class decides which borders may be released
  (``kind``) and how short is short (``release_length``).
- *Barrier*: every arc has a minimum length ``arc_min``. The energy rises steeply as an arc gets shorter than twice
  ``arc_min``, and no step may make it shorter than ``arc_min``. A border that may be released has ``arc_min`` half its
  release length, so tension can shorten it to about its release length and no further; the engine then releases it.
- *Coast floor*: optionally, region i should keep a coast of at least F_i. A one-sided penalty
  ``strength / norm * FLOOR_WEIGHT * (F_i - C_i)`` is added for every region whose coast length C_i is below F_i, so
  each unit of missing coast costs as much as a unit of coast tension saves (with ``FLOOR_WEIGHT`` 1). C_i is the
  length of the region's unshared ring edges plus the perimeters of its islands.

Worked example: two squares of 10 x 10 side by side, targets 100 each. The normalization is 2 * 2 * sqrt(pi * 100) =
70.9. Their shared border has tension weight 0.5 per ring edge at border_cost 1, so it counts once, like a coast;
at border_cost 1.4 the weight is 0.7 per ring edge, so it counts 1.4 times. With release_rel 0.05 the release length
is 0.05 * sqrt(100) = 0.5, and the barrier of the border starts at 0.5.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import shapely

from . import _kernels as K
from .mesh import WATER, Mesh, topology
from .obstacles import Obstacles

# Weight of the coast floor penalty: the pull on a coast below its floor, relative to the tension of a coast edge.
FLOOR_WEIGHT = 1.0


# The longest stretch of coast, in mesh spacings, that Simpson's rule covers with its three points.
COAST_STRETCH = 1.5


# vertices whose pair candidates are searched and held at once
PAIR_CHUNK = 1024


class Outline(NamedTuple):
    """The original coast of a run.

    Attributes
    ----------
    tree : shapely.STRtree
        Spatial index of the segments.
    A, B : ndarray, shape (m, 2)
        Start and end points of the segments.
    points : ndarray, shape (k, 2)
        Points along the segments, at which lost land is measured.
    weights : ndarray
        Quadrature weight of each point: a length in units of a region area.
    land : ndarray of int
        Landmass of each point.
    """

    tree: shapely.STRtree
    A: np.ndarray
    B: np.ndarray
    points: np.ndarray
    weights: np.ndarray
    land: np.ndarray


class Factorization:
    """Sparse LU factorization with compiled triangular solves. With q, the factors are those of A[q][:, q].

    The solver solves one linear system with the same matrix structure many times; factorizing once (A = L U up to
    row and column permutations) and then solving by forward and backward substitution is cheaper than a new solve. The
    permutation ``q`` reuses a fill-reducing column ordering that was computed for an earlier matrix with the same
    unknowns.
    """

    def __init__(self, A: sp.csc_matrix, q: np.ndarray | None = None):
        # small supernodes are faster on these nearly one-dimensional meshes
        lu = spla.splu(
            A, permc_spec="MMD_AT_PLUS_A" if q is None else "NATURAL", diag_pivot_thresh=0.01, relax=1, panel_size=1
        )
        L, U = lu.L.tocsc(), lu.U.tocsc()
        self.args = (L.indptr, L.indices, L.data, U.indptr, U.indices, U.data, lu.perm_r, lu.perm_c)
        self.q = q

    def solve(self, b: np.ndarray) -> np.ndarray:
        """Solve A x = b."""
        if self.q is None:
            return K.lu_solve(*self.args, b)
        x = np.empty_like(b)
        x[self.q] = K.lu_solve(*self.args, b[self.q])
        return x


class Problem:
    """Minimization on a fixed mesh: energy, gradient, area constraints and the list of borders that may be released.

    A new problem is built after every topology change, because the mesh changes. Nothing here moves vertices; the
    functions evaluate positions that the solver proposes.

    Parameters
    ----------
    mesh : Mesh
    targets : ndarray
        Target area of each region, islands included.
    anchor : ndarray
        Original position of each vertex.
    coast : ndarray of bool
        Vertices that belong to the input coast. An unshared edge between two of them is pulled to the original outline.
    outline : Outline
        The original coast.
    strength, coast_weight : float
        Weights of the energy.
    border_cost : float
        How many stretches of coast a shared border costs in the tension.
    allow_split : bool
        Whether the last land connection between two regions may be released.
    protected : set
        Keys (see :meth:`arc_key`) of borders that must not be released.
    release_rel : float
        Release length of a border, as a fraction of the square root of the smaller adjacent target area.
    coast_floor : ndarray, optional
        Coast length F that each region should keep (0 for none); see the coast floor in the module docstring.
    obstacles : Obstacles, optional
        Fixed land that the mesh must not cross.
    vanishing : ndarray of bool, optional
        Regions whose target is zero (``targets`` then holds the area that they are asked to shrink to).
        ``solver.solve`` does not wait for their parts to reach it.

    Attributes
    ----------
    ei, ej, eprev, ep : ndarray
        Directed ring edges: edge k runs from vertex ``ei[k]`` to ``ej[k]``, ``eprev[k]`` is the vertex before
        ``ei[k]`` in its ring and ``ep[k]`` is the part that owns the edge.
    shared : ndarray of bool
        Per directed ring edge, whether another ring uses the same edge (a border), not a coast.
    tension : ndarray
        Weight of each directed ring edge in the tension: 1 on the coast, ``border_cost / 2`` on a shared edge.
    Tr, Tp : ndarray
        Target area of each region and of each part.
    norm : float
        Sum over regions of the circumference of a disk with the target area; divides the tension.
    Av : ndarray
        Area unit at each vertex: the mean target area of the regions that use it.
    coast_a, coast_b : ndarray
        Start and end vertex of every coast edge that is pulled to the original outline.
    land_a, land_b : ndarray
        Start and end vertex of every coast edge (every unshared ring edge), ordered by landmass.
    land_start : ndarray
        The coast edges of landmass i are those from ``land_start[i]`` to ``land_start[i + 1]``.
    coast_stretches : ndarray
        Per coast edge, the number of stretches in which the coast term measures it.
    boundary_length : float
        Total length of all edges at the start of the round; divides the coast term.
    kind : list
        Per arc, ``None`` if it must stay, else the data that :mod:`surgery` needs to release it.
    release_length, arc_min : ndarray
        Per arc, the length below which a border is released, and the length that no step may go below.
    """

    def __init__(
        self,
        mesh: Mesh,
        targets: np.ndarray,
        anchor: np.ndarray,
        coast: np.ndarray,
        outline: Outline,
        strength: float,
        coast_weight: float,
        border_cost: float,
        allow_split: bool = False,
        protected: set | frozenset = frozenset(),
        release_rel: float = 0.05,
        coast_floor: np.ndarray | None = None,
        obstacles: Obstacles | None = None,
        vanishing: np.ndarray | None = None,
    ):
        # Ring edges, as parallel arrays over all rings: edge k runs from vertex ei[k] to ej[k], eprev[k] is the vertex
        # before ei[k] in its ring and ep[k] the part that owns the edge.
        self.mesh, self.strength, self.coast_weight = mesh, float(strength), float(coast_weight)
        X0 = mesh.X  # the vertex positions at the start of the round
        self.n = n = len(X0)
        self.anchor = anchor
        self.obstacles = obstacles
        self.h = mesh.spacing
        self.ei = np.concatenate([ids for *_, ids in mesh.rings])
        self.ej = np.concatenate([np.roll(ids, -1) for *_, ids in mesh.rings])
        self.eprev = np.concatenate([np.roll(ids, 1) for *_, ids in mesh.rings])
        self.ep = np.concatenate([np.full(len(ids), p) for _, p, ids in mesh.rings])
        und = np.column_stack([np.minimum(self.ei, self.ej), np.maximum(self.ei, self.ej)])
        und, inverse, count = np.unique(und, axis=0, return_inverse=True, return_counts=True)
        self.ua, self.ub = und[:, 0], und[:, 1]
        # ua, ub: every undirected edge once (smaller vertex number first). count is 2 for an edge in two rings.
        self.shared = count[inverse.ravel()] == 2  # per directed ring edge
        # tension weight of a ring edge: 1 on the coast, border_cost / 2 on a shared edge, of which there are two
        self.tension = np.where(self.shared, border_cost / 2, 1.0)
        self.border_cost = float(border_cost)

        # Target area of each part (Tp). A region's target Tr is shared between its parts: islands keep the area they
        # have and the meshed parts share the rest in proportion to their current areas. Example: a target of 100 with
        # an island of 4 and two meshed parts of areas 60 and 40 gives targets 57.6 and 38.4 for the parts.
        areas = self.part_area(X0)
        region_areas = np.bincount(mesh.part_region, areas, minlength=mesh.n_regions)
        island_areas = np.zeros(mesh.n_regions)
        for r, poly in mesh.islands:
            island_areas[r] += poly.area
        self.Tr = np.asarray(targets, float)
        self.norm = float(np.sum(2 * np.sqrt(np.pi * self.Tr)))
        # (a region whose islands exceed its target keeps a small meshed share)
        meshed = np.maximum(self.Tr - island_areas, np.minimum(0.05 * self.Tr, region_areas))
        share = meshed[mesh.part_region] * areas / np.maximum(region_areas[mesh.part_region], 1e-300)
        # a part without area (a ring collapsed to a line) keeps a target, which the equations of the areas divide by
        self.Tp = np.where(share > 0, share, 1e-9 * meshed[mesh.part_region])
        # parts of a region that is to shrink away: their target is not one that they can be expected to reach
        self.vanishing = np.zeros(mesh.n_parts, bool) if vanishing is None else vanishing[mesh.part_region]
        # Av: the target area of the regions at each vertex, the mean over the rings through it. It is the area unit of
        # the position term.
        total, count_v = np.zeros(n), np.zeros(n)
        np.add.at(total, self.ei, self.Tr[mesh.part_region[self.ep]])
        np.add.at(count_v, self.ei, 1)
        self.Av = total / count_v  # target area scale at each vertex

        # the coast pull: the original outline and the edges that are pulled to it
        self.outline = outline
        pulled = ~self.shared & coast[self.ei] & coast[self.ej]
        self.coast_a, self.coast_b = self.ei[pulled], self.ej[pulled]
        self.coast_area = self.Tr[mesh.part_region[self.ep[pulled]]]
        self.boundary_length = float(np.linalg.norm(X0[self.ua] - X0[self.ub], axis=1).sum())
        self.coast_stretches = np.zeros(len(self.coast_a), np.int64)
        self._samples: tuple = ()
        self._candidates: tuple | None = None
        self.refine_coast(X0)
        # lost land: the coast edges of each landmass, ordered along the coast
        a, b = self.ei[~self.shared], self.ej[~self.shared]
        land = mesh.part_land[self.ep[~self.shared]]
        order = K.chain_order(a, b, n)
        order = order[np.argsort(land[order], kind="stable")]
        self.land_a, self.land_b = a[order], b[order]
        n_land = int(outline.land.max(initial=-1)) + 1
        self.land_start = np.searchsorted(land[order], np.arange(n_land + 1))
        self._nearest = np.full(len(outline.points), -1)  # coast edge nearest to each point at the last evaluation
        self._order: tuple | None = None

        # Borders: each arc is either releasable (kind is a tuple) or protected (kind is None). L0 is the arc length
        # at the start of the round.
        self.owner, self.sides, self.phases, self.open_sea = topology(mesh)
        self.L0 = np.array([np.sum(np.linalg.norm(np.diff(X0[ids], axis=0), axis=1)) for ids in mesh.arcs])
        scale = np.array([np.sqrt(self.Av[ids].mean()) for ids in mesh.arcs])
        self.kind = [self._arc_kind(i, allow_split) for i in range(len(mesh.arcs))]
        for i in range(len(mesh.arcs)):
            if self.kind[i] is not None and self.arc_key(i) in protected:
                self.kind[i] = None
        self.releasable = np.array([k is not None for k in self.kind])
        # A border is short when it is below release_rel * sqrt(smaller adjacent target area). No arc may shrink below
        # arc_min (the energy has a barrier for this, see ``_kernels.energy``): a releasable border half its release
        # length, any other arc half of the smaller of its length and a tenth of the area scale.
        smaller = [min((self.Tr[mesh.part_region[p]] for p in sd if p != WATER), default=1.0) for sd in self.sides]
        self.release_length = release_rel * np.sqrt(smaller)
        self.arc_min = np.where(self.releasable, 0.5 * self.release_length, 0.5 * np.minimum(self.L0, 0.1 * scale))
        # the segments of all arcs as parallel arrays (segment k runs from vertex arc_a[k] to arc_b[k] of arc arc_row[k]),
        # for the barrier on arc lengths
        # Coast floor: the unshared ring edges are coast, edge_region their region; island_coast the fixed coast of the
        # unmeshed islands of each region.
        self.floor = None if coast_floor is None else np.asarray(coast_floor, float)
        self.coast_edge = ~self.shared
        self.edge_region = mesh.part_region[self.ep].astype(np.int64)
        self.island_coast = np.zeros(mesh.n_regions)
        for r, poly in mesh.islands:
            self.island_coast[r] += poly.length
        self.arc_row = np.concatenate([np.full(len(ids) - 1, i) for i, ids in enumerate(mesh.arcs)])
        self.arc_a = np.concatenate([ids[:-1] for ids in mesh.arcs])
        self.arc_b = np.concatenate([ids[1:] for ids in mesh.arcs])

    # ---------------------------------------------------------------- borders
    def arc_key(self, i: int) -> tuple:
        """The pair of regions (or water) on the two sides of arc i, in sorted order. Used to remember borders that
        must not be released, because the arc numbers change after a topology change."""
        return tuple(sorted(self.mesh.part_region[p] if p != WATER else WATER for p in self.sides[i]))

    def _arc_kind(self, i: int, allow_split: bool) -> tuple | None:
        """Whether arc i may be released: None if it must stay, else (left part, right part, phase at its start, phase
        at its end).

        A border stays if any of these holds: it is a coast (water on one side), a closed loop, or a border between two
        parts of one region; one of its ends is not a plain three-way junction; an end is on the edge of enclosed water
        (releasing would open an enclosed gap); both ends are on the open sea (a land connection) and ``allow_split``
        is off; the two phases that would meet are the same, or are two parts of one region.
        """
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

    # ---------------------------------------------------------------- energy of a topology change
    def energy_rise(
        self,
        before: list,
        after: list,
        X: np.ndarray,
        land: tuple | None = None,
        joined: tuple | None = None,
        known: dict | None = None,
    ) -> float:
        """How much the boundary terms of the energy (tension, coast and lost land) rise when the rings ``before`` are
        replaced by the rings ``after``, with the vertices of both at ``X``.

        The engine asks it for every zip and merge. A zip saves tension and gives up land, and the pull of lost land,
        which is the squared distance from that land to the coast that remains, says what this costs. No area is
        adjusted and no vertex moves, so the value is that of the change alone. ``land`` holds the landmass of every
        part and of every point of the outline before the change, and ``joined`` the same after it, where a merge makes
        two landmasses one; by default they are those of the problem.

        A rise above 0 may be returned as a lower bound of the value: the pull of lost land of the new coast is never
        negative, so it is not computed where the change is refused without it. A caller that tries many changes of the
        same ``before`` and ``X`` passes the same dictionary ``known``, which keeps what depends on those alone.
        """
        land = land or (self.mesh.part_land, self.outline.land)
        joined = joined or land
        known = {} if known is None else known
        if "edges" not in known:
            known["edges"] = self._boundary(before)
        old, new = known["edges"], self._boundary(after)
        # edges that only one of the two has, or has on the coast in one and on a border in the other
        keys = [edges[:, :2] @ [2 * len(X), 2] + edges[:, 2] for edges in (old, new)]
        sides = [old[~np.isin(keys[0], keys[1])], new[~np.isin(keys[1], keys[0])]]
        rise = self._edge_energy(sides[1], X) - self._edge_energy(sides[0], X)
        if not self.coast_weight:
            return rise
        # lost land changes only in a landmass whose coast changes
        for edges, (part_land, point_land), sign, mine, other in (
            (old, land, -1.0, sides[0], sides[1]),
            (new, joined, 1.0, sides[1], sides[0]),
        ):
            changed = np.zeros(len(self.land_start) - 1, bool)
            for side in (mine, other):
                changed[part_land[side[side[:, 2] == 1, 3]]] = True
            if changed.any():
                key = changed.tobytes()
                lost = known.get(key) if sign < 0 else None
                if lost is None:
                    weights = np.where(changed[point_land], self.outline.weights, 0.0)
                    weights = self.coast_weight / self.boundary_length * weights
                    lost = self._lost_energy(edges, X, weights, part_land, point_land)
                    if sign < 0:
                        known[key] = lost
                rise += sign * lost
            if sign < 0 and rise > 0:
                break
        return rise

    def _boundary(self, rings: list) -> np.ndarray:
        """One row per ring edge: its two vertices, 1 on the coast and 0 on a border, and its part."""
        ei = np.concatenate([ids for *_, ids in rings]).astype(np.int64)
        size = np.array([len(ids) for *_, ids in rings])
        following = np.arange(1, len(ei) + 1)
        following[np.cumsum(size) - 1] = np.cumsum(size) - size  # the last vertex of a ring is followed by its first
        ej = ei[following]
        ep = np.repeat([p for _, p, _ in rings], size)
        _, inverse, count = np.unique(
            np.minimum(ei, ej) * (max(ei.max(), ej.max()) + 1) + np.maximum(ei, ej),
            return_inverse=True,
            return_counts=True,
        )
        return np.column_stack([ei, ej, count[inverse.ravel()] == 1, ep])

    def _edge_energy(self, edges: np.ndarray, X: np.ndarray) -> float:
        """Tension and coast pull of the edges, rows of :meth:`_boundary`."""
        a, b, coast, part = edges.T
        length = np.linalg.norm(X[b] - X[a], axis=1)
        energy = self.strength / self.norm * float(np.sum(np.where(coast == 1, 1.0, self.border_cost / 2) * length))
        on = coast == 1
        if not (self.coast_weight and on.any()):
            return energy
        a, b = a[on], b[on]
        # Simpson's rule at the ends and the middle of every edge
        samples = np.vstack([X[a], (X[a] + X[b]) / 2, X[b]])
        _, distance = self.outline.tree.query_nearest(shapely.points(samples), all_matches=False, return_distance=True)
        square = (distance**2).reshape(3, -1)
        area = self.Tr[self.mesh.part_region[part[on]]]
        simpson = (square[0] + 4 * square[1] + square[2]) / 6
        return energy + self.coast_weight / self.boundary_length * float(np.sum(length[on] / area * simpson))

    def _lost_energy(
        self, edges: np.ndarray, X: np.ndarray, weights: np.ndarray, part_land: np.ndarray, point_land: np.ndarray
    ) -> float:
        """Pull of lost land of the coast among the edges, rows of :meth:`_boundary`."""
        coast = edges[edges[:, 2] == 1]
        a, b, land = coast[:, 0], coast[:, 1], part_land[coast[:, 3]]
        order = K.chain_order(a, b, len(X))
        order = order[np.argsort(land[order], kind="stable")]
        start = np.searchsorted(land[order], np.arange(len(self.land_start)))
        nearest = np.full(len(weights), -1)
        energy, _ = K.lost_land_energy(X, a[order], b[order], start, self.outline.points, point_land, weights, nearest)
        return float(energy)

    # ---------------------------------------------------------------- geometry and energy
    def part_area(self, X: np.ndarray) -> np.ndarray:
        """Area of every part with the vertices at X."""
        return K.part_area(X, self.ei, self.ej, self.ep, self.mesh.n_parts)

    def arc_lengths(self, X: np.ndarray) -> np.ndarray:
        """Length of every arc with the vertices at X."""
        return K.arc_lengths(X, self.arc_a, self.arc_b, self.arc_row, len(self.mesh.arcs))

    def arcs_ok(self, X: np.ndarray) -> bool:
        """Whether X is an admissible state: every part has positive area and no arc is shorter than ``arc_min``."""
        if np.any(self.part_area(X) <= 0):
            return False
        return not np.any(self.arc_lengths(X) < self.arc_min)

    def barrier(self, X: np.ndarray) -> np.ndarray:
        """The share of every arc in the barrier term of :meth:`energy`, as computed in ``_kernels.energy``."""
        short = np.maximum(1.0 - self.arc_lengths(X) / np.maximum(2.0 * self.arc_min, 1e-300), 0.0)
        return 10.0 * short**2 / self.mesh.n_regions

    def refine_coast(self, X: np.ndarray) -> bool:
        """Raise the number of stretches of every coast edge so that none is longer than ``COAST_STRETCH`` spacings at
        X. Returns whether the coast term has changed.

        The numbers only grow, and the solver calls this between steps, so that the energies that a line search
        compares are measured at the same points.
        """
        length = np.linalg.norm(X[self.coast_b] - X[self.coast_a], axis=1)
        needed = np.maximum(np.ceil(length / (COAST_STRETCH * self.h)), 1).astype(np.int64)
        if not np.any(needed > self.coast_stretches):
            return False
        self.coast_stretches = np.maximum(needed, self.coast_stretches)
        # the samples of all edges: edge, position along it, and the weight of Simpson's rule (1 4 2 4 ... 4 1) / 6n
        count = 2 * self.coast_stretches + 1
        edge = np.repeat(np.arange(len(count)), count)
        j = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        n = self.coast_stretches[edge]
        weight = np.where(j % 2 == 1, 4.0, np.where((j == 0) | (j == 2 * n), 1.0, 2.0)) / (6 * n)
        a, b = self.coast_a[edge], self.coast_b[edge]
        self._samples = (a, b, j / (2 * n), weight / self.coast_area[edge])
        # neighboring edges share the sample at their vertex: search its nearest point once
        place = np.where(j == 0, a, np.where(j == 2 * n, b, self.n + np.arange(len(j))))
        _, self._first, self._place = np.unique(place, return_index=True, return_inverse=True)
        self._candidates = None
        return True

    def coast_offset(self, X: np.ndarray) -> np.ndarray:
        """Offset of every sample of the coast term from the nearest point of the original outline.

        The coast pull measures the distance to the original outline, not to the original vertex, so a coast vertex
        may move along the outline without cost. The nearest segments are found with a spatial index; the list of
        candidate segments per sample is cached until a sample has moved by half the spacing, because the nearest
        segment can only change by then.
        """
        tree, A, B = self.outline[:3]
        if len(self.coast_a) == 0:
            return np.empty((0, 2))
        a, b, t = (values[self._first] for values in self._samples[:3])
        P = X[a] + t[:, None] * (X[b] - X[a])
        margin = 0.5 * self.h
        # The nearest outline segment of a point is searched among a candidate list that is kept until some point
        # has moved by more than ``margin``; the list holds every segment within the nearest distance plus 2 margins,
        # so the true nearest segment cannot be missed in between.
        if self._candidates is None or K.max_norm(P - self._candidates[0]) > margin:
            if self._candidates is None:
                (qi, _), d = tree.query_nearest(shapely.points(P), all_matches=False, return_distance=True)
                reach = np.empty(len(P))
                reach[qi] = d
            else:  # the nearest of the old candidates is at least as far as the nearest segment, and cheap to find
                reach = np.linalg.norm(K.nearest_offset(P, self._candidates[1], self._candidates[2], A, B), axis=1)
            reach += 2.001 * margin
            # the segments whose bounding box meets the square of that half width around the point
            i, j = tree.query(shapely.box(*(P - reach[:, None]).T, *(P + reach[:, None]).T))
            # candidates in compressed form: j[order][start[v]:start[v + 1]] are the segments for point v
            order = np.argsort(i, kind="stable")
            start = np.concatenate([[0], np.cumsum(np.bincount(i, minlength=len(P)))])
            self._candidates = (P.copy(), start, j[order])
        return K.nearest_offset(P, self._candidates[1], self._candidates[2], A, B)[self._place]

    def energy(self, X: np.ndarray) -> tuple[float, np.ndarray]:
        """Energy and its gradient at X (see the module docstring). The energy includes a barrier that grows as an
        arc gets shorter than twice ``arc_min`` and, with a coast floor, the penalty on coast below the floor. Infinite
        if X has non-finite entries."""
        if not np.all(np.isfinite(X)):
            return np.inf, np.zeros_like(X)
        E, g = K.energy(
            X,
            self.anchor,
            self.Av,
            self.ei,
            self.ej,
            self.tension,
            self.strength,
            self.norm,
            self.arc_a,
            self.arc_b,
            self.arc_row,
            self.arc_min,
            self.mesh.n_regions,
        )
        if self.coast_weight and len(self.coast_a):
            a, b, t, weight = self._samples
            scale = self.coast_weight / self.boundary_length
            Ec, gc = K.coast_energy(X, a, b, t, scale * weight, self.coast_offset(X))
            E, g = E + Ec, g + gc
            El, gl = K.lost_land_energy(
                X,
                self.land_a,
                self.land_b,
                self.land_start,
                self.outline.points,
                self.outline.land,
                scale * self.outline.weights,
                self._nearest,
            )
            E, g = E + El, g + gl
        if self.floor is not None and np.isfinite(E):
            Ef, gf, _ = K.floor_energy(
                X,
                self.ei,
                self.ej,
                self.coast_edge,
                self.edge_region,
                self.floor,
                self.island_coast,
                self.strength / self.norm * FLOOR_WEIGHT,
            )
            return E + Ef, g + gf
        return E, g

    # ---------------------------------------------------------------- step safety
    def near_pairs(self, X: np.ndarray, radius: float) -> tuple:
        """(vertex, segment start, segment end) of all vertex-edge pairs closer than radius.

        These are the pairs that could cross if the vertices moved: a vertex and an edge of the boundary that it is not
        part of. Each edge is bounded by a box padded by radius, a spatial index gives the edges whose box holds a
        vertex, and the exact point-segment distance selects those below radius. The vertices are searched in chunks,
        so that the candidates of only one chunk are held at a time. The pairs are ordered by vertex, then by edge.
        """
        a, b = self.ua, self.ub
        lo = np.minimum(X[a], X[b]) - radius
        hi = np.maximum(X[a], X[b]) + radius
        tree = shapely.STRtree(shapely.box(lo[:, 0], lo[:, 1], hi[:, 0], hi[:, 1]))
        vertices = np.unique(np.concatenate([a, b])).astype(np.int64)
        found_p, found_edge = [], []
        for start in range(0, len(vertices), PAIR_CHUNK):
            chunk = vertices[start : start + PAIR_CHUNK]
            i, edge = tree.query(shapely.points(X[chunk]))
            p = chunk[i]
            keep = (p != a[edge]) & (p != b[edge])  # a vertex is not compared with an edge that it ends
            p, edge = p[keep], edge[keep]
            keep = K.pair_dist(X, p, a[edge], b[edge]) < radius
            p, edge = p[keep], edge[keep]
            order = np.lexsort((edge, p))
            found_p.append(p[order])
            found_edge.append(edge[order])
        p, edge = np.concatenate(found_p), np.concatenate(found_edge)
        return p, a[edge], b[edge]

    # ---------------------------------------------------------------- linear system
    # The descent direction and the area projection solve the same sparse saddle-point system
    #     [H  J^T] [dx]   [rhs]
    #     [J   0 ] [mu] = [c  ]
    def prepare(self, X: np.ndarray, clearance: np.ndarray, pairs: tuple) -> tuple:
        """Factorize the saddle-point system at X.

        The matrix couples the vertex displacements (top left block H, a smoothing metric: neighboring vertices should
        move alike, and so should features that almost touch) with the area constraints (J, one row per part).
        ``pairs`` holds the vertex-segment pairs (vertex, segment start, segment end, distance). Vertices that touch
        another feature are pinned (not free). The factorization is the expensive step and is reused for several solves.
        Returns the factorization and the bookkeeping that :meth:`project` and :meth:`tangent` need.
        """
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
            *pairs,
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
        """Move X until the part areas match targets (simplified Newton iteration).

        Each iteration solves the linearized problem "change the areas by the remaining error with the least
        smoothing-metric displacement" with the factorization of the start, until the largest relative area error is
        below 1e-7 or ``iterations`` iterations have run. Both tests look at the parts that have a constraint row; a
        part without a free vertex has none, and its area cannot change.

        The factorization is that of the start, so far from it the iteration can diverge or stall. A correction that
        does not reduce the largest area error is dropped and ends the iteration. If it was the first one, no progress
        was made: the result is then an array of NaN, which the callers refuse as a step. This test takes the absolute
        error, because the relative error of a part that is to shrink away is large however small the part is.
        """
        lu, free, columns, act, rowscale, _ = prepared
        n = len(columns)
        rhs = np.zeros(n + len(act))
        previous, last = np.inf, X
        for i in range(iterations + 1):
            c = (self.part_area(X) - targets)[act]
            if np.max(np.abs(c) / targets[act], initial=0.0) < 1e-7:
                break
            error = np.max(np.abs(c), initial=0.0)
            if not error < previous:
                return last if i > 1 else np.full_like(X, np.nan)
            if i == iterations:
                break
            previous = error
            rhs[n:] = -rowscale * c / self.Tp[act]
            last, X = X, X.copy()
            X[free] += lu.solve(rhs)[:n].reshape(-1, 2)
        return X

    def tangent(self, gradient: np.ndarray, prepared: tuple) -> np.ndarray:
        """The gradient in the smoothing metric, restricted to area-preserving directions.

        Solving with the matrix H turns the gradient into a direction in which neighboring vertices move alike, and
        the constraint rows remove the component that would change an area. The solver steps against this direction.
        """
        lu, free, columns, act, _, sig = prepared
        n = len(columns)
        rhs = np.zeros(n + len(act))
        rhs[:n] = sig * gradient[free].ravel()
        out = np.zeros_like(gradient)
        out[free] = lu.solve(rhs)[:n].reshape(-1, 2)
        return out
