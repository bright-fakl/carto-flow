"""Assignment of one tile per region: a shape-aware linear assignment, then an integer program."""

from __future__ import annotations

import math
import time
import warnings
from collections.abc import Sequence

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import coo_array, csr_array
from scipy.sparse.csgraph import connected_components, shortest_path

from ....geo_utils.adjacency import find_bordering_pairs

# Weights, in units of one squared tile step of displacement.
_LAND = 1.5  # tiles over the land mass of the region (reward) or over another one (cost)
_BORDER = 1.0  # a lost border, scaled by 1 to 4 with its share of the shorter outline
_FULL_SHARE = 0.25  # share of the shorter outline from which a border has the full weight
_BRIDGE = 10.0  # a lost border that alone connects two groups of regions
_FALSE = 2.0  # contact of regions that are far apart in the input
_FOREIGN = 4.0  # contact of regions of different land masses
_COAST = 4.0  # times the coast share: a used tile on the side of the coast of a coastal region
_CUT = 20.0  # a stray piece of a land mass that stays apart

_COAST_SHARE = 0.2  # share of the outline without a neighbor from which a region counts as coastal
_COAST_SAMPLES = 400  # points on each outline
_NEAR = 0.5  # gap in tile steps below which two regions, or two small land masses, count as near
_FAR_HOPS = 3  # steps in the graph of neighbors and near regions from which two regions are far apart
_CUT_ROUNDS = 2  # solves with added connectivity constraints
_NODE_LIMIT = 1  # branch-and-bound nodes: the root node and its heuristics, which is deterministic
_TIME_LIMIT = 120.0  # safety limit of one solve in seconds


def _pairs_matrix(n: int, pairs: Sequence[tuple[int, int]]) -> NDArray[np.bool_]:
    m = np.zeros((n, n), dtype=bool)
    for a, b in pairs:
        m[a, b] = m[b, a] = True
    return m


def _bridges(n: int, pairs: Sequence[tuple[int, int]]) -> set[tuple[int, int]]:
    """Pairs whose removal splits a component of the neighbor graph."""

    def count(keep: Sequence[tuple[int, int]]) -> int:
        return int(connected_components(csr_array(_pairs_matrix(n, keep)), directed=False)[0])

    base = count(pairs)
    return {p for k, p in enumerate(pairs) if count([*pairs[:k], *pairs[k + 1 :]]) > base}


def _coasts(geometries: list, step: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Share of each outline without another region alongside, and the mean outward direction of that share."""
    n = len(geometries)
    tree = shapely.STRtree(geometries)
    share = np.zeros(n)
    direction = np.zeros((n, 2))
    fractions = (np.arange(_COAST_SAMPLES) + 0.5) / _COAST_SAMPLES
    for r, g in enumerate(geometries):
        line = g.boundary
        points = shapely.line_interpolate_point(line, fractions * line.length)
        hit = tree.query(points, predicate="dwithin", distance=0.05 * step)
        shared = np.zeros(_COAST_SAMPLES, dtype=bool)
        shared[hit[0][hit[1] != r]] = True
        share[r] = 1.0 - shared.mean()
        out = shapely.get_coordinates(points) - np.asarray(g.centroid.coords[0])
        out /= np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]
        total = out[~shared].sum(axis=0)
        direction[r] = total / max(np.linalg.norm(total), 1e-12)
    return share, direction


def _island_groups(geometries: list, part: NDArray[np.intp], step: float) -> NDArray[np.intp]:
    """Group of nearby small land masses of each region; -1 for regions of the largest land mass."""
    main = int(np.argmax(np.bincount(part)))
    small = [j for j in range(int(part.max()) + 1) if j != main]
    out = np.full(len(part), -1, dtype=np.intp)
    if not small:
        return out
    shapes = [shapely.union_all([geometries[i] for i in np.flatnonzero(part == j)]) for j in small]
    near = np.array([[a.distance(b) <= _NEAR * step for b in shapes] for a in shapes])
    labels = connected_components(csr_array(near), directed=False)[1]
    for j, group in zip(small, labels.tolist(), strict=True):
        out[part == j] = group
    return out


class _Problem:
    """Everything about one input that the solves share."""

    def __init__(
        self,
        geometries: list,
        working: list,
        part: NDArray[np.intp],
        centers: NDArray[np.floating],
        nbrs: list[list[int]],
        polygons: Sequence,
        step: float,
    ) -> None:
        n = self.n = len(geometries)
        self.centers, self.nbrs, self.step, self.part = centers, nbrs, step, part
        self.position = np.array([g.centroid.coords[0] for g in geometries], dtype=float)

        bordering = find_bordering_pairs(geometries)
        self.pairs = [(int(a), int(b)) for a, b, _ in bordering]
        outline = np.array([g.length for g in geometries])
        self.share = [w / min(outline[a], outline[b]) for a, b, w in bordering]
        self.bridges = _bridges(n, self.pairs)
        self.neighbor = _pairs_matrix(n, self.pairs)

        near = self.neighbor.copy()
        i, j = shapely.STRtree(geometries).query(geometries, predicate="dwithin", distance=_NEAR * step)
        near[i, j] = True
        np.fill_diagonal(near, False)
        self.hops = shortest_path(csr_array(near), unweighted=True, directed=False)

        self.islands = _island_groups(geometries, part, step)
        self.coast_share, self.coast_direction = _coasts(geometries, step)

        # Cost of each tile for each region: squared distance, adjusted by the land under the tile.
        tiles = np.asarray(polygons, dtype=object)
        area = shapely.area(tiles)
        covered = []
        for j_ in range(int(part.max()) + 1):
            land = shapely.union_all([working[i] for i in np.flatnonzero(part == j_)])
            shapely.prepare(land)
            covered.append(np.minimum(shapely.area(shapely.intersection(tiles, land)) / area, 1.0))
        cover = np.array(covered)
        own = cover[part]
        other = cover.sum(axis=0)[None, :] - own
        target = np.array([g.centroid.coords[0] for g in working], dtype=float)
        distance = ((target[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2) / step**2
        self.cost = distance + _LAND * (1.0 - 2.0 * own + 2.0 * other)

    def contact_weight(self, a: int, b: int) -> float:
        """Cost of a contact of two regions that are not neighbors."""
        near = self.hops[a, b] < _FAR_HOPS
        if self.part[a] == self.part[b]:
            return 0.0 if near else _FALSE
        together = self.islands[a] >= 0 and self.islands[a] == self.islands[b]
        return 0.0 if near and together else _FOREIGN

    def solve(
        self, start: NDArray[np.intp], cuts: list[list[int]], widen: set[int]
    ) -> tuple[NDArray[np.intp] | None, float]:
        """Best tiles found near *start*, and the seconds the solver took; None without a solution."""
        candidates: list[list[int]] = []
        for r in range(self.n):
            tiles = {int(start[r]), *self.nbrs[start[r]]}
            if r in widen:  # also tiles two steps away and tiles next to the neighbors of the region
                tiles |= {u for t in list(tiles) for u in self.nbrs[t]}
                for b in np.flatnonzero(self.neighbor[r]):
                    tiles |= {int(start[b]), *self.nbrs[start[b]]}
            candidates.append(sorted(tiles))
        var: dict[tuple[int, int], int] = {}
        for r in range(self.n):
            for t in candidates[r]:
                var[r, t] = len(var)
        at_tile: dict[int, list[tuple[int, int]]] = {}
        for (r, t), k in var.items():
            at_tile.setdefault(t, []).append((r, k))

        rows: list[int] = []
        cols: list[int] = []
        values: list[float] = []
        lower: list[float] = []
        upper: list[float] = []
        slack: list[float] = []

        def new_slack(weight: float) -> int:
            slack.append(weight)
            return len(var) + len(slack) - 1

        def add(entries: list[tuple[int, float]], low: float, high: float) -> None:
            for k, v in entries:
                rows.append(len(lower))
                cols.append(k)
                values.append(v)
            lower.append(low)
            upper.append(high)

        for r in range(self.n):
            add([(var[r, t], 1.0) for t in candidates[r]], 1, 1)
        for t in sorted(at_tile):
            if len(at_tile[t]) > 1:
                add([(k, 1.0) for _, k in at_tile[t]], 0, 1)

        # Borders: a region on a tile needs its neighbor on an adjacent tile in the right direction.
        lost: list[int] = []
        for (a, b), share in zip(self.pairs, self.share, strict=True):
            weight = _BRIDGE if (a, b) in self.bridges else _BORDER * (1.0 + 3.0 * min(share / _FULL_SHARE, 1.0))
            s = new_slack(weight)
            lost.append(s)
            true = self.position[b] - self.position[a]
            for t in candidates[a]:
                ok = [u for u in self.nbrs[t] if (b, u) in var and np.dot(self.centers[u] - self.centers[t], true) > 0]
                add([(var[a, t], 1.0), *[(var[b, u], -1.0) for u in ok], (s, -1.0)], -np.inf, 0)

        # Contacts that the input does not have.
        contacts: dict[tuple[int, int], dict[int, list[int]]] = {}
        for (a, t), _ in var.items():
            for u in self.nbrs[t]:
                for b, kb in at_tile.get(u, []):
                    if b > a and not self.neighbor[a, b]:
                        contacts.setdefault((a, b), {}).setdefault(t, []).append(kb)
        for a, b in sorted(contacts):
            weight = self.contact_weight(a, b)
            if weight == 0:
                continue
            s = new_slack(weight)
            for t, others in contacts[a, b].items():
                add([(var[a, t], 1.0), *[(k, 1.0) for k in others], (s, -1.0)], -np.inf, 1)

        # Coast: the tile next to a coastal region on the side of its coast stays unused.
        degree = max(len(x) for x in self.nbrs)
        aligned = math.cos(math.radians(180.0 / degree + 5.0))
        for r in np.flatnonzero(self.coast_share >= _COAST_SHARE):
            s = new_slack(_COAST * float(self.coast_share[r]))
            for t in candidates[r]:
                around = self.nbrs[t]
                offset = self.centers[around] - self.centers[t]
                cosine = offset @ self.coast_direction[r] / np.linalg.norm(offset, axis=1)
                k = int(np.argmax(cosine))
                if cosine[k] < aligned:
                    continue  # the lattice has no neighbor on that side
                occupied = [(j, 1.0) for other, j in at_tile.get(around[k], []) if other != r]
                if occupied:
                    add([(var[int(r), t], 1.0), *occupied, (s, -1.0)], -np.inf, 1)

        # Connectivity: at least one of the borders between a stray piece and the rest is kept.
        for border in cuts:
            s = new_slack(_CUT)
            add([*[(lost[k], 1.0) for k in border], (s, -float(len(border)))], -np.inf, len(border) - 1)

        n_vars = len(var) + len(slack)
        matrix = coo_array((values, (rows, cols)), shape=(len(lower), n_vars)).tocsr()
        objective = np.concatenate([[self.cost[r, t] for r, t in var], slack])
        integrality = np.concatenate([np.ones(len(var)), np.zeros(len(slack))])
        began = time.perf_counter()
        result = milp(
            objective,
            constraints=LinearConstraint(matrix, lower, upper),
            integrality=integrality,
            bounds=Bounds(0, 1),
            options={"node_limit": _NODE_LIMIT, "time_limit": _TIME_LIMIT, "mip_rel_gap": 1e-3},
        )
        seconds = time.perf_counter() - began
        if result.x is None:
            return None, seconds
        tile_of = np.full(self.n, -1, dtype=np.intp)
        for (r, t), k in var.items():
            if result.x[k] > 0.5:
                tile_of[r] = t
        if np.any(tile_of < 0) or len(np.unique(tile_of)) < self.n:
            return None, seconds
        return tile_of, seconds

    def stray_pieces(self, tile_of: NDArray[np.intp]) -> list[list[int]]:
        """Regions of each piece of a land mass that is apart from its largest piece."""
        out: list[list[int]] = []
        for j in range(int(self.part.max()) + 1):
            members = np.flatnonzero(self.part == j)
            if len(members) < 2:
                continue
            at = {int(tile_of[r]): k for k, r in enumerate(members)}
            adjacency = np.zeros((len(members), len(members)), dtype=bool)
            for tile, k in at.items():
                for u in self.nbrs[tile]:
                    if u in at:
                        adjacency[k, at[u]] = True
            labels = connected_components(csr_array(adjacency), directed=False)[1]
            pieces = sorted((members[labels == x].tolist() for x in range(labels.max() + 1)), key=len, reverse=True)
            out.extend(pieces[1:])
        return out


def assign_single(
    geometries: list,
    working: list,
    part: NDArray[np.intp],
    centers: NDArray[np.floating],
    nbrs: list[list[int]],
    polygons: Sequence,
    step: float,
) -> NDArray[np.intp]:
    """Tile of each region, one tile per region.

    A linear assignment places the regions by distance and by the land under
    the tiles. An integer program then chooses, among the assigned tile of each
    region and its neighbors, the tiles that best keep borders between
    neighbors, avoid contacts that the input does not have and leave the coast
    of coastal regions open. Where a land mass ends up in pieces, a constraint
    that joins the piece to the rest is added and the program is solved again.

    Parameters
    ----------
    geometries : list of shapely geometries
        One geometry per region; neighbors, coasts and directions come from these.
    working : list of shapely geometries
        Geometries that the regions are placed by.
    part : NDArray[np.intp]
        Land mass of each region.
    centers : NDArray[np.floating]
        Tile centers, shape ``(m, 2)``.
    nbrs : list of list of int
        Neighbors of each tile.
    polygons : sequence of shapely polygons
        Tile outlines.
    step : float
        Distance between neighboring tile centers.

    Returns
    -------
    NDArray[np.intp]
        Tile of each region.
    """
    problem = _Problem(geometries, working, part, centers, nbrs, polygons, step)
    regions, tiles = linear_sum_assignment(problem.cost)
    start = np.empty(problem.n, dtype=np.intp)
    start[regions] = tiles

    best = start
    cuts: list[list[int]] = []
    widen: set[int] = set()
    for _ in range(_CUT_ROUNDS + 1):
        found, seconds = problem.solve(start, cuts, widen)
        if seconds >= _TIME_LIMIT:
            warnings.warn(
                "TileLayout stopped the solver at its time limit; the result may differ between runs",
                UserWarning,
                stacklevel=4,
            )
        if found is None:
            warnings.warn(
                "TileLayout found no solution of the contact program; the result keeps the previous assignment",
                UserWarning,
                stacklevel=4,
            )
            break
        best = found
        added = False
        for piece in problem.stray_pieces(found):
            inside = np.zeros(problem.n, dtype=bool)
            inside[piece] = True
            border = [k for k, (a, b) in enumerate(problem.pairs) if inside[a] != inside[b] and part[a] == part[b]]
            if border:
                cuts.append(border)
                widen |= {r for k in border for r in problem.pairs[k]}
                added = True
        if not added:
            break
    return best
