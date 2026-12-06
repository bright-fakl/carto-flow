"""Assignment of one tile per region: a shape-aware linear assignment, then simulated annealing."""

from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components, shortest_path

from ....geo_utils.adjacency import find_bordering_pairs
from ._anneal import Terms, anneal

# Weights, in units of one squared tile step of displacement.
_LAND = 1.5  # tiles over the land mass of the region (reward) or over another one (cost)
_BORDER = 1.0  # a lost border, scaled by 1 to 4 with its share of the shorter outline
_FULL_SHARE = 0.25  # share of the shorter outline from which a border has the full weight
_BRIDGE = 10.0  # a lost border that alone connects two groups of regions
_FALSE = 2.0  # contact of regions that are far apart in the input
_FOREIGN = 4.0  # contact of regions of different land masses
_COAST = 4.0  # times the coast share: a used tile on the side of the coast of a coastal region
_WRONG_ANGLE = 120.0  # degrees from the true direction at which a touching pair counts as lost
_SPLIT = 20.0  # a piece of a land mass beyond the first
_HOLE = 10.0  # times the land share: an unused tile surrounded by used tiles

_COAST_SHARE = 0.2  # share of the outline without a neighbor from which a region counts as coastal
_COAST_SAMPLES = 400  # points on each outline
_NEAR = 0.5  # gap in tile steps below which two regions, or two small land masses, count as near
_FAR_HOPS = 3  # steps in the graph of neighbors and near regions from which two regions are far apart
_REACH = 3  # steps from its tile in the linear assignment that a region may move
_MOVES = 12_000  # tried moves per region in one run
_RUNS = 4  # independent runs, side by side on threads; the best is taken
_UNUSABLE = 1e4  # cost of a tile that a region may not use, far above any other cost
_TEMPERATURE = (3.0, 3.0 * 0.05**0.6)  # first and last temperature


def _pairs_matrix(n: int, pairs: Sequence[tuple[int, int]]) -> NDArray[np.bool_]:
    m = np.zeros((n, n), dtype=bool)
    for a, b in pairs:
        m[a, b] = m[b, a] = True
    return m


def _bridges(n: int, pairs: Sequence[tuple[int, int]]) -> set[tuple[int, int]]:
    """Pairs whose removal splits a component of the neighbor graph."""
    around: list[list[int]] = [[] for _ in range(n)]
    for a, b in pairs:
        around[a].append(b)
        around[b].append(a)
    order = [-1] * n  # when the depth-first search reached a region
    low = [0] * n  # earliest order reachable from its subtree by one pair outside the search tree
    cut: set[tuple[int, int]] = set()
    seen = 0
    for root in range(n):
        if order[root] >= 0:
            continue
        order[root] = low[root] = seen
        seen += 1
        stack = [(root, -1, iter(around[root]))]
        while stack:
            a, parent, rest = stack[-1]
            b = next(rest, -1)
            if b < 0:
                stack.pop()
                if parent >= 0:
                    low[parent] = min(low[parent], low[a])
                    if low[a] > order[parent]:
                        cut.add((parent, a))
            elif order[b] < 0:
                order[b] = low[b] = seen
                seen += 1
                stack.append((b, a, iter(around[b])))
            elif b != parent:
                low[a] = min(low[a], order[b])
    return {(a, b) for a, b in pairs if (a, b) in cut or (b, a) in cut}


def _outline_points(geometry: shapely.Geometry, fractions: NDArray[np.float64]) -> NDArray[np.float64]:
    """Coordinates of the points at *fractions* of the length of the outline of *geometry*."""
    coords, ring = shapely.get_coordinates(shapely.get_parts(geometry.boundary), return_index=True)
    length = np.hypot(*np.diff(coords, axis=0).T)
    length[np.diff(ring) != 0] = 0.0  # no outline between the end of a ring and the start of the next
    along = np.r_[0.0, np.cumsum(length)]
    at = fractions * along[-1]
    i = np.clip(np.searchsorted(along, at, side="right") - 1, 0, len(length) - 1)
    t = (at - along[i]) / np.where(length[i] > 0, length[i], 1.0)
    return coords[i] + t[:, None] * (coords[i + 1] - coords[i])


def _coasts(geometries: list, step: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Share of each outline without another region alongside, and the mean outward direction of that share."""
    n = len(geometries)
    shapes = np.asarray(geometries, dtype=object)
    shapely.prepare(shapes)
    bounds = shapely.bounds(shapes)
    within = 0.05 * step  # distance up to which another region runs alongside
    first, second = shapely.STRtree(shapes).query(shapes, predicate="dwithin", distance=within)
    share = np.zeros(n)
    direction = np.zeros((n, 2))
    fractions = (np.arange(_COAST_SAMPLES) + 0.5) / _COAST_SAMPLES
    for r, g in enumerate(geometries):
        coords = _outline_points(g, fractions)
        shared = np.zeros(_COAST_SAMPLES, dtype=bool)
        for other in second[(first == r) & (second != r)]:
            x0, y0, x1, y1 = bounds[other] + (-within, -within, within, within)
            x, y = coords[:, 0], coords[:, 1]
            open_ = np.flatnonzero(~shared & (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
            if len(open_):
                shared[open_] = shapely.dwithin(shapes[other], shapely.points(coords[open_]), within)
        share[r] = 1.0 - shared.mean()
        out = coords - np.asarray(g.centroid.coords[0])
        out /= np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]
        total = out[~shared].sum(axis=0)
        direction[r] = total / max(np.linalg.norm(total), 1e-12)
    return share, direction


def covered_share(tiles: NDArray, land: shapely.Geometry) -> NDArray[np.float64]:
    """Share of the area of each tile that lies over *land*."""
    shapely.prepare(land)
    out = np.zeros(len(tiles))
    over = np.flatnonzero(shapely.intersects(land, tiles))
    inside = shapely.contains_properly(land, tiles[over])
    out[over[inside]] = 1.0
    edge = over[~inside]  # only these need the intersection
    out[edge] = np.minimum(shapely.area(shapely.intersection(tiles[edge], land)) / shapely.area(tiles[edge]), 1.0)
    return out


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


def _straight(centers: NDArray[np.floating], nbrs: list[list[int]]) -> NDArray[np.int64]:
    """Tile one step along each direction that occurs between neighbors of the lattice, or -1."""
    directions: list[float] = []
    found: list[tuple[int, int, int]] = []
    for t, around in enumerate(nbrs):
        for u in around:
            offset = centers[u] - centers[t]
            angle = math.atan2(offset[1], offset[0])
            k = next((i for i, other in enumerate(directions) if math.cos(angle - other) > 0.999), len(directions))
            if k == len(directions):
                directions.append(angle)
            found.append((t, k, u))
    out = np.full((len(nbrs), len(directions)), -1, dtype=np.int64)
    for t, k, u in found:
        out[t, k] = u
    return out


def _best_of_runs(terms: Terms, start: NDArray[np.int64], reach: NDArray[np.bool_]) -> NDArray[np.int64]:
    """Tiles of the run with the lowest energy among independent seeded runs of the annealing."""
    n_moves = _MOVES * len(start)
    with ThreadPoolExecutor(_RUNS) as pool:
        runs = pool.map(lambda seed: anneal(terms, start, reach, n_moves, *_TEMPERATURE, seed), range(_RUNS))
        return min(runs, key=lambda x: x[1])[0]  # the first of equals


def _lattice_terms(centers: NDArray[np.floating], nbrs: list[list[int]]) -> dict:
    """Arrays and constants of the energy that follow from the lattice."""
    m, degree = len(centers), max(len(x) for x in nbrs)
    nbr = np.full((m, degree), -1, dtype=np.int64)
    touching = np.zeros((m, m), dtype=bool)
    for t, around in enumerate(nbrs):
        nbr[t, : len(around)] = around
        touching[t, around] = True
    return {
        "nbr": nbr,
        "touching": touching,
        "ahead": _straight(centers, nbrs),
        "centers": np.ascontiguousarray(centers, dtype=np.float64),
        # no lattice does better than half the angle between its directions
        "right": math.cos(math.radians(180.0 / degree + 0.5)),
        "wrong": math.cos(math.radians(_WRONG_ANGLE)),
    }


def _pair_terms(n: int, pairs: Sequence[tuple[int, int]], strength: Sequence[float]) -> dict:
    """Arrays of the energy that follow from the neighbor pairs and their strengths in [0, 1]."""
    bridges = _bridges(n, pairs)
    neighbor = _pairs_matrix(n, pairs)
    border = np.zeros((n, n))
    for (a, b), value in zip(pairs, strength, strict=True):
        border[a, b] = border[b, a] = _BRIDGE if (a, b) in bridges else _BORDER * (1.0 + 3.0 * value)
    friends = np.full((n, max(1, int(neighbor.sum(axis=1).max()))), -1, dtype=np.int64)
    for a in range(n):
        mine = np.flatnonzero(neighbor[a])
        friends[a, : len(mine)] = mine
    return {"border": border, "friends": friends}


class _Problem:
    """Everything about one input that the solves share.

    *links*, a symmetric matrix of strengths in [0, 1], replaces the neighbor
    pairs derived from the geometries; its nonzero entries are the pairs.
    """

    def __init__(
        self,
        geometries: list,
        working: list,
        part: NDArray[np.intp],
        centers: NDArray[np.floating],
        nbrs: list[list[int]],
        polygons: Sequence,
        step: float,
        links: NDArray[np.float64] | None = None,
    ) -> None:
        n = self.n = len(geometries)
        self.centers, self.nbrs, self.step, self.part = centers, nbrs, step, part
        self.position = np.array([g.centroid.coords[0] for g in geometries], dtype=float)

        if links is None:
            bordering = find_bordering_pairs(geometries)
            self.pairs = [(int(a), int(b)) for a, b, _ in bordering]
            outline = np.array([g.length for g in geometries])
            self.strength = [min(w / min(outline[a], outline[b]) / _FULL_SHARE, 1.0) for a, b, w in bordering]
        else:
            self.pairs = [(int(a), int(b)) for a, b in zip(*np.nonzero(np.triu(links, 1)), strict=True)]
            self.strength = [float(links[a, b]) for a, b in self.pairs]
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
        lands = [
            shapely.union_all([working[i] for i in np.flatnonzero(part == j_)]) for j_ in range(int(part.max()) + 1)
        ]
        cover = np.array([covered_share(tiles, land) for land in lands])
        own = cover[part]
        other = cover.sum(axis=0)[None, :] - own
        target = np.array([g.centroid.coords[0] for g in working], dtype=float)
        distance = ((target[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2) / step**2
        self.cost = distance + _LAND * (1.0 - 2.0 * own + 2.0 * other)
        self.land_share = np.minimum(cover.sum(axis=0), 1.0)

    def contact_weights(self) -> NDArray[np.float64]:
        """Cost of a contact of each two regions; 0 for neighbors and for a region with itself."""
        near = self.hops < _FAR_HOPS
        together = (self.islands[:, None] == self.islands[None, :]) & (self.islands >= 0)[:, None]
        same = self.part[:, None] == self.part[None, :]
        out = np.where(same, np.where(near, 0.0, _FALSE), np.where(near & together, 0.0, _FOREIGN))
        out[self.neighbor] = 0.0
        np.fill_diagonal(out, 0.0)
        return out

    def terms(self) -> Terms:
        """Arrays of the energy."""
        n, m = self.n, len(self.centers)
        degree = max(len(x) for x in self.nbrs)
        lattice = _lattice_terms(self.centers, self.nbrs)
        contact = self.contact_weights()

        # Coast: the tile next to a coastal region on the side of its coast stays unused.
        aligned = math.cos(math.radians(180.0 / degree + 5.0))
        side = np.full((n, m), -1, dtype=np.int64)
        coast = np.where(self.coast_share >= _COAST_SHARE, _COAST * self.coast_share, 0.0)
        for t, around in enumerate(self.nbrs):
            if not around:
                continue
            offset = self.centers[around] - self.centers[t]
            cosine = self.coast_direction @ offset.T / np.linalg.norm(offset, axis=1)
            k = np.argmax(cosine, axis=1)
            facing = (coast > 0) & (cosine[np.arange(n), k] >= aligned)  # else no neighbor on that side
            side[facing, t] = np.asarray(around)[k[facing]]

        full = np.array([len(x) == degree for x in self.nbrs])
        return Terms(
            **lattice,
            **_pair_terms(n, self.pairs, self.strength),
            cost=np.ascontiguousarray(self.cost, dtype=np.float64),
            position=np.ascontiguousarray(self.position),
            contact=contact,
            side=side,
            coast=coast,
            hole=np.where(full, _HOLE * self.land_share, 0.0),
            part=np.ascontiguousarray(self.part, dtype=np.int64),
            members=np.argsort(self.part, kind="stable").astype(np.int64),
            first=np.r_[0, np.cumsum(np.bincount(self.part))].astype(np.int64),
            split=_SPLIT,
        )

    def reach(self, start: NDArray[np.intp]) -> NDArray[np.bool_]:
        """Tiles that each region may use: those within reach of its tile in *start*."""
        out = np.zeros((self.n, len(self.centers)), dtype=bool)
        for r in range(self.n):
            seen = front = {int(start[r])}
            for _ in range(_REACH):
                front = {u for t in front for u in self.nbrs[t]} - seen
                seen = seen | front
            out[r, list(seen)] = True
        return out


def assign_single(
    geometries: list,
    working: list,
    part: NDArray[np.intp],
    centers: NDArray[np.floating],
    nbrs: list[list[int]],
    polygons: Sequence,
    step: float,
    links: NDArray[np.float64] | None = None,
    usable: NDArray[np.bool_] | None = None,
) -> NDArray[np.intp]:
    """Tile of each region, one tile per region.

    A linear assignment places the regions by distance and by the land under
    the tiles. Simulated annealing then moves regions to nearby tiles to keep
    borders between neighbors, avoid contacts that the input does not have,
    leave the coast of coastal regions open, avoid enclosed unused tiles over
    land and keep each land mass in one piece. Of several independent runs the
    one with the lowest energy is taken. The random numbers are seeded, so
    equal input gives equal output.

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
    links : NDArray[np.float64], optional
        Symmetric strengths in [0, 1] of the neighbor pairs, shape ``(n, n)``.
        None derives the pairs and their strengths from *geometries*.
    usable : NDArray[np.bool_], optional
        Whether each region may use each tile, shape ``(n, m)``. A region never
        takes a tile that is not usable by it, in the linear assignment or in
        the annealing. None allows every tile. The usable tiles must leave a
        tile for every region.

    Returns
    -------
    NDArray[np.intp]
        Tile of each region.
    """
    problem = _Problem(geometries, working, part, centers, nbrs, polygons, step, links)
    if usable is not None:
        problem.cost = problem.cost + np.where(usable, 0.0, _UNUSABLE)  # the linear assignment avoids these tiles
    regions, tiles = linear_sum_assignment(problem.cost)
    start = np.empty(problem.n, dtype=np.int64)
    start[regions] = tiles
    if problem.n < 2:
        return start.astype(np.intp)
    reach = problem.reach(start)
    if usable is not None:
        reach &= usable
    return _best_of_runs(problem.terms(), start, reach).astype(np.intp)
