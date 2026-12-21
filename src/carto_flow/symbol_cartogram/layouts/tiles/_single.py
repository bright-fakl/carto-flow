"""Assignment of one tile per region: a shape-aware linear assignment, then simulated annealing.

The problem: a lattice of equal tiles (squares, hexagons, ...) is laid over a
map, and every region must get exactly one tile. The result should look like
the map: neighbors should touch, regions that are not neighbors should not,
and each island or mainland should stay in one piece.

The solution has two stages.

1. **Start.** A linear assignment (the Hungarian method) gives every region a
   distinct tile at the lowest total cost, where the cost of a tile is how far
   it lies from the centroid of the region, adjusted by how much of the tile is
   over the land of the region. It is the best placement if only positions
   counted, and it ignores neighbors.
2. **Improvement.** Simulated annealing (``_anneal.py``) then moves regions to
   nearby tiles. It lowers an *energy*: the cost of the start plus penalties for
   every property of the map that the layout loses. The penalties are listed
   with their weights below and are built in :class:`_Problem`.

Both stages can be limited to a set of tiles that each region may use (the ``usable``
argument of :func:`assign_single`): a region never takes another tile. The layout
passes it when ``compactness`` or ``components`` ask for an allocation.

The energy is a plain sum, so a weight says how much one kind of defect costs
against another. All weights are in units of one squared tile step of
displacement: a region that sits one tile step from its centroid costs 1.
"""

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

from ...adjacency import find_neighbor_pairs
from ._anneal import Terms, anneal
from ._lattice import Lattice, lift

# Weights of the energy, in units of one squared tile step of displacement.
# A "land mass" is a connected piece of the map (a mainland or an island group).
_LAND = 1.5  # tiles over the land mass of the region (reward) or over another one (cost)
_BORDER = 1.0  # a lost border, scaled by 1 to 4 with its share of the shorter outline
_FULL_SHARE = 0.25  # share of the shorter outline from which a border has the full weight
_BRIDGE = 10.0  # a lost border that alone connects two groups of regions (losing it splits the map)
_FALSE = 2.0  # contact of regions that are far apart in the input
_FOREIGN = 4.0  # contact of regions of different land masses
_COAST = 4.0  # times the coast share: a used tile on the side of the coast of a coastal region
_WRONG_ANGLE = 120.0  # degrees from the true direction at which a touching pair counts as lost
_SPLIT = 20.0  # a piece of a land mass beyond the first
_HOLE = 10.0  # times the land share: an unused tile surrounded by used tiles

# Constants that define the inputs of the energy rather than weigh it.
_COAST_SHARE = 0.2  # share of the outline without a neighbor from which a region counts as coastal
_COAST_SAMPLES = 400  # points on each outline
_NEAR = 0.5  # gap in tile steps below which two regions, or two small land masses, count as near
_FAR_HOPS = 3  # steps in the graph of neighbors and near regions from which two regions are far apart
_REACH = 3  # steps from its tile in the linear assignment that a region may move

# Search effort. More moves find lower energies more reliably but take longer; 12,000
# moves per region was where the energy of the test maps stopped improving.
_MOVES = 12_000  # tried moves per region in one run
_RUNS = 4  # independent runs, side by side on threads; the best is taken
# Cost added to a tile that a region may not use. It is far above every other cost, so the linear
# assignment takes such a tile only if no other choice is left, which the usable tiles exclude.
_UNUSABLE = 1e4
# Annealing accepts a worse move with probability exp(-increase / temperature). It starts
# hot, so that regions can leave a poor start, and ends cold, so that it only keeps
# improvements. The final temperature is 0.05 ** 0.6 (about 0.17) of the first.
_TEMPERATURE = (3.0, 3.0 * 0.05**0.6)  # first and last temperature


def _pairs_matrix(n: int, pairs: Sequence[tuple[int, int]]) -> NDArray[np.bool_]:
    """Symmetric boolean matrix with True where two regions form a pair."""
    m = np.zeros((n, n), dtype=bool)
    for a, b in pairs:
        m[a, b] = m[b, a] = True
    return m


def _bridges(n: int, pairs: Sequence[tuple[int, int]]) -> set[tuple[int, int]]:
    """Pairs whose removal splits a component of the neighbor graph.

    Such a pair is the only link between two groups of regions, so losing its
    contact would cut the map in two; the energy weighs it much higher. This is
    the classic bridge search in a graph: a depth-first search numbers the
    regions in the order it reaches them (``order``) and records for each the
    earliest numbered region that its subtree can get back to without using the
    pair it came by (``low``). If a subtree cannot get back above its parent, the
    pair to the parent is a bridge. The search keeps an explicit stack, because
    recursion would fail on maps with thousands of regions.
    """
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
    """Coordinates of the points at *fractions* of the length of the outline of *geometry*.

    A fraction of 0.25 is the point one quarter of the way around the outline,
    measured along its length and counting every ring (outer rings and holes).
    """
    coords, ring = shapely.get_coordinates(shapely.get_parts(geometry.boundary), return_index=True)
    length = np.hypot(*np.diff(coords, axis=0).T)  # length of each segment between two vertices
    length[np.diff(ring) != 0] = 0.0  # no outline between the end of a ring and the start of the next
    along = np.r_[0.0, np.cumsum(length)]  # distance from the start to each vertex
    at = fractions * along[-1]  # wanted distances
    # Segment that holds each wanted distance, then the point at the right share of that segment.
    i = np.clip(np.searchsorted(along, at, side="right") - 1, 0, len(length) - 1)
    t = (at - along[i]) / np.where(length[i] > 0, length[i], 1.0)
    return coords[i] + t[:, None] * (coords[i + 1] - coords[i])


def _coasts(geometries: list, step: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Share of each outline without another region alongside, and the mean outward direction of that share.

    The part of an outline that has no other region next to it is the *coast*
    (sea, or the edge of the map). The layout uses it to leave the tile on the
    coast side of a coastal region unused, so that the tiles do not fill bays
    and the coast stays visible.

    The outline is sampled at ``_COAST_SAMPLES`` evenly spaced points. A point is
    *shared* if another region lies within a small distance. The coast share is
    the fraction of points that are not shared, and the direction is the average
    of the unit vectors from the region centroid to those points. A region
    without an outline (a point, or a polygon collapsed to one) has no coast:
    its share is 0 and its direction is the zero vector.
    """
    n = len(geometries)
    shapes = np.asarray(geometries, dtype=object)
    shapely.prepare(shapes)  # speeds up the repeated distance tests
    bounds = shapely.bounds(shapes)
    within = 0.05 * step  # distance up to which another region runs alongside
    # Candidate neighbors of every region, found with a spatial index instead of testing all pairs.
    first, second = shapely.STRtree(shapes).query(shapes, predicate="dwithin", distance=within)
    share = np.zeros(n)
    direction = np.zeros((n, 2))
    fractions = (np.arange(_COAST_SAMPLES) + 0.5) / _COAST_SAMPLES
    for r, g in enumerate(geometries):
        if g.length == 0:
            continue
        coords = _outline_points(g, fractions)
        shared = np.zeros(_COAST_SAMPLES, dtype=bool)
        for other in second[(first == r) & (second != r)]:
            # Only points inside the bounding box of the other region (widened by the distance)
            # and not yet known to be shared can be close to it; testing only these saves time.
            x0, y0, x1, y1 = bounds[other] + (-within, -within, within, within)
            x, y = coords[:, 0], coords[:, 1]
            open_ = np.flatnonzero(~shared & (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
            if len(open_):
                shared[open_] = shapely.dwithin(shapes[other], shapely.points(coords[open_]), within)
        share[r] = 1.0 - shared.mean()
        # Unit vectors from the centroid to the outline points, averaged over the coast points.
        out = coords - np.asarray(g.centroid.coords[0])
        out /= np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]
        total = out[~shared].sum(axis=0)
        direction[r] = total / max(np.linalg.norm(total), 1e-12)
    return share, direction


def covered_share(tiles: NDArray, land: shapely.Geometry) -> NDArray[np.float64]:
    """Share of the area of each tile that lies over *land*.

    Returns 0 for a tile outside the land and 1 for a tile fully inside it. Only
    tiles on the edge of the land need the (slow) computation of the overlapping
    area; the two cheap tests settle all other tiles first.
    """
    shapely.prepare(land)
    out = np.zeros(len(tiles))
    over = np.flatnonzero(shapely.intersects(land, tiles))  # tiles that touch the land at all
    inside = shapely.contains_properly(land, tiles[over])  # tiles wholly inside it
    out[over[inside]] = 1.0
    edge = over[~inside]  # only these need the intersection
    out[edge] = np.minimum(shapely.area(shapely.intersection(tiles[edge], land)) / shapely.area(tiles[edge]), 1.0)
    return out


def _island_groups(geometries: list, part: NDArray[np.intp], step: float) -> NDArray[np.intp]:
    """Group of nearby small land masses of each region; -1 for regions of the largest land mass.

    Small land masses (islands) that lie close together, such as the islands of
    an archipelago, form one group. Regions of one group may touch each other
    without penalty, because the input has them almost touching. The largest
    land mass (the one with the most regions) never forms a group.
    """
    main = int(np.argmax(np.bincount(part)))  # land mass with the most regions
    small = [j for j in range(int(part.max()) + 1) if j != main]
    if not small:
        return np.full(len(part), -1, dtype=np.intp)
    shapes = [shapely.union_all([geometries[i] for i in np.flatnonzero(part == j)]) for j in small]
    near = np.array([[a.distance(b) <= _NEAR * step for b in shapes] for a in shapes])
    return _group_islands(part, small, near)


def _group_islands(part: NDArray[np.intp], small: list[int], near: NDArray[np.bool_]) -> NDArray[np.intp]:
    """Group of every region from the *small* land masses and which of them are near each other.

    ``near[a, b]`` says whether the land masses ``small[a]`` and ``small[b]`` are near. Land masses linked by a chain
    of near relations belong to one group. Regions of other land masses get -1.
    """
    out = np.full(len(part), -1, dtype=np.intp)
    labels = connected_components(csr_array(near), directed=False)[1]
    for j, group in zip(small, labels.tolist(), strict=True):
        out[part == j] = group
    return out


def _best_of_runs(terms: Terms, start: NDArray[np.int64], reach: NDArray[np.bool_]) -> NDArray[np.int64]:
    """Tiles of the run with the lowest energy among independent seeded runs of the annealing.

    Annealing is random and can settle in a poor arrangement. Running it several
    times from the same start with different seeds, and keeping the best result,
    makes a poor outcome unlikely. The seeds are fixed (0 to ``_RUNS - 1``), so equal
    input gives equal output. The annealing code releases the interpreter lock,
    so the runs use separate processor cores.
    """
    n_moves = _MOVES * len(start)
    with ThreadPoolExecutor(_RUNS) as pool:
        runs = pool.map(lambda seed: anneal(terms, start, reach, n_moves, *_TEMPERATURE, seed), range(_RUNS))
        return min(runs, key=lambda x: x[1])[0]  # the first of equals


def _lattice_terms(lattice: Lattice) -> dict:
    """Arrays and constants of the energy that follow from the lattice.

    ``nbr`` lists the neighbor tiles of each tile (padded with -1), ``touching``
    says for any two tiles whether they touch, and ``ahead`` is the table of
    straight lines of the lattice. ``right`` and ``wrong`` are cosines of angles that judge
    the direction in which two regions touch: a touching pair costs nothing
    while the angle between the direction of its tiles and the direction of its
    centroids is below ``right`` and counts as lost from ``wrong``.
    """
    nbrs = lattice.nbrs
    m, degree = len(lattice), max(len(x) for x in nbrs)
    nbr = np.full((m, degree), -1, dtype=np.int64)
    touching = np.zeros((m, m), dtype=bool)
    for t, around in enumerate(nbrs):
        nbr[t, : len(around)] = around
        touching[t, around] = True
    return {
        "nbr": nbr,
        "touching": touching,
        "ahead": lattice.ahead,
        "centers": np.ascontiguousarray(lattice.centers, dtype=np.float64),
        "normals": np.ascontiguousarray(lattice.normals, dtype=np.float64),
        # no lattice does better than half the angle between its directions
        "right": math.cos(math.radians(180.0 / degree + 0.5)),
        "wrong": math.cos(math.radians(_WRONG_ANGLE)),
    }


def _pair_terms(n: int, pairs: Sequence[tuple[int, int]], strength: Sequence[float]) -> dict:
    """Arrays of the energy that follow from the neighbor pairs and their strengths in [0, 1].

    ``border[a, b]`` is the cost of a pair that does not touch: from 1 for a
    short border to 4 for a long one (a strength of 1), or ``_BRIDGE`` if the
    pair is the only link between two groups. ``friends`` lists the neighbors of
    each region (padded with -1) for quick access in the annealing.
    """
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

    The methods ``_positions``, ``_bordering``, ``_nearby``, ``_islands``, ``_coasts`` and ``_cover`` describe how the
    input geometries relate to each other and to the tiles. Those defined here are for geometries and tiles in a plane;
    a problem on another surface overrides them and gives positions as 3D points, as the lattice does.
    """

    def __init__(
        self,
        geometries: list,
        working: list,
        part: NDArray[np.intp],
        lattice: Lattice,
        polygons: Sequence,
        step: float,
        links: NDArray[np.float64] | None = None,
    ) -> None:
        n = self.n = len(geometries)
        self.lattice, self.step, self.part = lattice, step, part
        self.position = self._positions(geometries)

        # 1. Neighbor pairs and the strength of each, from 0 to 1. Geometric neighbors are regions
        #    with a long enough shared border; the strength is the share of the shorter outline
        #    that the border takes, reaching 1 at a share of _FULL_SHARE. A supplied matrix gives
        #    the pairs and strengths directly.
        if links is None:
            bordering = self._bordering(geometries)
            self.pairs = [(int(a), int(b)) for a, b, _ in bordering]
            outline = np.array([g.length for g in geometries])
            self.strength = [min(w / min(outline[a], outline[b]) / _FULL_SHARE, 1.0) for a, b, w in bordering]
        else:
            self.pairs = [(int(a), int(b)) for a, b in zip(*np.nonzero(np.triu(links, 1)), strict=True)]
            self.strength = [float(links[a, b]) for a, b in self.pairs]
        self.neighbor = _pairs_matrix(n, self.pairs)

        # 2. How far apart two regions are in the input, in steps ("hops") over neighbors and over
        #    regions closer than half a tile. A contact of regions that are 3 or more hops apart is
        #    a false contact: the input has nothing between them.
        near = self.neighbor.copy()
        i, j = self._nearby(geometries, _NEAR * step)
        near[i, j] = True
        np.fill_diagonal(near, False)
        self.hops = shortest_path(csr_array(near), unweighted=True, directed=False)

        # 3. Groups of nearby small land masses, and the coast of each region.
        self.islands = self._islands(geometries, part, step)
        self.coast_share, self.coast_direction = self._coasts(geometries, step)

        # 4. Cost of each tile for each region (the matrix of the linear assignment and the first
        #    terms of the energy): the squared distance, in tile steps, from the tile center to the
        #    centroid of the region, plus a land term. `own` is the share of the tile over the land
        #    mass of the region and `other` the share over other land masses. The land term is
        #    -_LAND for a tile wholly over its own land, +_LAND over water and +3 * _LAND over
        #    another land mass: own land is rewarded and foreign land costs most.
        cover = self._cover(working, part, polygons)  # (land mass, tile)
        own = cover[part]
        other = cover.sum(axis=0)[None, :] - own
        target = self._positions(working)
        distance = lattice.squared_distance(target) / step**2
        self.cost = distance + _LAND * (1.0 - 2.0 * own + 2.0 * other)
        self.land_share = np.minimum(cover.sum(axis=0), 1.0)  # share of each tile over any land

    def _positions(self, geometries: list) -> NDArray[np.float64]:
        """Position of each geometry, its centroid, as 3D points of shape ``(n, 3)``."""
        return lift(np.array([g.centroid.coords[0] for g in geometries], dtype=float))

    def _bordering(self, geometries: list) -> list[tuple[int, int, float]]:
        """Neighbors in the input as ``(a, b, shared border length)`` with ``a < b``."""
        return find_neighbor_pairs(list(geometries))

    def _nearby(self, geometries: list, distance: float) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
        """Pairs of geometries, as two arrays of indices, that lie within *distance* of each other."""
        return shapely.STRtree(geometries).query(geometries, predicate="dwithin", distance=distance)

    def _islands(self, geometries: list, part: NDArray[np.intp], step: float) -> NDArray[np.intp]:
        """Group of nearby small land masses of each region, -1 for the others; see :func:`_island_groups`."""
        return _island_groups(geometries, part, step)

    def _coasts(self, geometries: list, step: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Share of the outline of each region that is coast, and the outward direction of it as 3D vectors."""
        share, direction = _coasts(geometries, step)
        return share, lift(direction)

    def _cover(self, working: list, part: NDArray[np.intp], polygons: Sequence) -> NDArray[np.float64]:
        """Share of each tile over each land mass, shape ``(land masses, tiles)``; *polygons* are the tile outlines."""
        tiles = np.asarray(polygons, dtype=object)
        lands = [
            shapely.union_all([working[i] for i in np.flatnonzero(part == j_)]) for j_ in range(int(part.max()) + 1)
        ]
        return np.array([covered_share(tiles, land) for land in lands])

    def contact_weights(self) -> NDArray[np.float64]:
        """Cost of a contact of each two regions; 0 for neighbors and for a region with itself.

        A contact of regions that the input has apart is a *false contact*, the
        picture suggesting a border that does not exist. Which contacts cost:

        - within one land mass, regions 3 or more hops apart cost ``_FALSE``;
        - between different land masses, every contact costs ``_FOREIGN``, unless
          the two regions are near each other and their land masses belong to one
          group of nearby islands.

        Neighbors never cost: touching is what they should do.
        """
        near = self.hops < _FAR_HOPS
        together = (self.islands[:, None] == self.islands[None, :]) & (self.islands >= 0)[:, None]
        same = self.part[:, None] == self.part[None, :]
        out = np.where(same, np.where(near, 0.0, _FALSE), np.where(near & together, 0.0, _FOREIGN))
        out[self.neighbor] = 0.0
        np.fill_diagonal(out, 0.0)
        return out

    def terms(self) -> Terms:
        """Arrays of the energy."""
        n, m = self.n, len(self.lattice)
        nbrs = self.lattice.nbrs
        degree = max(len(x) for x in nbrs)
        contact = self.contact_weights()

        # Coast: the tile next to a coastal region on the side of its coast stays unused.
        # side[r, t] is the neighbor of tile t that lies in the coast direction of region r (the
        # tile that should stay empty when r sits on t), or -1 if no neighbor points that way
        # within about half the angle between neighbor directions, or if r is not coastal.
        aligned = math.cos(math.radians(180.0 / degree + 5.0))
        side = np.full((n, m), -1, dtype=np.int64)
        coast = np.where(self.coast_share >= _COAST_SHARE, _COAST * self.coast_share, 0.0)
        for t, around in enumerate(nbrs):
            if not around:
                continue
            offset = self.lattice.centers[around] - self.lattice.centers[t]
            # Cosine of the angle between the coast direction of each region and each neighbor, both at tile t.
            cosine = self.lattice.tangent(self.coast_direction, t) @ self.lattice.tangent(offset, t).T
            cosine /= np.linalg.norm(offset, axis=1)
            k = np.argmax(cosine, axis=1)  # the neighbor closest to the coast direction
            facing = (coast > 0) & (cosine[np.arange(n), k] >= aligned)  # else no neighbor on that side
            side[facing, t] = np.asarray(around)[k[facing]]

        # Only a tile with the full number of neighbors can be enclosed; edge tiles never are.
        full = np.array([len(x) == degree for x in nbrs])
        return Terms(
            **_lattice_terms(self.lattice),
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
        """Tiles that each region may use: those within reach of its tile in *start*.

        Limiting every region to tiles at most ``_REACH`` steps from its start tile keeps
        the search small and stops regions from drifting far from their position on the
        map. The sets grow outward one ring of neighbor tiles at a time.
        """
        out = np.zeros((self.n, len(self.lattice)), dtype=bool)
        for r in range(self.n):
            seen = front = {int(start[r])}
            for _ in range(_REACH):
                front = {u for t in front for u in self.lattice.nbrs[t]} - seen
                seen = seen | front
            out[r, list(seen)] = True
        return out


def assign_single(
    geometries: list,
    working: list,
    part: NDArray[np.intp],
    lattice: Lattice,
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
    lattice : Lattice
        Tile centers, normals and neighbors.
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
    return solve_problem(_Problem(geometries, working, part, lattice, polygons, step, links), usable)


def solve_problem(problem: _Problem, usable: NDArray[np.bool_] | None = None) -> NDArray[np.intp]:
    """Tile of each region of *problem*: the linear assignment, then the best of the annealing runs.

    *usable* is as for :func:`assign_single`.
    """
    if usable is not None:
        # Tiles a region may not use get a very high cost, so that stage 1 gives it a usable tile.
        problem.cost = problem.cost + np.where(usable, 0.0, _UNUSABLE)
    # Stage 1: the linear assignment. `linear_sum_assignment` returns the tile of every region
    # that gives the lowest total cost with no tile used twice.
    regions, tiles = linear_sum_assignment(problem.cost)
    start = np.empty(problem.n, dtype=np.int64)
    start[regions] = tiles
    if problem.n < 2:  # nothing to improve with fewer than two regions
        return start.astype(np.intp)
    # Stage 2: annealing from that start, limited to tiles near each region's start tile, and to the
    # tiles the region may use. A move to any other tile is never tried, so the usable-tile limit holds
    # for the final result.
    reach = problem.reach(start)
    if usable is not None:
        reach &= usable
    return _best_of_runs(problem.terms(), start, reach).astype(np.intp)
