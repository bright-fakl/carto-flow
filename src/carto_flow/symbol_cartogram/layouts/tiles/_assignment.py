"""Assignment: capacitated optimal transport of tiles to groups, and contiguity repair.

This step gives the usable tiles (from ``_allocation.py``) to *groups*: the
regions themselves when exact tile counts are set, or the ``group_by`` groups.
Each group must receive a given number of tiles, its *capacity*, and its tiles
should form one connected piece close to where the group lies on the map.

It works in three stages.

1. **Optimal transport** (:func:`solve_transport`, :func:`transport_labels`).
   Every tile has a cost for every group, namely how far the tile lies from the
   group's geometry (:func:`group_cost`). Finding the cheapest way to hand the
   tiles to the groups, with each group taking exactly its capacity, is a
   *transport problem*. Here every tile goes whole to one group, which makes it
   an *assignment problem* that the Hungarian algorithm
   (``scipy.optimize.linear_sum_assignment``) solves exactly. Tiles that no
   group needs go to a *reserve*; leaving a tile unused has a cost too, which is
   lowest at the edge of the usable area, so unused tiles end up at the
   boundary and not as holes in the middle.
2. **Swap search** (:func:`swap_search`). The transport result is the cheapest
   under distance only, so a group can end up in two pieces. Exchanging single
   tiles between neighboring groups reconnects many of them.
3. **Chain search** (:func:`chain_search`). Some stray tiles cannot be fixed by a
   single swap. A chain shifts one tile each along a sequence of up to three
   groups, ending with the stray tile.

In this module a *label* array has one entry per lattice tile: the number of
the group that holds the tile, ``RESERVE`` (usable but unused) or ``UNUSABLE``
(not allowed by the allocation). *nbrs* is the list of neighbor tiles of every
tile.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable, Sequence

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_array
from scipy.spatial import cKDTree

from ._lattice import Lattice

#: Cost of a tile that a group may not use (a tile of another land part).
FORBIDDEN = 1.0e6

#: Label of an allowed tile that no group uses, in a label array over the lattice.
RESERVE = -1
#: Label of a tile that is not allowed.
UNUSABLE = -2


def tile_step(centers: NDArray[np.floating]) -> float:
    """Median distance between neighboring tile centers."""
    d, _ = cKDTree(centers).query(centers, k=2)
    return float(np.median(d[:, 1]))


def neighbor_lists(adjacency: csr_array) -> list[list[int]]:
    """Neighbors of each tile as lists."""
    adj = adjacency.tocsr()
    return [adj.indices[adj.indptr[t] : adj.indptr[t + 1]].tolist() for t in range(adj.shape[0])]


def components_of(tiles: Sequence[int], nbrs: list[list[int]]) -> list[list[int]]:
    """Connected components of a set of tiles, in order of first tile.

    Two tiles of the set are connected when they are neighbors, directly or
    through other tiles of the set. This is a depth-first search that starts a
    new component at every tile not reached yet.
    """
    members = set(tiles)
    seen: set[int] = set()
    out: list[list[int]] = []
    for t in tiles:
        if t in seen:
            continue
        seen.add(t)
        stack, comp = [t], [t]
        while stack:
            x = stack.pop()
            for u in nbrs[x]:
                if u in members and u not in seen:
                    seen.add(u)
                    stack.append(u)
                    comp.append(u)
        out.append(comp)
    return out


def group_cost(
    geometries: Sequence,
    centers: NDArray[np.floating],
    step: float,
    centroid_weight: float = 0.1,
) -> NDArray[np.floating]:
    """Cost of giving each tile to each group.

    The squared distance (in tile steps) from the tile center to the geometry
    of the group, plus *centroid_weight* times the squared distance to its
    centroid.

    The distance to the geometry is zero for a tile center inside it, so
    alone it would not tell the tiles inside a large group apart; the small
    centroid term does, and pulls the tiles of the group toward its middle.
    Squaring the distances makes one tile far away cost more than two tiles
    a bit away, which keeps groups compact.

    Parameters
    ----------
    geometries : sequence of shapely geometries
        One geometry per group.
    centers : NDArray[np.floating]
        Tile centers, shape ``(k, 2)``.
    step : float
        Distance between neighboring tile centers.
    centroid_weight : float
        Weight of the centroid term. Default: 0.1.

    Returns
    -------
    NDArray[np.floating]
        Cost, shape ``(len(geometries), k)``.
    """
    points = shapely.points(centers)
    cost = np.zeros((len(geometries), len(centers)))
    for i, g in enumerate(geometries):
        to_geometry = shapely.distance(points, g) / step
        centroid = np.asarray(g.centroid.coords[0], dtype=float)
        to_centroid = np.hypot(*(centers - centroid).T) / step
        cost[i] = to_geometry**2 + centroid_weight * to_centroid**2
    return cost


def hull_cost(centers: NDArray[np.floating], step: float) -> NDArray[np.floating]:
    """Distance (in tile steps) from each center to the boundary of the convex hull of the centers."""
    hull = shapely.convex_hull(shapely.multipoints(centers))
    target = hull.boundary if hull.geom_type == "Polygon" else hull
    return np.asarray(shapely.distance(shapely.points(centers), target)) / step


def solve_transport(
    cost: NDArray[np.floating], capacity: NDArray[np.intp], reserve_cost: NDArray[np.floating]
) -> NDArray[np.intp]:
    """Exact assignment of tiles to groups with capacities and a reserve sink.

    Group g takes exactly ``capacity[g]`` tiles, the remaining tiles go to the
    reserve at the tile's reserve cost. The problem is solved as a square
    assignment on rows replicated by capacity, so memory and time grow with
    the square of the number of usable tiles.

    Parameters
    ----------
    cost : NDArray[np.floating]
        Group-by-tile cost, shape ``(G, k)``.
    capacity : NDArray[np.intp]
        Tiles per group, shape ``(G,)``; sums to at most *k*.
    reserve_cost : NDArray[np.floating]
        Cost of leaving each tile unused, shape ``(k,)``.

    Returns
    -------
    NDArray[np.intp]
        Group of each tile, ``RESERVE`` for unused tiles.
    """
    n_groups, k = cost.shape
    n_reserve = k - int(capacity.sum())
    # Build a square k x k cost matrix. A group with capacity c is written as c identical
    # columns ("slots"), so a one-to-one assignment gives it exactly c tiles. The remaining
    # columns are reserve slots, whose cost is the reserve cost of the tile. Rows are tiles.
    blocks = [np.repeat(cost, capacity, axis=0)]
    if n_reserve > 0:
        blocks.append(np.tile(reserve_cost, (n_reserve, 1)))
    square = np.vstack(blocks).T
    rows, cols = linear_sum_assignment(square)  # the cheapest one-to-one assignment of tiles to slots
    owner = np.concatenate([np.repeat(np.arange(n_groups), capacity), np.full(n_reserve, RESERVE)])
    label = np.empty(k, dtype=np.intp)
    label[rows] = owner[cols]  # translate slots back to groups
    return label


def transport_labels(
    cost: NDArray[np.floating],
    capacity: NDArray[np.intp],
    allowed: NDArray[np.intp],
    lattice: Lattice,
    step: float,
    neighbor_iterations: int,
    beta: float = 1.0,
) -> tuple[NDArray[np.intp], NDArray[np.floating]]:
    """Assign the allowed tiles to groups, with unused tiles pushed to the edge of the allowed set.

    A tile left unused costs *beta* times its distance to the edge of the
    allowed tiles (``lattice.edge_distance``), so surplus tiles end up at the edge of
    the allowed set instead of as holes inside it. With *neighbor_iterations*
    the assignment is solved again with an added cost of 1 per used neighbor
    of an unused tile, from the previous result.

    Parameters
    ----------
    cost : NDArray[np.floating]
        Group-by-lattice-tile cost, shape ``(G, m)``.
    capacity : NDArray[np.intp]
        Tiles per group.
    allowed : NDArray[np.intp]
        Usable tiles.
    lattice : Lattice
        The tiles.
    step : float
        Distance between neighboring tile centers.
    neighbor_iterations : int
        Number of additional solves with the neighbor term.
    beta : float
        Weight of the edge term. Default: 1.

    Returns
    -------
    label : NDArray[np.intp]
        Group of each lattice tile, ``RESERVE`` or ``UNUSABLE`` otherwise.
    reserve_cost : NDArray[np.floating]
        Cost of leaving each lattice tile unused (zero for unusable tiles).
    """
    m = len(lattice)
    nbrs = lattice.nbrs
    base = beta * lattice.edge_distance(allowed, step)  # unused tiles are cheapest at the outer edge
    local_cost = cost[:, allowed]  # only the usable tiles take part
    reserve = base
    label = np.full(m, UNUSABLE, dtype=np.intp)
    label[allowed] = solve_transport(local_cost, capacity, reserve)
    # The hull cost alone can still leave an unused tile in the middle. Each extra round
    # makes a tile more expensive to leave unused the more used neighbors it has, according
    # to the previous result, so that gaps move toward the edge.
    for _ in range(neighbor_iterations):
        used = (label >= 0).astype(float)
        count = np.array([sum(used[u] for u in nbrs[t]) for t in allowed])
        reserve = base + count
        label[allowed] = solve_transport(local_cost, capacity, reserve)
    reserve_full = np.zeros(m)
    reserve_full[allowed] = reserve
    return label, reserve_full


#: Rounds of swap and chain search that repair split groups, while a round still lowers their number.
REPAIR_ROUNDS = 5
#: Groups in a chain move.
CHAIN_DEPTH = 4


def assign_groups(
    cost: NDArray[np.floating],
    capacity: NDArray[np.intp],
    allowed: NDArray[np.intp],
    lattice: Lattice,
    step: float,
) -> NDArray[np.intp]:
    """Group of each lattice tile: the transport of the allowed tiles, then the repair of split groups.

    Swaps and chain moves reconnect groups that the transport left in several pieces; they repeat while a round still
    reduces the number of split groups. The arguments and results are those of :func:`transport_labels`.
    """
    nbrs = lattice.nbrs
    label, reserve_cost = transport_labels(cost, capacity, allowed, lattice, step, neighbor_iterations=3)
    for _ in range(REPAIR_ROUNDS):
        before = split_groups(label, len(capacity), nbrs)
        label = swap_search(label, cost, reserve_cost, nbrs)
        label = chain_search(label, cost, reserve_cost, nbrs, depth=CHAIN_DEPTH)
        if split_groups(label, len(capacity), nbrs) >= before:
            break
    return label


def hand_to_members(
    label: NDArray[np.intp],
    piece_unit: NDArray[np.intp],
    unit_of_geom: NDArray[np.intp],
    geom_rank: NDArray[np.intp],
    fit: Callable[[NDArray[np.intp], NDArray[np.intp]], NDArray[np.intp]],
) -> NDArray[np.intp]:
    """Region on each lattice tile, or -1: the tiles of each unit go to its member regions.

    *label* holds the piece of each tile (``RESERVE`` or ``UNUSABLE`` for unused tiles), *piece_unit* the unit of
    each piece and *unit_of_geom* the unit of each region. A unit is a region or a group of regions. A unit of one
    region gives it all its tiles; for a group, ``fit(members, tiles)`` returns the member of each of the tiles, with
    the members in the order of *geom_rank*.
    """
    used = np.flatnonzero(label >= 0)
    assignment = np.full(len(label), -1, dtype=np.intp)
    for u in range(int(unit_of_geom.max()) + 1):
        tiles = used[piece_unit[label[used]] == u]
        members = np.flatnonzero(unit_of_geom == u).astype(np.intp)
        members = members[np.argsort(geom_rank[members], kind="stable")]
        if len(tiles) == 0:
            continue
        if len(members) == 1:
            assignment[tiles] = members[0]
        else:
            assignment[tiles] = fit(members, tiles)
    return assignment


def warn_defects(
    label: NDArray[np.intp],
    cost: NDArray[np.floating] | None,
    n_groups: int,
    nbrs: list[list[int]],
    stacklevel: int,
) -> None:
    """Warn about groups in more than one piece, and about tiles on a land mass other than the group's own."""
    n_split = split_groups(label, n_groups, nbrs)[0]
    if n_split:
        warnings.warn(
            f"{n_split} group(s) are split into more than one piece; contiguity is not guaranteed "
            "for compactness close to 1",
            UserWarning,
            stacklevel=stacklevel,
        )
    used = np.flatnonzero(label >= 0)
    if cost is not None and np.any(cost[label[used], used] >= FORBIDDEN / 2):
        warnings.warn("Some tiles lie outside the land mass of their region", UserWarning, stacklevel=stacklevel)


def match_members(
    members: NDArray[np.intp],
    counts: NDArray[np.intp],
    cents: NDArray[np.floating],
    tile_centers: NDArray[np.floating],
) -> NDArray[np.intp]:
    """Member of each tile of a group: centroids of the members fitted to the tiles, then matched.

    The tiles of a group form a blob that is smaller or larger than the
    group on the map, and shifted. To decide which member gets which tile,
    the member centroids *cents* are first moved and scaled to cover the blob in the
    same way (same center, same spread). Each member appears once per tile it
    needs (``rep``). A linear assignment then gives every tile the member whose
    fitted centroid is nearest, with no member getting more tiles than it needs.
    Centroids and tile centers are coordinates in one plane.
    """
    rep = np.repeat(np.arange(len(members)), counts[members])  # one entry per tile a member needs
    weights = counts[members].astype(float)
    # Centers (weighted means) and spreads (weighted root-mean-square distance from the center)
    # of the member centroids and of the tile centers.
    mu_c = (cents * weights[:, None]).sum(0) / weights.sum()
    mu_t = tile_centers.mean(0)
    spread_c = float(np.sqrt((weights * ((cents - mu_c) ** 2).sum(1)).sum() / weights.sum()))
    spread_t = float(np.sqrt(((tile_centers - mu_t) ** 2).sum(1).mean()))
    scale = spread_t / spread_c if spread_c > 0 else 1.0
    fitted = (cents[rep] - mu_c) * scale + mu_t  # translate and scale the centroids onto the tiles
    d = ((fitted[:, None, :] - tile_centers[None, :, :]) ** 2).sum(-1)
    rows, cols = linear_sum_assignment(d)
    out = np.empty(len(tile_centers), dtype=np.intp)
    out[cols] = members[rep[rows]]
    return out


def _extra_components(tiles: Iterable[int], nbrs: list[list[int]]) -> int:
    """Number of connected pieces of *tiles* beyond the first; 0 for one piece or none."""
    return max(len(components_of(list(tiles), nbrs)) - 1, 0)


def swap_search(
    label: NDArray[np.intp],
    cost: NDArray[np.floating],
    reserve_cost: NDArray[np.floating],
    nbrs: list[list[int]],
    max_passes: int = 60,
) -> NDArray[np.intp]:
    """Swap tiles between neighboring groups while that reduces split groups.

    For each pair of neighboring groups (a group and the reserve count as
    well) the best exchange of one tile of each, from tiles that border the
    other group, is taken when it lowers the number of extra components of the
    two groups, or leaves it unchanged and lowers the cost. Group sizes do not
    change, and a group never receives a forbidden tile.

    Parameters
    ----------
    label : NDArray[np.intp]
        Group of each lattice tile (``RESERVE``, ``UNUSABLE`` otherwise).
    cost : NDArray[np.floating]
        Group-by-lattice-tile cost, shape ``(G, m)``.
    reserve_cost : NDArray[np.floating]
        Cost of each tile in the reserve, shape ``(m,)``.
    nbrs : list of list of int
        Tile neighbors.
    max_passes : int
        Upper bound on passes over all neighboring pairs. Default: 60.

    Returns
    -------
    NDArray[np.intp]
        Updated labels.
    """
    label = label.copy()
    n_groups = cost.shape[0]
    members: dict[int, set[int]] = {g: set(np.flatnonzero(label == g).tolist()) for g in range(RESERVE, n_groups)}

    def price(g: int, t: int) -> float:
        """Cost of tile *t* held by group *g* (the reserve for a negative *g*)."""
        return float(reserve_cost[t] if g < 0 else cost[g, t])

    for _ in range(max_passes):
        improved = False
        # Pairs of groups that have a tile next to a tile of the other, found by looking at
        # the neighbors of every tile; only such pairs can swap an edge tile.
        pairs: set[tuple[int, int]] = set()
        for g in range(n_groups):
            for t in members[g]:
                for u in nbrs[t]:
                    b = int(label[u])
                    if b != g and b != UNUSABLE:
                        pairs.add((g, b) if b < 0 else (min(g, b), max(g, b)))
        for a, b in sorted(pairs):
            # Candidates: tiles of a that border b, and tiles of b that border a. Exchanging a
            # tile of one for a tile of the other leaves both group sizes unchanged.
            tiles_a = [t for t in sorted(members[a]) if any(label[u] == b for u in nbrs[t])]
            tiles_b = [u for u in sorted(members[b]) if any(label[v] == a for v in nbrs[u])]
            if not tiles_a or not tiles_b:
                continue
            extra_a = _extra_components(members[a], nbrs)
            extra_b = _extra_components(members[b], nbrs) if b >= 0 else 0
            best = None
            for t in tiles_a:
                if b >= 0 and price(b, t) >= FORBIDDEN / 2:  # b may not hold this tile
                    continue
                for u in tiles_b:
                    if price(a, u) >= FORBIDDEN / 2:
                        continue
                    d_cost = price(b, t) + price(a, u) - price(a, t) - price(b, u)  # change in cost
                    if extra_a == 0 and extra_b == 0 and d_cost >= -1e-9:
                        continue  # both groups are whole already, so only a cheaper swap helps
                    after = _extra_components((members[a] - {t}) | {u}, nbrs)
                    if b >= 0:
                        after += _extra_components((members[b] - {u}) | {t}, nbrs)
                    # Rank first by the change in the number of extra pieces, then by cost.
                    key = (after - extra_a - extra_b, d_cost)
                    if (key[0] < 0 or (key[0] == 0 and key[1] < -1e-9)) and (best is None or key < best[0]):
                        best = (key, t, u)
            if best is not None:
                _, t, u = best
                members[a].remove(t)
                members[a].add(u)
                members[b].remove(u)
                members[b].add(t)
                label[t], label[u] = b, a
                improved = True
        if not improved:
            break
    return label


def _extend_chain(
    stray: int,
    groups: list[int],
    tiles: list[int],
    limit: int,
    label: NDArray[np.intp],
    nbrs: list[list[int]],
    price: Callable[[int, int], float],
    out: list[tuple[int, list[int], list[int]]],
) -> None:
    """Collect the chains that start with *groups* and *tiles* and end by taking *stray*.

    ``tiles[i]`` is the tile that ``groups[i]`` takes; the last group takes
    *stray*. A chain ends at the reserve or after *limit* groups.

    Example: the group A has a stray tile S. A chain ``[A, B]`` with tiles
    ``[t1]`` means A takes tile ``t1`` of B (next to A's main piece) and B takes
    S. Net effect: S changes group, and every group keeps its size. The search is
    recursive: it extends the chain by one group at a time, trying each tile
    next to the last group.
    """
    last = groups[-1]
    if len(groups) - 1 == limit or last == RESERVE:
        if last == RESERVE or (any(label[v] == last for v in nbrs[stray]) and price(last, stray) < FORBIDDEN / 2):
            out.append((stray, list(groups), list(tiles)))
        return
    reach = sorted({x for t in np.flatnonzero(label == last).tolist() for x in nbrs[t]})
    for u in reach:
        h = int(label[u])
        if h == UNUSABLE or h in groups or u == stray or u in tiles or price(last, u) >= FORBIDDEN / 2:
            continue
        _extend_chain(stray, [*groups, h], [*tiles, u], limit, label, nbrs, price, out)


def chain_search(
    label: NDArray[np.intp],
    cost: NDArray[np.floating],
    reserve_cost: NDArray[np.floating],
    nbrs: list[list[int]],
    depth: int = 3,
    max_iter: int = 20,
) -> NDArray[np.intp]:
    """Reconnect split groups by shifting tiles along a chain of up to *depth* groups.

    A stray tile of a split group moves to the last group of a chain, each
    group of the chain takes one tile from the next group, and the first
    group takes a tile next to its main piece. A chain is applied when no
    group on it gains a component, the total number of components drops, and
    no group receives a forbidden tile; the cheapest chain of the shortest
    length wins.

    Parameters
    ----------
    label : NDArray[np.intp]
        Group of each lattice tile.
    cost : NDArray[np.floating]
        Group-by-lattice-tile cost, shape ``(G, m)``.
    reserve_cost : NDArray[np.floating]
        Cost of each tile in the reserve, shape ``(m,)``.
    nbrs : list of list of int
        Tile neighbors.
    depth : int
        Maximum number of groups after the split group. Default: 3.
    max_iter : int
        Upper bound on passes over all groups. Default: 20.

    Returns
    -------
    NDArray[np.intp]
        Updated labels.
    """
    label = label.copy()
    n_groups = cost.shape[0]

    def price(g: int, t: int) -> float:
        """Cost of tile *t* held by group *g* (the reserve for a negative *g*)."""
        return float(reserve_cost[t] if g < 0 else cost[g, t])

    def tiles_of(g: int, lab: NDArray[np.intp] | None = None) -> list[int]:
        """Tiles of group *g* in *lab* (the current labels by default)."""
        return np.flatnonzero((label if lab is None else lab) == g).tolist()

    for _ in range(max_iter):
        progress = False
        for a in range(n_groups):
            pieces = components_of(tiles_of(a), nbrs)
            if len(pieces) < 2:  # the group is in one piece
                continue
            pieces.sort(key=len, reverse=True)
            main = set(pieces[0])  # the largest piece is the main body of the group
            strays = [t for piece in pieces[1:] for t in piece]
            # Tiles next to the main piece that belong to other groups: where the group could grow.
            firsts = sorted({u for t in main for u in nbrs[t] if label[u] not in (a, UNUSABLE)})
            found = None
            # Try the shortest chains first; stop at the first length that gives an improvement.
            for limit in range(1, depth + 1):
                candidates: list[tuple[int, list[int], list[int]]] = []

                for s in strays:
                    for t1 in firsts:
                        if price(a, t1) < FORBIDDEN / 2:
                            _extend_chain(s, [a, int(label[t1])], [t1], limit, label, nbrs, price, candidates)
                best = None
                for s, groups, tiles in candidates:
                    # Apply the chain to a copy and count the pieces of every group it touches.
                    new = label.copy()
                    for g, t in zip(groups, tiles, strict=False):
                        new[t] = g
                    new[s] = groups[-1]
                    involved = [g for g in groups if g >= 0]
                    before = [len(components_of(tiles_of(g), nbrs)) for g in involved]
                    after = [len(components_of(tiles_of(g, new), nbrs)) for g in involved]
                    # Keep it only if the total number of pieces falls and no group gains a piece.
                    if sum(after) >= sum(before) or any(x > y for x, y in zip(after, before, strict=True)):
                        continue
                    d_cost = sum(price(g, t) - price(int(label[t]), t) for g, t in zip(groups, tiles, strict=False))
                    d_cost += price(groups[-1], s) - price(a, s)
                    if best is None or (sum(after) - sum(before), d_cost) < best[0]:
                        best = ((sum(after) - sum(before), d_cost), new)
                if best is not None:
                    found = best[1]
                    break
            if found is not None:
                label = found
                progress = True
        if not progress:
            break
    return label


def enclosed_tiles(
    used: NDArray[np.bool_], nbrs: list[list[int]], edge: NDArray[np.bool_] | None = None
) -> NDArray[np.intp]:
    """Unused tiles from which no path over unused tiles leads to the edge of the lattice.

    A tile is on the edge when *edge* says so; without *edge*, when it has fewer neighbors than the most of any tile.

    These are the holes of the map: unused tiles that the used tiles enclose.
    The search starts from the unused tiles on the edge of the lattice and
    floods inward over unused tiles; whatever unused tile is never reached is
    enclosed.
    """
    if edge is None:
        full = max(len(x) for x in nbrs)
        edge = np.array([len(x) < full for x in nbrs])
    open_ = [t for t in range(len(nbrs)) if not used[t] and edge[t]]  # where the flood starts
    seen = np.array(used, dtype=bool)  # used tiles block the flood
    seen[open_] = True
    while open_:
        for u in nbrs[open_.pop()]:
            if not seen[u]:
                seen[u] = True
                open_.append(u)
    return np.flatnonzero(~seen)


def split_groups(label: NDArray[np.intp], n_groups: int, nbrs: list[list[int]]) -> tuple[int, int]:
    """Number of groups in more than one piece, and the tiles outside their largest piece."""
    split = stray = 0
    for g in range(n_groups):
        tiles = np.flatnonzero(label == g).tolist()
        if len(tiles) < 2:
            continue
        sizes = [len(c) for c in components_of(tiles, nbrs)]
        if len(sizes) > 1:
            split += 1
            stray += len(tiles) - max(sizes)
    return split, stray
