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
2. **Swap search** (:func:`~carto_flow.geo_utils.contiguity.swap_search`). The transport result is the cheapest
   under distance only, so a group can end up in two pieces. Exchanging single
   tiles between neighboring groups reconnects many of them.
3. **Chain search** (:func:`~carto_flow.geo_utils.contiguity.chain_search`). Some stray tiles cannot be fixed by a
   single swap. A chain shifts one tile each along a sequence of up to three
   groups, ending with the stray tile.

In this module a *label* array has one entry per lattice tile: the number of
the group that holds the tile, ``RESERVE`` (usable but unused) or ``UNUSABLE``
(not allowed by the allocation). *nbrs* is the list of neighbor tiles of every
tile.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_array
from scipy.spatial import cKDTree

from carto_flow.geo_utils.contiguity import (
    FORBIDDEN,
    RESERVE,
    UNUSABLE,
    repair_split_groups,
    split_groups,
)

from ._lattice import Lattice


def tile_step(centers: NDArray[np.floating]) -> float:
    """Median distance between neighboring tile centers."""
    d, _ = cKDTree(centers).query(centers, k=2)
    return float(np.median(d[:, 1]))


def neighbor_lists(adjacency: csr_array) -> list[list[int]]:
    """Neighbors of each tile as lists."""
    adj = adjacency.tocsr()
    return [adj.indices[adj.indptr[t] : adj.indptr[t + 1]].tolist() for t in range(adj.shape[0])]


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
    label, reserve_cost = transport_labels(cost, capacity, allowed, lattice, step, neighbor_iterations=3)
    return repair_split_groups(label, cost, reserve_cost, lattice.nbrs)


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
