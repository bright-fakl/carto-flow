"""Allocation: which lattice tiles the tile layout may use.

The layout is used with exact tile counts (``tile_count``) or tile groups
(``group_by``). Before tiles are given to regions, this step decides which
tiles of the lattice may be used at all. Its output is a set of *usable tiles*
that has the shape of the map: the assignment (``_assignment.py``) then only
chooses among these.

The steps, in order:

1. **Land parts.** The map is split into land parts, such as a mainland and each
   island group (:func:`land_parts`). Each part needs a number of tiles, the
   sum of the tile counts of its regions.
2. **Number of usable tiles.** ``compactness`` sets how many tiles may be used in
   total, from exactly as many as needed to every tile of the lattice
   (:func:`allocation_size`). Spare tiles above the need are shared between the
   parts in proportion to their need.
3. **Silhouette.** For each part, the lattice tiles are ranked from the middle of
   the part outward by the smallest scaled copy of the part's outline that
   contains them (:func:`_silhouette_rank`). The part takes the first tiles of
   its quota in that order, so the chosen tiles form a blob in the shape of the
   part.
4. **Placement of the parts.** With ``components="separate"`` each part is
   centered on its own position. With ``"connected"`` and ``"spaced"`` the parts
   are placed against each other instead (:func:`_attach_anchor`), so that
   spare tiles do not push the parts apart.
5. **Repair.** Each part is made one connected piece (:func:`_connect_patch`),
   and small holes inside the chosen set are closed (:func:`_close_pockets`).

Terms used below: the *lattice adjacency* is a sparse matrix that has a nonzero
entry for each two tiles that share an edge; a tile *chosen* or *used* is one
that the allocation lets the assignment use.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

_N_SCALES = 120  # scales of the outline tried when ranking tiles
_N_LOOSE = 20  # chosen tiles tried per pocket, fewest chosen neighbors first


@dataclass
class Allocation:
    """The tiles the assignment may use.

    Attributes
    ----------
    tiles : NDArray[np.intp]
        Sorted indices of the usable tiles.
    part_of_tile : NDArray[np.intp]
        Land part each lattice tile belongs to, shape ``(m,)``; -1 for tiles
        that are not usable.
    """

    tiles: NDArray[np.intp]
    part_of_tile: NDArray[np.intp]


def allocation_size(n: int, m: int, compactness: float) -> int:
    """Number of usable tiles on the geometric compactness scale.

    ``round(n * (m / n) ** (1 - compactness))``: *n* tiles at compactness 1,
    all *m* at 0, and a constant ratio of usable to needed tiles per step of
    compactness in between.

    Parameters
    ----------
    n : int
        Tiles needed.
    m : int
        Tiles of the lattice in the window.
    compactness : float
        Compactness in [0, 1].

    Returns
    -------
    int
        Number of usable tiles, between *n* and *m*.
    """
    if m <= n:
        return m
    return int(min(m, max(n, round(n * (m / n) ** (1.0 - compactness)))))


def land_parts(geometries: Sequence) -> tuple[list, NDArray[np.intp]]:
    """Land parts of a set of geometries and the part of each geometry.

    A land part is a connected component of the union of the geometries.
    Components joined by one geometry (the islands of a multipart region) form
    one land part.

    Parameters
    ----------
    geometries : sequence of shapely geometries
        Geometries whose union is split.

    Returns
    -------
    parts : list of shapely geometries
        One geometry per land part, largest area first.
    labels : NDArray[np.intp]
        Index into *parts* for each geometry.
    """
    geoms = shapely.make_valid(np.asarray(geometries, dtype=object))
    union = shapely.union_all(geoms).buffer(0)
    pieces = list(getattr(union, "geoms", [union]))  # the connected pieces of the union
    # Union-find: pieces that one geometry intersects are merged into one land part.
    # `parent[i]` points toward the representative piece of the set that holds piece i.
    parent = list(range(len(pieces)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]  # shorten the path for later calls
            a = parent[a]
        return a

    tree = shapely.STRtree(pieces)  # spatial index to find the pieces of each geometry quickly
    for g in geoms:
        hit = sorted(int(j) for j in tree.query(g, predicate="intersects"))
        for j in hit[1:]:
            parent[find(j)] = find(hit[0])
    roots = sorted({find(i) for i in range(len(pieces))})
    merged = [shapely.union_all([pieces[i] for i in range(len(pieces)) if find(i) == r]) for r in roots]
    # Largest first, with rounded keys so that the order is the same on every machine.
    parts = sorted(merged, key=lambda p: (-round(p.area, 6), round(p.centroid.x, 6), round(p.centroid.y, 6)))
    labels = np.empty(len(geoms), dtype=np.intp)
    for i, g in enumerate(geoms):
        labels[i] = int(np.argmin([p.distance(g) for p in parts]))  # the part the geometry lies in
    return parts, labels


def _silhouette_rank(
    centers: NDArray[np.floating], outline: shapely.Geometry, anchor: NDArray[np.floating]
) -> NDArray[np.intp]:
    """Order of *centers* by the smallest scale of *outline* that contains them.

    The outline is scaled about its area centroid, which is placed at *anchor*.
    Ties, and centers outside the outline at every scale, go by distance to
    *anchor*, then by index.

    Picture the outline shrunk to a dot and then slowly grown. A tile center
    that the growing outline covers early lies deep inside the shape; one that it
    covers late lies near the edge. Sorting by that scale puts the tiles in the
    order of their depth in the shape, so taking the first few tiles gives a
    smaller copy of the shape and taking more gives a larger one.

    Instead of growing the outline, the code moves each center toward the outline
    by the inverse factor, which has the same effect: a center at scale ``k``
    is inside the outline scaled by ``k`` exactly when the shifted point is
    inside the unscaled outline.
    """
    c = np.asarray(outline.centroid.coords[0], dtype=float)
    first = np.full(len(centers), np.inf)  # smallest scale that covers each center
    # Scales from large to small, so that the last write for a center is the smallest scale.
    for k in np.geomspace(0.03, 4.0, _N_SCALES)[::-1]:
        q = c + (centers - anchor) / k
        first[shapely.contains_xy(outline, q[:, 0], q[:, 1])] = k
    dist = np.hypot(*(centers - anchor).T)
    # np.lexsort sorts by its last key first: scale, then distance, then index.
    return np.lexsort((np.arange(len(centers)), dist, first)).astype(np.intp)


def _symmetric(adjacency: csr_array) -> csr_array:
    """Adjacency matrix with a 1 wherever either direction has an entry."""
    return csr_array((adjacency.maximum(adjacency.T) != 0).astype(float))


def _attach_anchor(
    anchor: NDArray[np.floating],
    chosen: NDArray[np.bool_],
    centers: NDArray[np.floating],
    step: float,
    quota: int,
    adjacency: csr_array,
    gap: bool,
    sphere: bool = False,
) -> tuple[NDArray[np.floating], int | None, NDArray[np.bool_]]:
    """Anchor, first tile and free tiles that put a part against the chosen block.

    The first tile is the free tile nearest *anchor* among those next to the
    block (two edge steps from it with *gap*, which leaves one tile free); the
    anchor lies one patch radius outside it, away from the block. With *gap*
    the free tiles exclude the one-tile border of the block.

    With ``components="connected"`` or ``"spaced"`` a part is not centered on its
    true position, since spare tiles would then push parts apart. It is instead
    set against the block of tiles already chosen, on the side where the part
    really lies. A *seed* tile on the edge of the block is picked, nearest to the
    true position, and the part grows outward from there: the new anchor lies
    about the radius of a round patch of ``quota`` tiles (``step * sqrt(quota / pi)``)
    beyond the seed, away from the block.

    With *sphere* the centers and the anchor are unit vectors, *step* is an angle in radians, the block lies at its
    mean direction, and the new anchor is reached from the seed along the great circle that leaves the block.
    """
    block = chosen.astype(float)
    # Multiplying the adjacency matrix by 0/1 indicators finds the neighbors of a set of tiles:
    # entry t is positive if some tile of the set is next to t.
    ring1 = (adjacency @ block > 0) & ~chosen  # free tiles next to the block
    if gap:
        ring2 = (adjacency @ ring1.astype(float) > 0) & ~chosen & ~ring1  # one tile further out
        edge, free = np.flatnonzero(ring2), ~chosen & ~ring1
    else:
        edge, free = np.flatnonzero(ring1), ~chosen
    if len(edge) == 0:
        return anchor, None, ~chosen
    if sphere:
        seed = int(edge[np.argmin(np.linalg.norm(centers[edge] - anchor, axis=1))])
        return _beyond(centers[seed], centers[chosen].mean(axis=0), step * np.sqrt(quota / np.pi)), seed, free
    seed = int(edge[np.argmin(np.hypot(*(centers[edge] - anchor).T))])  # edge tile nearest the true position
    direction = centers[seed] - centers[chosen].mean(axis=0)  # from the block outward through the seed
    direction = direction / max(float(np.hypot(*direction)), 1e-12)
    return centers[seed] + direction * step * np.sqrt(quota / np.pi), seed, free


def _beyond(seed: NDArray[np.floating], block: NDArray[np.floating], angle: float) -> NDArray[np.floating]:
    """The unit vector *angle* radians from the unit vector *seed*, along the great circle that leaves *block*.

    *block* is a point in or on the sphere (the mean of unit vectors) that gives the direction: away from it, in the
    tangent plane at *seed*. If it gives none (it lies on the axis of *seed*), the direction is any tangent.
    """
    away = seed - block
    away = away - (away @ seed) * seed
    length = float(np.linalg.norm(away))
    if length < 1e-9:
        away = np.cross(seed, [0.0, 0.0, 1.0] if abs(seed[2]) < 0.9 else [1.0, 0.0, 0.0])
        length = float(np.linalg.norm(away))
    return np.cos(angle) * seed + np.sin(angle) * away / length


def _add_spare(
    chosen: NDArray[np.bool_],
    owner: NDArray[np.intp],
    orders: dict[int, NDArray[np.intp]],
    quota: NDArray[np.intp],
    adjacency: csr_array,
    spaced: bool,
) -> None:
    """Grow the attached land parts to their quotas, in place.

    The part that has the smallest share of its quota takes, among the free
    tiles next to it, the one that comes first in its order, until every part
    has its quota or no tile to grow into. Each part stays in one piece. With
    *spaced* tiles next to another part are left free.

    Taking the part with the smallest share of its quota first makes all parts
    fill at the same rate, so that no part crowds out another. Each part keeps a
    *frontier*: a priority queue (a heap) of the free tiles next to it, ordered by
    their rank in the part's silhouette order. Growing always takes the best
    tile of the frontier, which keeps the part in one piece and in its shape.
    """
    indptr, indices = adjacency.indptr, adjacency.indices  # sparse-matrix rows: neighbors of each tile
    count = np.bincount(owner[owner >= 0], minlength=len(quota))
    rank: dict[int, NDArray[np.intp]] = {}  # rank[j][t]: position of tile t in the order of part j
    frontier: dict[int, list[tuple[int, int]]] = {}  # heap of (rank, tile) for each part

    def push(j: int, tile: int) -> None:
        """Add the free neighbors of *tile* to the frontier of part *j*."""
        for u in indices[indptr[tile] : indptr[tile + 1]].tolist():
            if not chosen[u] and rank[j][u] >= 0:
                heapq.heappush(frontier[j], (int(rank[j][u]), u))

    for j, order in orders.items():
        rank[j] = np.full(len(chosen), -1, dtype=np.intp)
        rank[j][order] = np.arange(len(order))
        frontier[j] = []
        for t in np.flatnonzero(owner == j).tolist():
            push(j, t)
    # Heap of (share of the quota filled, part): the least filled part comes out first.
    growing = [(count[j] / quota[j], j) for j in orders if count[j] < quota[j]]
    heapq.heapify(growing)
    while growing:
        _, j = heapq.heappop(growing)
        while frontier[j]:
            _, t = heapq.heappop(frontier[j])
            if chosen[t]:  # taken since it was queued, by this or another part
                continue
            near = owner[indices[indptr[t] : indptr[t + 1]]]
            if spaced and np.any((near >= 0) & (near != j)):
                continue
            chosen[t], owner[t] = True, j
            count[j] += 1
            push(j, t)
            if count[j] < quota[j]:
                heapq.heappush(growing, (count[j] / quota[j], j))
            break


def _connect_patch(
    chosen: NDArray[np.bool_],
    owner: NDArray[np.intp],
    part: int,
    tiles: NDArray[np.intp],
    order: NDArray[np.intp],
    adjacency: csr_array,
) -> None:
    """Make the tiles of one land part a single piece, in place.

    The tiles of the smaller pieces move to the free tiles next to the largest
    piece that come first in the part's *order*.

    The same number of tiles is kept, so the part still has its quota; stray
    tiles are only relocated next to the main piece.
    """
    if len(tiles) < 2:
        return
    # Label the connected pieces among the part's tiles; `label[i]` is the piece of tiles[i].
    label = connected_components(adjacency[tiles][:, tiles], directed=False)[1]
    if label.max() == 0:  # one piece already
        return
    keep = label == np.argmax(np.bincount(label))  # the largest piece stays
    chosen[tiles[~keep]] = False
    owner[tiles[~keep]] = -1
    rank = np.full(len(chosen), len(chosen) + 1)  # tiles outside the order rank last
    rank[order] = np.arange(len(order))
    block = np.zeros(len(chosen), dtype=bool)
    block[tiles[keep]] = True
    for _ in range(int((~keep).sum())):
        edge = np.flatnonzero((adjacency @ block.astype(float) > 0) & ~chosen)
        if len(edge) == 0:
            break
        t = int(edge[np.argmin(rank[edge])])
        chosen[t] = block[t] = True
        owner[t] = part


def _close_pockets(
    chosen: NDArray[np.bool_],
    owner: NDArray[np.intp],
    movable: NDArray[np.bool_],
    adjacency: csr_array,
) -> None:
    """Swap chosen tiles into pockets while that lowers the number of pockets, in place.

    A pocket is an unchosen tile with more than half of the largest number of
    edge neighbors chosen. Each swap moves a movable chosen tile with few
    chosen neighbors into the pocket with the most; the pocket takes over its
    land part.

    A pocket is a gap in the chosen set, such as a bay, that would leave an unused
    tile inside the map after the assignment. Moving a loosely attached tile
    (one with few chosen neighbors, often at the edge) into the gap trades an
    outside corner for an inside hole. A swap is kept only if it reduces the
    total number of pockets; the search stops when no tried swap does.
    """
    # More than half the neighbors of a tile: 3 of 4 on squares, 4 of 6 on hexagons.
    k_min = int(np.diff(adjacency.indptr).max()) // 2 + 1

    def pockets(c: NDArray[np.bool_]) -> tuple[int, NDArray[np.floating]]:
        """Number of pockets in the chosen set *c* and the chosen neighbors of every tile."""
        count = adjacency @ c.astype(float)
        return int((~c & (count >= k_min)).sum()), count

    n_pockets, count = pockets(chosen)
    for _ in range(int(chosen.sum())):
        if n_pockets == 0:
            break
        pocket = int(np.argmax(np.where(~chosen & (count >= k_min), count, -1)))
        loose_order = np.argsort(np.where(chosen & movable, count, np.inf), kind="stable")[:_N_LOOSE]
        for loose in loose_order.tolist():
            if not (chosen[loose] and movable[loose]):
                continue
            trial = chosen.copy()
            trial[pocket], trial[loose] = True, False
            n_trial, count_trial = pockets(trial)
            if n_trial < n_pockets:
                chosen[:] = trial
                n_pockets, count = n_trial, count_trial
                owner[pocket], owner[loose] = owner[loose], -1
                movable[pocket], movable[loose] = True, False
                break
        else:
            break


def allocate_tiles(
    outlines: Sequence,
    need: NDArray[np.intp],
    centers: NDArray[np.floating],
    adjacency: csr_array,
    size: int,
    components: str,
    rank: Callable[[int, NDArray[np.intp], bool, NDArray[np.floating]], NDArray[np.intp]] | None = None,
    positions: NDArray[np.floating] | None = None,
    sphere: bool = False,
) -> Allocation:
    """Choose *size* tiles by the silhouette of the land parts.

    Each land part is scaled about its area centroid and receives tiles in
    proportion to the number it needs, taken in the order of the smallest scale
    of its outline that contains their centers; the first part receives the
    remainder, and with ``"separate"`` chooses its tiles last. ``components="connected"`` puts the other parts against the
    block of the first part on the side of their real position, ``"spaced"``
    with one free tile between each part and the block. Each part is then made
    one piece and pockets in the result are closed by moving tiles of the first
    part.

    Parameters
    ----------
    outlines : sequence of shapely geometries
        Outline of each land part, the part that needs most tiles first.
    need : NDArray[np.intp]
        Tiles needed in each land part.
    centers : NDArray[np.floating]
        Tile centers, shape ``(m, 2)``.
    adjacency : csr_array
        Tile adjacency (shared edge).
    size : int
        Number of tiles to choose; at least ``need.sum()``.
    components : {"separate", "connected", "spaced"}
        How the land parts are positioned relative to each other.
    rank : callable, optional
        ``rank(part, free, single, anchor)`` returns the positions in *free*, the free tiles, in the order in which
        land part *part* takes them; *single* says that the part needs one tile, and *anchor* is the point at which
        the part is placed (its own position, or the point set against the block with ``"connected"`` and
        ``"spaced"``). The default orders them by the silhouette of the outline in the plane.
    positions : NDArray[np.floating], optional
        Position of each land part in the space of *centers*; the default is the centroid of its outline.
    sphere : bool
        Whether *centers* and *positions* are unit vectors on the sphere and distances angles. The step between
        neighboring tiles is then taken as the angle between their centers.

    Returns
    -------
    Allocation
        The usable tiles and the land part of each.
    """
    m = len(centers)
    n = int(need.sum())
    adj = _symmetric(adjacency)
    # Quota of each part: its need plus its proportional share of the spare tiles. Rounding
    # leaves a few tiles over, which go to the first (largest) part.
    quota = need + ((size - n) * need) // n
    quota[0] += size - int(quota.sum())
    # Distance between neighboring tile centers, from a sample of tiles.
    sample = cdist(centers[: min(m, 50)], centers)
    step = float(np.where(sample > 0, sample, np.inf).min()) if m > 1 else 1.0
    if sphere:
        step = 2.0 * float(np.arcsin(min(step / 2.0, 1.0)))

    chosen = np.zeros(m, dtype=bool)  # whether each tile is usable
    owner = np.full(m, -1, dtype=np.intp)  # land part of each usable tile
    patches: list[tuple[int, NDArray[np.intp], NDArray[np.intp]]] = []  # (part, its tiles, its order)
    # Separate parts are placed at their own position: the smaller parts choose their tiles first, so the first
    # part flows around them and a small part is not pushed away by the tiles of a large neighbor. Attached
    # parts are put against the tiles the earlier parts need, and every part takes its spare tiles afterwards, so
    # the distance between parts does not grow with the number of spare tiles.
    attached = components != "separate"
    first = need if attached else quota
    sequence = range(len(outlines)) if attached else [*range(1, len(outlines)), 0]
    for j in sequence:
        outline = outlines[j]
        anchor = np.asarray(outline.centroid.coords[0] if positions is None else positions[j], dtype=float)
        take = int(first[j])
        free: NDArray[np.bool_] = ~chosen
        seeds: list[int] = []
        if attached and j > 0:
            anchor, seed, free = _attach_anchor(
                anchor, chosen, centers, step, take, adj, components == "spaced", sphere
            )
            if seed is not None:
                chosen[seed], owner[seed], take = True, j, take - 1
                seeds.append(seed)
                free[seed] = False
        free_idx = np.flatnonzero(free)
        if rank is not None:
            order = free_idx[rank(j, free_idx, quota[j] == 1 and not attached, anchor)]
        elif quota[j] == 1 and not attached:
            # A part that needs a single tile is smaller than a tile, so a silhouette scale would
            # say little; it takes the free tile nearest to it instead.
            near = shapely.distance(shapely.points(centers[free_idx]), outline)
            order = free_idx[np.lexsort((np.hypot(*(centers[free_idx] - anchor).T), near))]
        else:
            order = free_idx[_silhouette_rank(centers[free_idx], outline, anchor)]
        chosen[order[:take]] = True  # the first `take` tiles of the order
        owner[order[:take]] = j
        patches.append((j, np.concatenate([seeds, order[:take]]).astype(np.intp), order))
    for j, tiles, order in patches:
        _connect_patch(chosen, owner, j, tiles, order, adj)
    if attached:
        # the silhouette order of each part covers the tiles that were free when it was placed
        orders = {j: order for j, _, order in patches}
        _add_spare(chosen, owner, orders, quota, adj, components == "spaced")
    _close_pockets(chosen, owner, owner == 0, adj)
    return Allocation(tiles=np.flatnonzero(chosen).astype(np.intp), part_of_tile=owner)
