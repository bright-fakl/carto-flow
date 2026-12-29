"""Repair of assignments of items to places: keeping groups in one piece, and input neighbors next to each other.

An assignment says which item (a region, or the group it belongs to) holds which place (a tile or a Voronoi cell).
The repairs exchange items between places and leave the places as they are.

In the group repair a *label* array has one entry per place: the number of the group that holds it, ``RESERVE`` (usable
but unused) or ``UNUSABLE`` (not allowed). *nbrs* is the list of neighbor places of every place; the docstrings call
the places tiles.
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, NoReturn

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

__all__ = ["repair_adjacency", "repair_compactness", "repair_contiguity"]

#: Cost of a tile that a group may not use (a tile of another land part).
FORBIDDEN = 1.0e6

#: Label of an allowed tile that no group uses, in a label array over the lattice.
RESERVE = -1
#: Label of a tile that is not allowed.
UNUSABLE = -2


#: Rounds of swap and chain search that repair split groups, while a round still lowers their number.
REPAIR_ROUNDS = 5
#: Groups in a chain move.
CHAIN_DEPTH = 4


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
    near: set[int],
    groups: list[int],
    tiles: list[int],
    change: tuple[int, int],
    limit: int,
    label: list[int],
    nbrs: list[list[int]],
    price: Callable[[int, int], float],
    step: Callable[[int, int, int], tuple[int, int]],
    reach: Callable[[int], list[int]],
    out: list[tuple[tuple[int, int], int, list[int], list[int]]],
) -> None:
    """Collect the chains that start with *groups* and *tiles* and end by taking *stray*.

    ``tiles[i]`` is the tile that ``groups[i]`` takes; the last group takes
    *stray*. A chain ends at the reserve or after *limit* groups. *change* is
    the change in the number of pieces, and in the number of tiles outside the
    largest pieces, of the groups before the last one, and ``step(g, out, into)``
    that of a group that gives up *out* and takes *into*.
    A chain is dropped as soon as one of its groups would gain a piece. *near*
    holds the groups next to *stray*.

    Example: the group A has a stray tile S. A chain ``[A, B]`` with tiles
    ``[t1]`` means A takes tile ``t1`` of B (next to A's main piece) and B takes
    S. Net effect: S changes group, and every group keeps its size. The search is
    recursive: it extends the chain by one group at a time, trying each tile
    next to the last group.
    """
    last = groups[-1]
    if len(groups) - 1 == limit or last == RESERVE:
        if last == RESERVE:
            out.append((change, stray, list(groups), list(tiles)))
        elif last in near and price(last, stray) < FORBIDDEN / 2:
            own = step(last, tiles[-1], stray)
            if own[0] <= 0:
                out.append(((change[0] + own[0], change[1] + own[1]), stray, list(groups), list(tiles)))
        return
    for u in reach(last):
        h = label[u]
        if h == UNUSABLE or h in groups or u == stray or u in tiles or price(last, u) >= FORBIDDEN / 2:
            continue
        if len(groups) == limit and h != RESERVE and h not in near:  # the chain ends at h, away from the stray tile
            continue
        own = step(last, tiles[-1], u)  # the last group gives up the tile it was entered by and takes u
        if own[0] <= 0:
            total = (change[0] + own[0], change[1] + own[1])
            _extend_chain(stray, near, [*groups, h], [*tiles, u], total, limit, label, nbrs, price, step, reach, out)


def chain_search(
    label: NDArray[np.intp],
    cost: NDArray[np.floating],
    reserve_cost: NDArray[np.floating],
    nbrs: list[list[int]],
    depth: int = 3,
    max_iter: int = 20,
    move_pieces: bool = False,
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
    move_pieces : bool
        When no chain lowers the number of components, also apply one that
        lowers the number of tiles outside the largest pieces, which moves a
        stray piece of several tiles tile by tile. Default: False.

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

    held: list[int] = label.tolist()  # the labels as a list, faster to read one by one
    members: dict[int, set[int]] = defaultdict(set)
    for t, g in enumerate(held):
        members[g].add(t)
    # Kept until the labels change: the pieces of the groups, the effect of one group giving up a tile and taking
    # another, and the tiles next to each group.
    sizes: dict[int, tuple[int, int]] = {}
    steps: dict[tuple[int, int, int], tuple[int, int]] = {}
    borders: dict[int, list[int]] = {}

    def measure(tiles: list[int]) -> tuple[int, int]:
        """Number of pieces of *tiles*, and with *move_pieces* the tiles outside the largest one."""
        pieces = [len(c) for c in components_of(tiles, nbrs)]
        return len(pieces), len(tiles) - max(pieces, default=0) if move_pieces else 0

    def size(g: int) -> tuple[int, int]:
        if g not in sizes:
            sizes[g] = measure(list(members[g]))
        return sizes[g]

    def step(g: int, out: int, into: int) -> tuple[int, int]:
        """Change of the two numbers of group *g* when it gives up tile *out* and takes tile *into*."""
        key = (g, out, into)
        if key not in steps:
            new, old = measure([*(members[g] - {out}), into]), size(g)
            steps[key] = new[0] - old[0], new[1] - old[1]
        return steps[key]

    def reach(g: int) -> list[int]:
        if g not in borders:
            borders[g] = sorted({x for t in members[g] for x in nbrs[t]})
        return borders[g]

    for _ in range(max_iter):
        progress = False
        for a in range(n_groups):
            pieces = components_of(sorted(members[a]), nbrs)
            if len(pieces) < 2:  # the group is in one piece
                continue
            pieces.sort(key=len, reverse=True)
            main = set(pieces[0])  # the largest piece is the main body of the group
            strays = [t for piece in pieces[1:] for t in piece]
            # Tiles next to the main piece that belong to other groups: where the group could grow.
            firsts = sorted({u for t in main for u in nbrs[t] if held[u] not in (a, UNUSABLE)})
            starts = [(s, t1, step(a, s, t1)) for s in strays for t1 in firsts if price(a, t1) < FORBIDDEN / 2]
            found = shift = None
            # Try the shortest chains first; stop at the first length that lowers the number of pieces.
            for limit in range(1, depth + 1):
                candidates: list[tuple[tuple[int, int], int, list[int], list[int]]] = []

                for s, t1, own in starts:
                    if own[0] <= 0:
                        near = {held[v] for v in nbrs[s]}
                        _extend_chain(
                            s, near, [a, held[t1]], [t1], own, limit, held, nbrs, price, step, reach, candidates
                        )
                best = None
                for change, s, groups, tiles in candidates:
                    # no group gains a piece; the pieces, or else the stray tiles, have to become fewer
                    if change >= (0, 0):
                        continue
                    d_cost = sum(price(g, t) - price(held[t], t) for g, t in zip(groups, tiles, strict=False))
                    d_cost += price(groups[-1], s) - price(a, s)
                    if best is None or (change, d_cost) < best[0]:
                        best = ((change, d_cost), s, groups, tiles)
                if best is not None:
                    if best[0][0][0] < 0:
                        found = best[1:]
                        break
                    shift = shift or best[1:]
            found = found or shift
            if found is not None:
                s, groups, tiles = found
                # every group takes a tile from the next one, and the last takes the stray tile from the split group
                members[a].discard(s)
                for g, t in zip(groups[1:], tiles, strict=True):
                    members[g].discard(t)
                for g, t in zip(groups, [*tiles, s], strict=True):
                    members[g].add(t)
                    held[t] = g
                sizes.clear()
                steps.clear()
                borders.clear()
                progress = True
        if not progress:
            break
    return np.array(held, dtype=np.intp)


def repair_split_groups(
    label: NDArray[np.intp],
    cost: NDArray[np.floating],
    reserve_cost: NDArray[np.floating],
    nbrs: list[list[int]],
    move_pieces: bool = False,
) -> NDArray[np.intp]:
    """Repeat swaps and chain moves while a round still reduces the number of split groups.

    The arguments are those of :func:`swap_search` and *move_pieces* of :func:`chain_search`, with which a round also
    counts when it lowers the number of tiles outside the largest pieces; the result is the new label array.
    """
    n_groups = cost.shape[0]

    def unjoined(label: NDArray[np.intp]) -> tuple[tuple[int, int], int]:
        stray = 0
        if move_pieces:
            for g in range(n_groups):
                pieces = [len(c) for c in components_of(np.flatnonzero(label == g).tolist(), nbrs)]
                stray += sum(pieces) - max(pieces, default=0)
        return split_groups(label, n_groups, nbrs), stray

    for _ in range(REPAIR_ROUNDS):
        before = unjoined(label)
        label = swap_search(label, cost, reserve_cost, nbrs)
        label = chain_search(label, cost, reserve_cost, nbrs, depth=CHAIN_DEPTH, move_pieces=move_pieces)
        if unjoined(label) >= before:
            break
    return label


def cell_neighbors(cells: Sequence, min_shared_length: float | None = None) -> list[list[int]]:
    """Neighbors of each polygon: those whose borders run alongside it for at least *min_shared_length*."""
    from .adjacency import contact_tolerance, find_bordering_pairs

    cells = list(cells)
    tolerance = contact_tolerance(cells)
    nbrs: list[list[int]] = [[] for _ in cells]
    for i, j, _ in find_bordering_pairs(cells, buffer=tolerance, min_length=max(tolerance, min_shared_length or 0.0)):
        nbrs[i].append(j)
        nbrs[j].append(i)
    return [sorted(x) for x in nbrs]


def group_codes(groups: Sequence) -> tuple[list, NDArray[np.intp]]:
    """The group values in order of first appearance, and the number of the group of each item."""
    number: dict = {}
    codes = np.array([number.setdefault(g, len(number)) for g in groups], dtype=np.intp)
    return list(number), codes


def group_pieces(codes: NDArray[np.intp], nbrs: list[list[int]]) -> list[list[list[int]]]:
    """Connected pieces of each group, the largest first."""
    if len(codes) == 0:
        return []
    return [
        sorted(components_of(np.flatnonzero(codes == g).tolist(), nbrs), key=len, reverse=True)
        for g in range(int(codes.max()) + 1)
    ]


def split_further(pieces: list[list[int]], input_pieces: list[list[int]]) -> bool:
    """Whether a group is split more than its input, both as pieces with the largest first.

    It is when it has more pieces than the input, or when one of its pieces beside the largest holds more places than
    the input piece of the same rank holds items.
    """
    if len(pieces) > len(input_pieces):
        return True
    return any(len(have) > len(had) for have, had in zip(pieces[1:], input_pieces[1:], strict=False))


def _stays_whole(before: set[int], after: set[int], nbrs: list[list[int]]) -> bool:
    """Whether the places *after* form no more pieces than *before*, with no more places outside the largest one."""
    old, new = ([len(c) for c in components_of(list(places), nbrs)] for places in (before, after))
    return len(new) <= len(old) and sum(new) - max(new, default=0) <= sum(old) - max(old, default=0)


def swap_keeps_groups(a: int, b: int, label: NDArray[np.intp], nbrs: list[list[int]]) -> bool:
    """Whether exchanging the labels of the places *a* and *b* splits no group further.

    No group may end up in more pieces, or with more places outside its largest piece.
    """
    if label[a] == label[b]:
        return True
    for out, into in ((a, b), (b, a)):
        places = set(np.flatnonzero(label == label[out]).tolist())
        if not _stays_whole(places, places - {out} | {into}, nbrs):
            return False
    return True


def repair_contiguity(
    cells: Sequence,
    groups: Sequence,
    *,
    geometries: Sequence | None = None,
    min_shared_length: float | None = None,
    **removed: NoReturn,
) -> tuple[NDArray[np.intp], list[tuple[Any, list[int]]]]:
    """Exchange the cells of items so that each group's cells form one connected piece.

    Pairs of neighboring groups swap cells, then stray cells move along chains of up to three other groups. Every
    group keeps its number of cells, and the items of a group whose cells change are matched to its cells by where
    they lie relative to each other. The sizes of the cells are not taken into account.

    Parameters
    ----------
    cells : sequence of shapely geometries
        One cell per item: item *i* holds ``cells[i]``.
    groups : sequence
        Group of each item.
    geometries : sequence of shapely geometries or None
        Input geometry of each item. Their centroids say where each group and item belongs, and a group whose
        geometries are in several pieces may stay as split as they are (see :func:`split_further`). ``None``: the
        cells say where the items belong, and every group is to be in one piece.
    min_shared_length : float or None
        Shortest shared border for two cells to be neighbors.

    Returns
    -------
    slot_of : np.ndarray of int, shape (n,)
        Item *i* gets ``cells[slot_of[i]]``. The identity if no group is split further than its input.
    remaining : list of (group, list of int)
        The cells outside the largest piece of each group that is still split further, one entry per piece.
    """
    if removed:
        raise TypeError(
            f"repair_contiguity() no longer takes {', '.join(removed)} (removed in carto-flow 3.0.0); pass the cells "
            "and groups, and geometries for the input regions."
        )
    n = len(groups)
    slot_of = np.arange(n, dtype=np.intp)
    if n == 0:
        return slot_of, []
    cells = list(cells)
    nbrs = cell_neighbors(cells, min_shared_length)
    names, codes = group_codes(groups)
    xy = shapely.get_coordinates(shapely.centroid(np.array(cells, dtype=object)))
    if geometries is None:
        home, input_pieces = xy, [[np.flatnonzero(codes == g).tolist()] for g in range(len(names))]
    else:
        home = shapely.get_coordinates(shapely.centroid(np.array(list(geometries), dtype=object)))
        input_pieces = group_pieces(codes, cell_neighbors(geometries, min_shared_length))

    def too_split(label: NDArray[np.intp]) -> list[tuple[int, list[list[int]]]]:
        return [(g, p) for g, p in enumerate(group_pieces(label, nbrs)) if split_further(p, input_pieces[g])]

    label = codes
    if too_split(codes):
        centers = np.array([home[codes == g].mean(axis=0) for g in range(len(names))])
        cost = ((centers[:, None, :] - xy[None]) ** 2).sum(-1) / (np.ptp(xy, axis=0) ** 2).sum()
        label = repair_split_groups(codes, cost, np.zeros(n), nbrs, move_pieces=True)
        for g in range(len(names)):
            members = np.flatnonzero(codes == g)
            places = np.flatnonzero(label == g)
            if not np.array_equal(members, places):
                slot_of[match_members(members, np.ones(n, dtype=np.intp), home[members], xy[places])] = places
    return slot_of, [(names[g], sorted(piece)) for g, pieces in too_split(label) for piece in pieces[1:]]


def repair_adjacency(
    cells: list,
    adj_pairs: list[tuple[int, int]],
    *,
    max_passes: int = 3,
    groups: list | None = None,
    min_shared_length: float | None = None,
) -> np.ndarray:
    """Permute slots so that input-adjacent geometry pairs share an edge.

    Parameters
    ----------
    cells : list
        Shapely geometry objects — one per slot.
    adj_pairs : list of (i, j)
        Pairs of district indices that are adjacent in the input geometries.
    max_passes : int
        Maximum repair passes.
    groups : list or None
        Group of each district. A swap is made only if it leaves no group in more pieces.
    min_shared_length : float or None
        Minimum shared border length for adjacency.

    Returns
    -------
    slot_of : np.ndarray[int], shape (n,)
        Permutation array. Identity if no improvement was found.
    """
    n = len(cells)
    slot_of = np.arange(n, dtype=np.intp)
    dist_at = list(range(n))

    if not adj_pairs:
        return slot_of

    nbrs = cell_neighbors(cells, min_shared_length)
    voronoi_adj = [set(x) for x in nbrs]
    # group of the district in each slot
    label = None if groups is None else group_codes(groups)[1]

    def _v_adj(s1: int, s2: int) -> bool:
        return s2 in voronoi_adj[s1]

    district_pairs: defaultdict[int, list[int]] = defaultdict(list)
    for k, (i, j) in enumerate(adj_pairs):
        district_pairs[i].append(k)
        district_pairs[j].append(k)

    def _net_gain_swap(a: int, b: int) -> int:
        sa, sb = slot_of[a], slot_of[b]
        gain = 0
        seen: set[int] = set()
        for d in (a, b):
            for k in district_pairs[d]:
                if k in seen:
                    continue
                seen.add(k)
                pi, pj = adj_pairs[k]
                si, sj = slot_of[pi], slot_of[pj]
                new_si = sb if pi == a else (sa if pi == b else si)
                new_sj = sb if pj == a else (sa if pj == b else sj)
                before = _v_adj(si, sj)
                after = _v_adj(new_si, new_sj)
                gain += int(after) - int(before)
        return gain

    def _do_swap(a: int, b: int) -> None:
        sa, sb = slot_of[a], slot_of[b]
        slot_of[a], slot_of[b] = sb, sa
        dist_at[sa], dist_at[sb] = b, a
        if label is not None:
            label[sa], label[sb] = label[sb], label[sa]

    for _ in range(max_passes):
        violated_districts: set[int] = set()
        for i, j in adj_pairs:
            if not _v_adj(slot_of[i], slot_of[j]):
                violated_districts.add(i)
                violated_districts.add(j)
        if not violated_districts:
            break

        # For each violated district d, compute which slots would satisfy at least
        # one of its required adjacency pairs — i.e. slots neighboring the current
        # slot of each required partner.  The districts currently at those slots are
        # the only candidates that can produce a positive net gain for d, so we
        # restrict the inner loop to this small set (typically ≤30) instead of all n.
        desirable_candidates: dict[int, set[int]] = {}
        for d in violated_districts:
            cands: set[int] = set()
            for k in district_pairs[d]:
                pi, pj = adj_pairs[k]
                partner = pj if pi == d else pi
                for nb_slot in nbrs[slot_of[partner]]:
                    if nb_slot != slot_of[d]:
                        cands.add(dist_at[nb_slot])
            desirable_candidates[d] = cands - {d}

        locked: set[int] = set()
        improved = False
        for d in list(violated_districts):
            if d in locked:
                continue
            best_gain, best_b = 0, -1
            # First try the small set of geometrically useful candidates.
            # Fall back to all violated districts only if nothing is found.
            for b in desirable_candidates.get(d, ()):
                if b in locked:
                    continue
                gain = _net_gain_swap(d, b)
                if gain > best_gain:
                    if label is not None and not swap_keeps_groups(slot_of[d], slot_of[b], label, nbrs):
                        continue
                    best_gain, best_b = gain, b
            if best_gain <= 0:
                # A swap with any other district gains only if that one moves next to a partner of its own.
                gaining = {
                    i + j - dist_at[s]
                    for s in nbrs[slot_of[d]]
                    for i, j in (adj_pairs[k] for k in district_pairs[dist_at[s]])
                }
                for b in violated_districts:
                    if b == d or b not in gaining or b in locked or b in desirable_candidates.get(d, ()):
                        continue
                    gain = _net_gain_swap(d, b)
                    if gain > best_gain:
                        if label is not None and not swap_keeps_groups(slot_of[d], slot_of[b], label, nbrs):
                            continue
                        best_gain, best_b = gain, b
            if best_b >= 0:
                _do_swap(d, best_b)
                locked.add(d)
                locked.add(best_b)
                improved = True
        if not improved:
            break

    return slot_of


def _short_paths(start: int, nbrs: list[list[int]], blocked: set[int]) -> Iterator[list[int]]:
    """The first 20 paths of three to five places from *start* that avoid *blocked*, the shortest first."""
    heap: list[tuple[int, tuple[int, ...]]] = [(1, (start,))]
    found = 0
    while heap and found < 20:
        length, path = heapq.heappop(heap)
        if length >= 3:
            yield list(path)
            found += 1
        if length < 5:
            for v in nbrs[path[-1]]:
                if v not in path and v not in blocked:
                    heapq.heappush(heap, (length + 1, (*path, v)))


def repair_compactness(
    cells: list,
    groups: list,
    *,
    max_passes: int = 10,
    min_shared_length: float | None = None,
) -> np.ndarray:
    """Permute slots to make the region of each group more compact, without splitting any group.

    Neighboring cells of two groups are exchanged, and an outlying cell of a group moves inward along a short cycle of
    cells. An exchange is made when it lowers the spread of the groups it touches (area-weighted squared distance to
    the group centroid) relative to the length of the borders inside them, and leaves none of these groups in more
    pieces or with more cells outside its largest piece.

    Parameters
    ----------
    cells : list
        Shapely geometry objects, district-indexed (``cells[d]`` is the cell of district *d*).
    groups : list
        Group of each district.
    max_passes : int
        Maximum improvement passes. Default: 10.
    min_shared_length : float or None
        Shortest shared border for two cells to be neighbors.

    Returns
    -------
    slot_of : np.ndarray[int], shape (n,)
        District *d* gets ``cells[slot_of[d]]``. The identity if no exchange was made.
    """
    from .adjacency import contact_tolerance, find_bordering_pairs

    cells = list(cells)
    n = len(cells)
    slot_of = np.arange(n, dtype=np.intp)
    if n == 0:
        return slot_of
    dist_at = list(range(n))

    tolerance = contact_tolerance(cells)
    nbrs: list[list[int]] = [[] for _ in range(n)]
    border: dict[tuple[int, int], float] = {}
    for i, j, length in find_bordering_pairs(
        cells, buffer=tolerance, min_length=max(tolerance, min_shared_length or 0.0)
    ):
        nbrs[i].append(j)
        nbrs[j].append(i)
        border[i, j] = border[j, i] = length
    nbrs = [sorted(x) for x in nbrs]

    names, codes = group_codes(groups)
    held = codes.tolist()  # group of the district in each slot
    members: list[set[int]] = [set(np.flatnonzero(codes == g).tolist()) for g in range(len(names))]
    xy = np.array([[c.centroid.x, c.centroid.y] for c in cells])
    area = np.array([c.area for c in cells], dtype=np.float64)

    def shared(g: int, slots: set[int], at: Iterable[int]) -> float:
        """Length of the borders between *slots* that touch one of the slots *at*."""
        return sum(border[a, b] for a in at for b in nbrs[a] if b in slots and (b not in at or b > a))

    def spread(slots: set[int], center: NDArray[np.floating]) -> float:
        at = list(slots)
        return float(np.average(((xy[at] - center) ** 2).sum(axis=1), weights=area[at]))

    totals: dict[int, float] = {}  # border length inside each group, kept until the group changes

    def total(g: int) -> float:
        if g not in totals:
            totals[g] = shared(g, members[g], members[g])
        return totals[g]

    def apply(path: Sequence[int]) -> None:
        """Move the district of each slot of *path* one slot back, and the first one to the last slot."""
        moving = [dist_at[s] for s in path]
        for s, d in zip(path, [*moving[1:], moving[0]], strict=True):
            members[held[s]].discard(s)
            totals.pop(held[s], None)
            dist_at[s], slot_of[d] = d, s
        for s in path:
            held[s] = int(codes[dist_at[s]])
            members[held[s]].add(s)
            totals.pop(held[s], None)

    for _ in range(max_passes):
        centers = [np.average(xy[list(m)], axis=0, weights=area[list(m)]) for m in members]
        spreads: dict[int, float] = {g: spread(members[g], centers[g]) for g in range(len(names))}
        locked: set[int] = set()
        improved = False

        # exchange neighboring cells of two groups
        for s1 in range(n):
            if s1 in locked:
                continue
            for s2 in nbrs[s1]:
                g1, g2 = held[s1], held[s2]
                if s2 <= s1 or s2 in locked or g1 == g2:
                    continue
                gain_spread = 2.0 * float(np.dot(xy[s2] - xy[s1], centers[g2] - centers[g1]))
                i0 = spreads[g1] + spreads[g2]
                if i0 == 0.0:
                    continue
                new1, new2 = members[g1] - {s1} | {s2}, members[g2] - {s2} | {s1}
                gain_border = (
                    shared(g1, new1, [s2])
                    - shared(g1, members[g1], [s1])
                    + shared(g2, new2, [s1])
                    - shared(g2, members[g2], [s2])
                )
                s0 = total(g1) + total(g2)
                if gain_spread / i0 - (gain_border / s0 if s0 > 0.0 else 0.0) >= 0.0:
                    continue
                if not (_stays_whole(members[g1], new1, nbrs) and _stays_whole(members[g2], new2, nbrs)):
                    continue
                apply([s1, s2])
                spreads[g1], spreads[g2] = spread(members[g1], centers[g1]), spread(members[g2], centers[g2])
                locked.update((s1, s2))
                improved = True
                break

        # move the cell that lies farthest out in each group inward
        for g0 in range(len(names)):
            if len(members[g0]) < 2:
                continue
            reach = {s: float(area[s] * ((xy[s] - centers[g0]) ** 2).sum()) for s in members[g0] - locked}
            if not reach:
                continue
            start = max(sorted(reach), key=reach.__getitem__)
            for path in _short_paths(start, nbrs, locked):
                cycle = path[:-1]
                end = cycle[-1]
                if (
                    any(held[s] == g0 for s in cycle[1:])
                    or area[end] * ((xy[end] - centers[g0]) ** 2).sum() >= reach[start]
                ):
                    continue
                new = {held[s]: set(members[held[s]]) for s in cycle}
                for s in cycle:
                    new[held[s]].discard(s)
                for s, source in zip(cycle, [*cycle[1:], cycle[0]], strict=True):
                    new[held[source]].add(s)
                before = sum(spread(members[g], centers[g]) for g in new)
                s0 = sum(total(g) for g in new)
                if before == 0.0:
                    continue
                gain_spread = sum(spread(m, centers[g]) for g, m in new.items()) - before
                gain_border = sum(shared(g, m, m) for g, m in new.items()) - s0
                if gain_spread / before - (gain_border / s0 if s0 > 0.0 else 0.0) >= 0.0:
                    continue
                if not all(_stays_whole(members[g], m, nbrs) for g, m in new.items()):
                    continue
                apply(cycle)
                for g in new:
                    spreads[g] = spread(members[g], centers[g])
                locked.update(cycle)
                improved = True
                break

        if not improved:
            break

    return slot_of


def __getattr__(name: str) -> NoReturn:
    if name == "repair_group_assignment":
        raise AttributeError(
            f"{name} was removed in carto-flow 3.0.0; use repair_contiguity (keeps each group in one piece), followed "
            "by repair_adjacency if wanted."
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
