"""Topology repair of Voronoi cartograms: groups in one piece, neighbors and directions of the input."""

from __future__ import annotations

import warnings
from collections import defaultdict
from typing import Any, NoReturn

import geopandas as gpd
import numpy as np

from ..geo_utils.contiguity import cell_neighbors, group_codes, swap_keeps_groups
from ..geo_utils.contiguity import repair_adjacency as _repair_adjacency
from ..geo_utils.contiguity import repair_compactness as _repair_compactness
from ..geo_utils.contiguity import repair_contiguity as _repair_contiguity

__all__ = ["make_groups_contiguous"]

# _repair_topology is intentionally private (leading underscore) but imported by api.py and result.py.


def _repair_orientation(
    cells: list,
    geom_positions: np.ndarray,
    adj_pairs: list[tuple[int, int]],
    slot_of: np.ndarray,
    *,
    max_passes: int = 3,
    groups: list | None = None,
    min_shared_length: float | None = None,
) -> np.ndarray:
    """Permute slots to align output cell directions with input geometry directions.

    For each pair in *adj_pairs* that is currently Voronoi-adjacent, computes the
    cosine similarity between the input direction vector (geom j - geom i) and the
    output direction vector (cell[slot_of[j]].centroid - cell[slot_of[i]].centroid).
    Swaps are applied only when (1) the net adjacency count does not decrease and
    (2) the total orientation score (sum of cosines for adjacent pairs) strictly
    improves.

    Parameters
    ----------
    cells : list
        Shapely geometry objects — the Voronoi cells, one per slot.
    geom_positions : np.ndarray, shape (G, 2)
        Input geometry centroids (x, y), district-indexed.
    adj_pairs : list of (i, j)
        Pairs of district indices adjacent in the input geometries.
    slot_of : np.ndarray[int], shape (G,)
        Current permutation array (district → slot), typically from
        ``_repair_adjacency()``.  Modified in-place and returned.
    groups : list or None
        Group of each district.  A swap is made only if it leaves no group in more pieces.
    max_passes : int
        Maximum repair passes.

    Returns
    -------
    slot_of : np.ndarray[int], shape (G,)
        Updated permutation array.
    """
    n = len(cells)
    if not adj_pairs:
        return slot_of

    nbrs = cell_neighbors(cells, min_shared_length)
    voronoi_adj = [set(x) for x in nbrs]
    # group of the district in each slot
    label = None
    if groups is not None:
        label = np.empty(n, dtype=np.intp)
        label[slot_of] = group_codes(groups)[1]

    def _v_adj(s1: int, s2: int) -> bool:
        return s2 in voronoi_adj[s1]

    # Precompute cell centroids (slot-indexed) and input direction vectors
    cell_xy = np.array([[c.centroid.x, c.centroid.y] for c in cells])
    adj_i = np.array([i for i, j in adj_pairs], dtype=np.intp)
    adj_j = np.array([j for i, j in adj_pairs], dtype=np.intp)
    d_in = geom_positions[adj_j] - geom_positions[adj_i]  # fixed

    # adj_pair index lists per district
    district_pairs: defaultdict[int, list[int]] = defaultdict(list)
    for k, (i, j) in enumerate(adj_pairs):
        district_pairs[i].append(k)
        district_pairs[j].append(k)

    def _cosine(s_i: int, s_j: int, k: int) -> float:
        d_out = cell_xy[s_j] - cell_xy[s_i]
        n_in = float(np.linalg.norm(d_in[k]))
        n_out = float(np.linalg.norm(d_out))
        if n_in < 1e-10 or n_out < 1e-10:
            return 1.0  # degenerate → treat as satisfied
        return float(np.dot(d_in[k], d_out) / (n_in * n_out))

    def _delta_swap(a: int, b: int):
        """Return (adjacency_net_gain, orientation_delta) for swapping a and b."""
        sa, sb = slot_of[a], slot_of[b]
        adj_gain = 0
        ori_delta = 0.0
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
                was_adj = _v_adj(si, sj)
                now_adj = _v_adj(new_si, new_sj)
                adj_gain += int(now_adj) - int(was_adj)
                if was_adj:
                    ori_delta -= _cosine(si, sj, k)
                if now_adj:
                    ori_delta += _cosine(new_si, new_sj, k)
        return adj_gain, ori_delta

    district_at = [0] * n  # inverse of slot_of
    for d, slot in enumerate(slot_of):
        district_at[slot] = d
    partners = [{i + j - d for i, j in (adj_pairs[k] for k in district_pairs[d])} for d in range(n)]

    def _candidates(a: int) -> list[int]:
        """Districts whose swap with *a* can improve the directions without losing a touching pair.

        Such a swap leaves at least one input pair of the two districts touching: a partner of *a* touches the slot
        of the other district, or a partner of the other touches the slot of *a*, or the two are partners.
        """
        found = set(partners[a])
        for p in partners[a]:
            found.update(district_at[s] for s in nbrs[slot_of[p]])
        for s in nbrs[slot_of[a]]:
            found.update(partners[district_at[s]])
        found.discard(a)
        return sorted(found)

    def _do_swap(a: int, b: int) -> None:
        sa, sb = slot_of[a], slot_of[b]
        slot_of[a], slot_of[b] = sb, sa
        district_at[sa], district_at[sb] = b, a
        if label is not None:
            label[sa], label[sb] = label[sb], label[sa]

    for _ in range(max_passes):
        # Find pairs with negative cosine that are currently adjacent
        violated: set[int] = set()
        for k, (pi, pj) in enumerate(adj_pairs):
            si, sj = slot_of[pi], slot_of[pj]
            if _v_adj(si, sj) and _cosine(si, sj, k) <= 0:
                violated.add(pi)
                violated.add(pj)
        if not violated:
            break

        locked: set[int] = set()
        improved = False
        for d in list(violated):
            if d in locked:
                continue
            best_ori, best_b = 0.0, -1
            for b in _candidates(d):
                if b in locked:
                    continue
                adj_gain, ori_delta = _delta_swap(d, b)
                if adj_gain >= 0 and ori_delta > best_ori:
                    if label is not None and not swap_keeps_groups(slot_of[d], slot_of[b], label, nbrs):
                        continue
                    best_ori, best_b = ori_delta, b
            if best_b >= 0:
                _do_swap(d, best_b)
                locked.add(d)
                locked.add(best_b)
                improved = True
        if not improved:
            break

    return slot_of


def make_groups_contiguous(
    gdf: gpd.GeoDataFrame,
    group_by: str,
    **removed: NoReturn,
) -> tuple[gpd.GeoDataFrame, list[tuple[Any, list[int]]]]:
    """Exchange the cells of *gdf* between rows so that each group forms one connected region.

    Pairs of neighboring groups swap cells, then stray cells move along chains of up to three other groups. Every
    group keeps its number of cells; no cell changes its shape. The sizes of the cells are not taken into account, so
    cells sized by a value end up with rows of other values.

    Parameters
    ----------
    gdf : GeoDataFrame
        GeoDataFrame whose ``geometry`` column contains the Voronoi cells (one
        cell per row).  All other columns are carried along unchanged.
    group_by : str
        Column in *gdf* that identifies which group each row belongs to.

    Returns
    -------
    GeoDataFrame
        Copy of *gdf* with only the geometry column permuted.  Row *i* of the
        result keeps all original attribute values but is assigned the Voronoi
        cell geometry that was determined to belong to it.
    list[tuple[Any, list[int]]]
        One entry per remaining satellite component: ``(group_id, row_indices)``
        where *group_id* is the value from the *group_by* column and *row_indices*
        is the sorted list of positions of the cells of that satellite in *gdf*.
        The main body of each group is excluded.  Empty when every group is in one piece.
    """
    if removed:
        raise TypeError(
            f"make_groups_contiguous() no longer takes {', '.join(removed)} (removed in carto-flow 3.0.0); remove the "
            "argument."
        )
    cells = list(gdf.geometry)
    slot_of, remaining = _repair_contiguity(cells, list(gdf[group_by]))
    result = gdf.copy()
    result = result.set_geometry([cells[s] for s in slot_of])
    return result, remaining


def _repair_topology(
    cells: list,
    geometries: list,
    groups: list | None,
    adj_pairs: list[tuple[int, int]] | None,
    *,
    group_contiguity: bool | None = None,
    compactness: bool | None = None,
    adjacency: bool | None = None,
    orientation: bool | None = None,
    max_passes: int = 20,
    min_shared_length: float | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Run the topology repair stages and return the composed permutation.

    Used at the end of a run by ``api.py`` and by
    :meth:`~carto_flow.voronoi_cartogram.result.VoronoiCartogram.repair_topology`.  The groups come first; the later
    stages swap cells only where no group ends up in more pieces.

    Parameters
    ----------
    cells : list
        Voronoi cell geometries, ``cells[d]`` the cell of district *d*.
    geometries : list
        Input geometry of each district.
    groups : list or None
        Group of each district.
    adj_pairs : list of (i, j) or None
        Input-adjacent district index pairs.  Stages 2 and 3 are skipped without them.
    group_contiguity : bool or None
        Stage 1, groups in one piece.  ``None`` → ``True`` with *groups*.
    compactness : bool or None
        Stage 2, more compact group regions.  ``None`` → ``True`` with *groups*.
    adjacency : bool or None
        Stage 3, input neighbors next to each other.  ``None`` → ``True`` without *groups*.
    orientation : bool or None
        Stage 4, directions between neighbors.  ``None`` → ``True``.
    max_passes : int
        Maximum passes of stages 2 to 4.
    min_shared_length : float or None
        Shortest shared border for two cells to be neighbors.

    Returns
    -------
    slot_of : np.ndarray[int], shape (n,)
        District *d* gets ``cells[slot_of[d]]``.
    stages_run : list[str]
        Names of the stages that were executed (subset of
        ``["group_contiguity", "compactness", "adjacency", "orientation"]``).

    Warns
    -----
    UserWarning
        When stage 1 leaves a group in more pieces than its input geometries have.
    """
    if group_contiguity is None:
        group_contiguity = groups is not None
    if compactness is None:
        compactness = groups is not None
    if adjacency is None:
        adjacency = groups is None
    if orientation is None:
        orientation = True

    slot_of: np.ndarray = np.arange(len(cells), dtype=np.intp)
    stages_run: list[str] = []

    if group_contiguity and groups is not None:
        slot_of, remaining = _repair_contiguity(
            cells, groups, geometries=geometries, min_shared_length=min_shared_length
        )
        stages_run.append("group_contiguity")
        if remaining:
            names = list(dict.fromkeys(str(g) for g, _ in remaining))
            shown = ", ".join(names[:5]) + (f" (+{len(names) - 5} more)" if len(names) > 5 else "")
            n_cells = sum(len(piece) for _, piece in remaining)
            warnings.warn(
                f"The topology repair could not join every group: {len(names)} group(s) stay split, with {n_cells} "
                f"cell(s) outside their largest piece ({shown}).",
                UserWarning,
                stacklevel=3,
            )

    if compactness and groups is not None:
        step = _repair_compactness(
            [cells[s] for s in slot_of], groups, max_passes=max_passes, min_shared_length=min_shared_length
        )
        slot_of = slot_of[step]
        stages_run.append("compactness")

    if adjacency and adj_pairs:
        step = _repair_adjacency(
            [cells[s] for s in slot_of],
            adj_pairs,
            max_passes=max_passes,
            groups=groups,
            min_shared_length=min_shared_length,
        )
        slot_of = slot_of[step]
        stages_run.append("adjacency")

    if orientation and adj_pairs:
        step = _repair_orientation(
            [cells[s] for s in slot_of],
            np.array([[g.centroid.x, g.centroid.y] for g in geometries], dtype=np.float64),
            adj_pairs,
            np.arange(len(cells), dtype=np.intp),
            max_passes=max_passes,
            groups=groups,
            min_shared_length=min_shared_length,
        )
        slot_of = slot_of[step]
        stages_run.append("orientation")

    return slot_of, stages_run
