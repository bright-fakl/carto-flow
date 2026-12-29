"""Metrics of the tiles that an assignment occupies."""

from __future__ import annotations

import numpy as np
import shapely
from numpy.typing import NDArray

from carto_flow.geo_utils.contiguity import components_of

from ._assignment import enclosed_tiles
from ._single import covered_share


def occupancy_metrics(
    used: NDArray[np.bool_],
    nbrs: list,
    polygons: list,
    land: shapely.Geometry,
    edge: NDArray[np.bool_] | None = None,
) -> tuple[int, int, int]:
    """Number of pockets, holes and land holes of the used tiles.

    A pocket is an unused tile with more than half of its neighbors used. A hole is an unused tile that used tiles
    enclose. A land hole is a hole with more than half of its area over *land*.
    """
    unused = np.flatnonzero(~used)
    k_pocket = max(len(x) for x in nbrs) // 2 + 1
    n_pockets = int(sum(1 for t in unused if sum(1 for u in nbrs[t] if used[u]) >= k_pocket))
    holes = enclosed_tiles(used, nbrs, edge)
    over_land = covered_share(np.asarray(polygons, dtype=object)[holes], land)
    return n_pockets, len(holes), int(np.sum(over_land > 0.5))


def split_units(unit_of_tile: NDArray[np.intp], n_pieces: NDArray[np.intp], nbrs: list) -> tuple[int, int]:
    """Number of units in more connected pieces than they have land parts, and the tiles beyond the largest pieces.

    ``unit_of_tile[t]`` is the unit on tile *t*, or a negative number for an unused tile; ``n_pieces[u]`` is the number
    of land parts unit *u* is allowed to occupy.
    """
    split = stray = 0
    for u in range(len(n_pieces)):
        tiles = np.flatnonzero(unit_of_tile == u).tolist()
        if len(tiles) < 2:
            continue
        sizes = sorted((len(c) for c in components_of(tiles, nbrs)), reverse=True)
        if len(sizes) > n_pieces[u]:
            split += 1
            stray += sum(sizes[int(n_pieces[u]) :])
    return split, stray
