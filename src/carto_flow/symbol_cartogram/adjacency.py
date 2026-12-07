"""Adjacency computation for symbol cartograms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import shapely
from numpy.typing import NDArray

from ..geo_utils.adjacency import find_bordering_pairs
from .options import AdjacencyMode

if TYPE_CHECKING:
    import geopandas as gpd


def compute_adjacency(
    gdf: gpd.GeoDataFrame,
    mode: AdjacencyMode = AdjacencyMode.BINARY,
    distance_tolerance: float | None = None,
) -> NDArray[np.floating]:
    """Compute adjacency matrix from polygon geometries.

    Two regions are neighbors by the test of the tiles layout
    (:func:`~carto_flow.geo_utils.adjacency.find_bordering_pairs`): their
    boundaries run alongside each other for more than 5 % of the tile size,
    where the tile size is the diameter of a circle with the mean area of the
    regions. Regions that only touch at a corner or come close across a strait
    are not neighbors.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        GeoDataFrame with polygon geometries.
    mode : AdjacencyMode
        - ``BINARY``: 1 if adjacent, 0 otherwise.
        - ``WEIGHTED``: ``w[i,j] = shared_length / perimeter[i]`` (asymmetric).
        - ``AREA_WEIGHTED``: ``w[i,j] = area[j] / sum(neighbor_areas_of_i)``.
          Rows sum to 1. Larger neighbors pull more strongly.
    distance_tolerance : float, optional
        Width, in coordinate units, of the buffer around each boundary within
        which boundaries count as running alongside each other. If None, 1 %
        of the tile size. The minimum border length stays 5 % of the tile
        size.

    Returns
    -------
    np.ndarray
        Adjacency matrix of shape (n, n).
        For WEIGHTED and AREA_WEIGHTED modes, the matrix is asymmetric.

    """
    n = len(gdf)

    geometries = gdf.geometry.tolist()
    if distance_tolerance is None:
        pairs = find_bordering_pairs(geometries)
    else:
        mean_area = float(np.mean(shapely.area(np.asarray(geometries, dtype=object))))
        tile_size = 2.0 * float(np.sqrt(max(mean_area, 0.0) / np.pi))
        pairs = (
            find_bordering_pairs(geometries, tile_size=tile_size, buffer_fraction=distance_tolerance / tile_size)
            if tile_size > 0
            else []
        )
    adjacency: NDArray[np.floating] = np.zeros((n, n), dtype=float)

    if mode == AdjacencyMode.BINARY:
        for i, j, _length in pairs:
            adjacency[i, j] = 1.0
            adjacency[j, i] = 1.0

    elif mode == AdjacencyMode.WEIGHTED:
        perimeters = np.array([g.length for g in gdf.geometry])
        for i, j, shared_length in pairs:
            # the border is measured along one of the two, so it can slightly exceed the other's outline
            adjacency[i, j] = min(shared_length / perimeters[i], 1.0)
            adjacency[j, i] = min(shared_length / perimeters[j], 1.0)

    elif mode == AdjacencyMode.AREA_WEIGHTED:
        # First build binary adjacency, then weight by neighbor area fraction
        for i, j, _length in pairs:
            adjacency[i, j] = 1.0
            adjacency[j, i] = 1.0

        areas = np.array([g.area for g in gdf.geometry])
        weighted = np.zeros((n, n), dtype=float)
        for i in range(n):
            neighbor_mask = adjacency[i] > 0
            if not neighbor_mask.any():
                continue
            neighbor_areas = areas[neighbor_mask]
            total = neighbor_areas.sum()
            if total > 0:
                weighted[i, neighbor_mask] = areas[neighbor_mask] / total
        adjacency = weighted

    else:
        raise ValueError(f"Unknown adjacency mode: {mode}")

    return adjacency
