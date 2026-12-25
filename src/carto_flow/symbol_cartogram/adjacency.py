"""Adjacency computation for symbol cartograms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ..geo_utils.adjacency import find_bordering_pairs, mean_region_diameter
from .options import AdjacencyMode

if TYPE_CHECKING:
    import geopandas as gpd


def find_neighbor_pairs(
    geometries: list,
    distance_tolerance: float | None = None,
) -> list[tuple[int, int, float]]:
    """Neighbor pairs of the symbol pipeline and the tiles layout.

    Two regions are neighbors when their boundaries run alongside each other,
    within ``distance_tolerance``, for more than 5 % of the mean region
    diameter (the diameter of the circle with the mean region area). A corner
    touch or a strait does not make regions neighbors.

    Parameters
    ----------
    geometries : list of shapely.Geometry
        Polygon geometries.
    distance_tolerance : float, optional
        Buffer width in coordinate units. Default: 1 % of the mean region
        diameter.

    Returns
    -------
    list[tuple[int, int, float]]
        ``(i, j, shared_length)`` with ``i < j``, as from
        :func:`~carto_flow.geo_utils.adjacency.find_bordering_pairs`.
    """
    diameter = mean_region_diameter(geometries)
    buffer = 0.01 * diameter if distance_tolerance is None else distance_tolerance
    return find_bordering_pairs(geometries, buffer=buffer, min_length=0.05 * diameter)


def compute_adjacency(
    gdf: gpd.GeoDataFrame,
    mode: AdjacencyMode = AdjacencyMode.BINARY,
    distance_tolerance: float | None = None,
) -> NDArray[np.floating]:
    """Compute adjacency matrix from polygon geometries.

    Two regions are neighbors when their boundaries run alongside each other
    for more than 5 % of the mean region diameter (the diameter of the circle
    with the mean region area); see :func:`find_neighbor_pairs`. Regions that
    only touch at a corner or come close across a strait are not neighbors.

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
        of the mean region diameter. The minimum border length stays 5 % of
        the mean region diameter.

    Returns
    -------
    np.ndarray
        Adjacency matrix of shape (n, n).
        For WEIGHTED and AREA_WEIGHTED modes, the matrix is asymmetric.

    """
    pairs = find_neighbor_pairs(gdf.geometry.tolist(), distance_tolerance)
    perimeters = np.array([g.length for g in gdf.geometry])
    areas = np.array([g.area for g in gdf.geometry])
    return adjacency_matrix(pairs, perimeters, areas, mode)


def adjacency_matrix(
    pairs: list[tuple[int, int, float]], perimeters: NDArray, areas: NDArray, mode: AdjacencyMode
) -> NDArray[np.floating]:
    """The matrix of :func:`compute_adjacency` from the neighbor pairs and the perimeters and areas of the regions."""
    n = len(areas)
    adjacency: NDArray[np.floating] = np.zeros((n, n), dtype=float)

    if mode == AdjacencyMode.BINARY:
        for i, j, _length in pairs:
            adjacency[i, j] = 1.0
            adjacency[j, i] = 1.0

    elif mode == AdjacencyMode.WEIGHTED:
        for i, j, shared_length in pairs:
            # the border is measured along one of the two, so it can slightly exceed the other's outline
            adjacency[i, j] = min(shared_length / perimeters[i], 1.0)
            adjacency[j, i] = min(shared_length / perimeters[j], 1.0)

    elif mode == AdjacencyMode.AREA_WEIGHTED:
        # First build binary adjacency, then weight by neighbor area fraction
        for i, j, _length in pairs:
            adjacency[i, j] = 1.0
            adjacency[j, i] = 1.0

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
