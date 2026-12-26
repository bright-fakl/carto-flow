"""Output of the tile layouts: the tile and region GeoDataFrames and the symbol transforms of an assignment."""

from __future__ import annotations

import numpy as np

from ..layout_result import Transform


def _build_geodataframes(
    assignment: np.ndarray,
    valid_tile_indices: list[int],
    tiling_result,
    tile_size: float,
    counts: np.ndarray,
    source_gdf,
    group_ids_G: np.ndarray | None,
):
    """Build tiles_gdf and regions_gdf from the assignment.

    ``group_ids_G`` is the G-level user grouping (one entry per geometry) or
    None. With None, ``regions_gdf`` has one row per geometry; otherwise one
    row per group.
    """
    import geopandas as gpd
    import shapely
    from shapely.ops import unary_union as _uu

    G = len(source_gdf)

    # Tile-level GDF: geometry_id is item index from assignment
    tile_df = gpd.GeoDataFrame(
        {"geometry_id": assignment.tolist()},
        geometry=list(tiling_result.polygons),
        crs=source_gdf.crs,
    )
    tiles_gdf = tile_df.iloc[valid_tile_indices].reset_index(drop=True)

    # Region-level GDF: snap tile coordinates to avoid MultiPolygon artifacts
    _grid_size = tile_size * 1e-4
    _snapped_polygons = [shapely.set_precision(p, grid_size=_grid_size) for p in tiling_result.polygons]

    def _merge(tile_indices_for_region):
        if not tile_indices_for_region:
            return None
        polys = [_snapped_polygons[t] for t in tile_indices_for_region]
        return _uu(polys)

    if group_ids_G is not None:
        # group_by mode: one region per unique group
        unique_grp_ids = np.unique(group_ids_G)
        region_geoms = []
        tile_count_list = []
        target_count_list = []
        for gid in unique_grp_ids:
            gmask_set = set(np.where(group_ids_G == gid)[0].tolist())
            g_tile_indices = [t for t in valid_tile_indices if int(assignment[t]) in gmask_set]
            region_geoms.append(_merge(g_tile_indices))
            tile_count_list.append(len(g_tile_indices))
            target_count_list.append(int(np.sum(group_ids_G == gid)))
        regions_gdf = gpd.GeoDataFrame(
            {"tile_count": tile_count_list, "target_count": target_count_list, "group_id": unique_grp_ids.tolist()},
            geometry=region_geoms,
            crs=source_gdf.crs,
        )
    else:
        # Per-geometry mode: one region per geometry (assignment[t] is always a geometry index)
        region_geoms = []
        tile_count_list = []
        for g in range(G):
            g_tile_indices = [t for t in valid_tile_indices if assignment[t] == g]
            region_geoms.append(_merge(g_tile_indices))
            tile_count_list.append(len(g_tile_indices))
        regions_gdf = gpd.GeoDataFrame(
            {"tile_count": tile_count_list, "target_count": counts.tolist()},
            geometry=region_geoms,
            index=source_gdf.index,
            crs=source_gdf.crs,
        )

    return tiles_gdf, regions_gdf


def _tile_shares(symbol_sizes: np.ndarray, coverage_radius: float, spacing: float) -> np.ndarray:
    """The share of its tile that the symbol of each region takes, as a ratio of radii.

    A symbol of radius *coverage_radius* fills its tile, less the gap of *spacing*. Without a positive size every
    symbol does.
    """
    positive = len(symbol_sizes) > 0 and float(np.max(symbol_sizes)) > 0
    shares = symbol_sizes / coverage_radius if positive else np.ones(len(symbol_sizes))
    return shares / (1.0 + spacing)


def _build_transforms(
    assignment: np.ndarray,
    valid_tile_indices: list[int],
    tiling_result,
    sizes_G: np.ndarray,
    spacing: float = 0.0,
    reference_size: float | None = None,
) -> tuple[list[Transform], np.ndarray]:
    """Build one Transform per assigned tile.

    assignment[t] is always a geometry index (0..G-1) from the Hungarian assignment.
    Returns transforms (one per tile) and geom_ids (tile → source geometry index).
    Scale encodes the geometry's relative size so within-tile symbols remain proportional.
    A symbol of size *reference_size* fills its tile; None takes the largest size.
    """
    max_size = reference_size if reference_size is not None else (float(np.max(sizes_G)) if len(sizes_G) > 0 else 1.0)
    transforms = []
    geom_ids = []
    for t in valid_tile_indices:
        g = int(assignment[t])
        if g < 0:
            continue
        tf = tiling_result.transforms[t]
        scale = (float(sizes_G[g] / max_size) if max_size > 0 else 1.0) / (1 + spacing)
        transforms.append(
            Transform(
                position=tf.center,
                rotation=np.radians(tf.rotation),
                scale=scale,
                reflection=tf.flipped,
            )
        )
        geom_ids.append(g)
    return transforms, np.array(geom_ids, dtype=np.intp)
