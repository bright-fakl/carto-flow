"""Save and restore the tile data of a tile layout result that ``LayoutResult.serialize`` does not hold."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.sparse import csr_array
from shapely.geometry import shape

from ..._table_values import _decode_index, _encode_index
from ..layout_result import AlgorithmMetrics

if TYPE_CHECKING:
    from scipy.sparse import csr_array as CsrArray

    from ...tiling import TilingResult
    from ..layout_result import TileLayoutResult


def _plain(value: Any) -> Any:
    """A numpy scalar as a Python number or string."""
    return value.item() if hasattr(value, "item") else value


def _sparse_to_dict(matrix: CsrArray | None) -> dict[str, Any] | None:
    if matrix is None:
        return None
    return {"indptr": matrix.indptr.tolist(), "indices": matrix.indices.tolist()}


def _sparse_from_dict(data: dict[str, Any] | None, n: int) -> CsrArray | None:
    if data is None:
        return None
    indices = np.asarray(data["indices"], dtype=np.int32)
    indptr = np.asarray(data["indptr"], dtype=np.int32)
    return csr_array((np.ones(len(indices), dtype=bool), indices, indptr), shape=(n, n))


def tile_data_to_dict(result: TileLayoutResult) -> dict[str, Any]:
    """The tile set, tile adjacency, tile counts, metrics and region table of *result*, as far as it has them."""
    data: dict[str, Any] = {}
    tiling = result.tiling_result
    if tiling is not None:
        data["adjacency"] = _sparse_to_dict(tiling.adjacency)
        data["vertex_adjacency"] = _sparse_to_dict(tiling.vertex_adjacency)
        if tiling.tile_set is not None:
            data["tile_set"] = {
                "tiling": tiling.tile_set.tiling.to_dict(),
                "cell": tiling.tile_set.cell.tolist(),
                "aspect": tiling.tile_set.aspect.tolist(),
            }
    if result.counts is not None:
        data["counts"] = result.counts.tolist()
    if result.allowed_tile_indices is not None:
        data["allowed_tile_indices"] = result.allowed_tile_indices.tolist()
    if result._grid is not None:
        m, n, rotation, shape_name = result._grid
        data["grid"] = [m, n, rotation] if shape_name == "hexagon" else [m, n, rotation, shape_name]
    if result._size_column is not None:
        data["size_column"] = result._size_column
    if result._group_values is not None:
        data["group_values"] = [_plain(v) for v in result._group_values]
    if result.metrics is not None:
        metrics = dataclasses.asdict(result.metrics)
        metrics["algorithm"] = {k: _plain(v) for k, v in (metrics["algorithm"] or {}).items()}
        data["metrics"] = {k: _plain(v) for k, v in metrics.items()}
    if tiling is None and result.tiles_gdf is not None:  # tiles that are not those of a lattice, as on the sphere
        tiles = result.tiles_gdf
        data["tiles"] = {
            "geometry_id": tiles["geometry_id"].tolist(),
            "geometries": [g.__geo_interface__ for g in tiles.geometry],
            "crs": tiles.crs.to_string() if tiles.crs is not None else None,
        }
    if result.regions_gdf is not None:
        regions = result.regions_gdf
        data["regions"] = {
            **_encode_index(regions.index),
            "columns": {c: regions[c].tolist() for c in regions.columns if c != regions.geometry.name},
            "geometries": [None if g is None else g.__geo_interface__ for g in regions.geometry],
            "crs": regions.crs.to_string() if regions.crs is not None else None,
        }
    return data


def restore_tile_data(result: TileLayoutResult, tiling: TilingResult | None, data: dict[str, Any]) -> None:
    """Put the data of :func:`tile_data_to_dict` back onto *result* and *tiling*.

    *result* must already hold its ``assignments`` and ``source_indices``. Without a *tiling* the data holds the
    outlines of the tiles that the result uses.
    """
    import geopandas as gpd
    from isotile import IsohedralTiling

    from . import TileMetrics

    if tiling is not None and "adjacency" in data:
        n_tiles = tiling.n_tiles
        tiling.adjacency = _sparse_from_dict(data["adjacency"], n_tiles)
        tiling.vertex_adjacency = _sparse_from_dict(data["vertex_adjacency"], n_tiles)
    if tiling is not None and "tile_set" in data:
        saved = data["tile_set"]
        tiling.tile_set = IsohedralTiling.from_dict(saved["tiling"]).tiles(saved["cell"], saved["aspect"])
    if "counts" in data:
        result.counts = np.asarray(data["counts"], dtype=np.intp)
    if "allowed_tile_indices" in data:
        result.allowed_tile_indices = np.asarray(data["allowed_tile_indices"], dtype=np.intp)
    if "grid" in data:
        m, n, rotation, *named = data["grid"]
        result._grid = (int(m), int(n), float(rotation), str(named[0]) if named else "hexagon")
    result._size_column = data.get("size_column")
    result._group_values = data.get("group_values")
    if "metrics" in data:
        metrics = dict(data["metrics"])
        algorithm = metrics.pop("algorithm")
        result.metrics = AlgorithmMetrics(**metrics, algorithm=TileMetrics(**algorithm) if algorithm else None)
    if "regions" in data:
        saved = data["regions"]
        result.regions_gdf = gpd.GeoDataFrame(
            saved["columns"],
            geometry=[None if g is None else shape(g) for g in saved["geometries"]],
            index=_decode_index(saved, len(saved["geometries"])),
            crs=saved["crs"],
        )
        if tiling is None and "tiles" in data:
            saved_tiles = data["tiles"]
            result.tiles_gdf = gpd.GeoDataFrame(
                {"geometry_id": saved_tiles["geometry_id"]},
                geometry=[shape(g) for g in saved_tiles["geometries"]],
                crs=saved_tiles["crs"],
            )
        elif tiling is not None and result.assignments is not None and result.source_indices is not None:
            result.tiles_gdf = gpd.GeoDataFrame(
                {"geometry_id": result.source_indices.tolist()},
                geometry=[tiling.polygons[t] for t in result.assignments.tolist()],
                crs=saved["crs"],
            )
