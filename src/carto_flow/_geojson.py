"""Shared GeoJSON output for the cartogram result classes."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import geopandas as gpd


def geodataframe_to_geojson(gdf: gpd.GeoDataFrame, path: str | Path | None) -> str | None:
    """Return ``gdf`` as GeoJSON text, or write it to ``path`` and return None.

    The coordinates are converted to WGS 84 (EPSG:4326), as GeoJSON requires, when ``gdf`` has a CRS.
    """
    text = gdf.to_json(drop_id=True, to_wgs84=gdf.crs is not None)
    if path is None:
        return text
    Path(path).write_text(text, encoding="utf-8")
    return None
