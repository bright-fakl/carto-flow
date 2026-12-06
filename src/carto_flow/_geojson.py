"""Shared GeoJSON output for the cartogram result classes."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import geopandas as gpd


def geodataframe_to_geojson(gdf: gpd.GeoDataFrame, path: str | Path | None) -> str | None:
    """Return ``gdf`` as GeoJSON text, or write it to ``path`` and return None.

    The coordinates stay in the CRS of ``gdf``; they are not reprojected.
    """
    text = gdf.to_json(drop_id=True)
    if path is None:
        return text
    Path(path).write_text(text, encoding="utf-8")
    return None
