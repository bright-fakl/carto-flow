"""Shared GeoJSON output for the cartogram result classes."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import geopandas as gpd


def geodataframe_to_geojson(gdf: gpd.GeoDataFrame, path: str | Path | None, to_wgs84: bool = False) -> str | None:
    """Return ``gdf`` as GeoJSON text, or write it to ``path`` and return None.

    By default the coordinates stay in the CRS of ``gdf`` and the CRS is written as
    the ``crs`` member: the EPSG URN where there is one, otherwise the WKT string, which
    GDAL and GeoPandas read back. With ``to_wgs84`` the coordinates are converted to
    WGS 84 and no CRS is written.
    """
    if to_wgs84 or gdf.crs is None:
        text = gdf.to_json(drop_id=True, to_wgs84=to_wgs84 and gdf.crs is not None)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # a CRS without an EPSG URN is written below
            document = json.loads(gdf.to_json(drop_id=True))
        if "crs" not in document:
            document["crs"] = {"type": "name", "properties": {"name": gdf.crs.to_wkt()}}
        text = json.dumps(document)
    if path is None:
        return text
    Path(path).write_text(text, encoding="utf-8")
    return None
