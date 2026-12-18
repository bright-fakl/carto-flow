"""Result of a non-contiguous cartogram."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from ..geo_utils.projection import measured_on_earth
from ..geo_utils.sphere import geodesic_area

if TYPE_CHECKING:
    from pathlib import Path

    import geopandas as gpd


@dataclass
class NoncontiguousPlotResult:
    """Artists produced by :meth:`NoncontiguousCartogram.plot`."""

    ax: Any
    collections: list
    original_collections: list
    #: The coordinate system of the axes.
    projection: Any = None


@dataclass
class NoncontiguousCartogram:
    """Result of :func:`create_noncontiguous_cartogram`.

    Attributes
    ----------
    geometries : GeoDataFrame
        A copy of the input with the scaled geometries and the column ``"_ncont_scale"``.
    source : GeoDataFrame
        The input regions.
    column : str
        The column that sized the regions.
    reference_density : float
        The value per unit of area at which a region keeps its size (a scale factor of 1).
    scale : np.ndarray, shape (n,)
        The linear scale factor of each region.
    capped : np.ndarray of bool, shape (n,)
        Regions whose scale factor was limited by ``max_scale``, so that their area is smaller than proportional.
    multipart : str
        How multipolygons were scaled, ``"group"`` or ``"parts"``.
    projection : "sphere", CRS or None
        What the cartogram was computed in; None for data without a coordinate system.
    """

    geometries: gpd.GeoDataFrame
    source: gpd.GeoDataFrame
    column: str
    reference_density: float
    scale: np.ndarray
    capped: np.ndarray
    multipart: str
    projection: Any = None
    #: The landmarks given to the cartogram, scaled with their regions; None without landmarks.
    landmarks: gpd.GeoDataFrame | None = None

    @property
    def area_error_pct(self) -> np.ndarray:
        """Percent difference of each area from proportional to the value at the reference density.

        0 for every region unless ``max_scale`` limited the scale; NaN for a region with no area or the value 0.
        """
        target = np.asarray(self.source[self.column], dtype=float) / self.reference_density
        if measured_on_earth(self.projection, self.geometries):
            actual = geodesic_area(self.geometries)
        else:
            actual = np.asarray(self.geometries.geometry.area, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            error = (actual / target - 1.0) * 100.0
        return np.where(target > 0, error, np.nan)

    def to_geodataframe(self) -> gpd.GeoDataFrame:
        """The scaled regions with the columns of the input and ``"_ncont_scale"``."""
        return self.geometries.copy()

    def to_geojson(self, path: str | Path | None = None, to_wgs84: bool = False) -> str | None:
        """Export the cartogram as GeoJSON.

        The features are the rows of :meth:`to_geodataframe`. Coordinates stay in the CRS of the cartogram, which is
        written as the ``crs`` member of the file; GDAL, GeoPandas and GIS software read it, while web map
        libraries ignore it and assume WGS 84. With ``to_wgs84=True`` the coordinates are converted to WGS 84,
        as RFC 7946 requires, and no CRS is written; a web map then draws the areas in its own projection,
        so they are no longer proportional to the data.

        Parameters
        ----------
        path : str or Path, optional
            File to write. If None, the GeoJSON text is returned.
        to_wgs84 : bool, default False
            Convert the coordinates to WGS 84 and write no CRS.

        Returns
        -------
        str or None
            The GeoJSON text if ``path`` is None, otherwise None.
        """
        from carto_flow._geojson import geodataframe_to_geojson

        return geodataframe_to_geojson(self.to_geodataframe(), path, to_wgs84)

    def save(self, path: str | Path) -> None:
        """Save the cartogram to a JSON file that :meth:`load` restores.

        Parameters
        ----------
        path : str or Path
            Output file path (typically with the extension .json).
        """
        from .. import _result_io as io

        sphere = isinstance(self.projection, str)
        io.write(
            path,
            "NoncontiguousCartogram",
            {
                "geometries": io.frame_data(self.geometries),
                "source": io.frame_data(self.source),
                "column": self.column,
                "reference_density": float(self.reference_density),
                "scale": np.asarray(self.scale).tolist(),
                "capped": np.asarray(self.capped).tolist(),
                "multipart": self.multipart,
                "projection": self.projection if sphere else io.crs_data(self.projection),
                "landmarks": None if self.landmarks is None else io.frame_data(self.landmarks),
            },
        )

    @classmethod
    def load(cls, path: str | Path) -> NoncontiguousCartogram:
        """Load a cartogram saved with :meth:`save`.

        Parameters
        ----------
        path : str or Path
            Path of the saved file.

        Returns
        -------
        NoncontiguousCartogram
        """
        import pyproj

        from .. import _result_io as io

        data = io.read(path, "NoncontiguousCartogram")
        projection = data["projection"]
        if projection is not None and projection != "sphere":
            projection = pyproj.CRS.from_wkt(projection)
        return cls(
            geometries=io.frame_from(data["geometries"]),
            source=io.frame_from(data["source"]),
            column=data["column"],
            reference_density=data["reference_density"],
            scale=np.array(data["scale"], dtype=float),
            capped=np.array(data["capped"], dtype=bool),
            multipart=data["multipart"],
            projection=projection,
            landmarks=None if data.get("landmarks") is None else io.frame_from(data["landmarks"]),
        )

    def plot(self, *args: Any, **kwargs: Any) -> NoncontiguousPlotResult:
        """Plot the scaled regions; see :func:`carto_flow.noncontiguous_cartogram.visualization.plot_cartogram`."""
        from .visualization import plot_cartogram

        return plot_cartogram(self, *args, **kwargs)
