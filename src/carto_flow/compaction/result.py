"""Result of a compaction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ..geo_utils.projection import measured_on_earth
from ..geo_utils.sphere import geodesic_area

if TYPE_CHECKING:
    from pathlib import Path

    import geopandas as gpd

    from .._map import Map
    from ..geo_utils.projection import Resolution


@dataclass
class CompactedCoverage:
    """Result of :func:`compact_coverage`.

    Attributes
    ----------
    geometries : GeoDataFrame
        A copy of the input with the compacted geometries.
    source : GeoDataFrame
        The input regions.
    target_areas : np.ndarray, shape (n,)
        The area that was asked of each region.
    landmarks : dict of str to GeoDataFrame or None
        Copies of the sets of the ``landmarks`` argument with the points at their positions in the compacted map.
        :meth:`plot` leaves out the sets whose name starts with an underscore. The positions
        are approximate: the compaction moves borders, and a position inside a region is interpolated from them.
    projection : "sphere", CRS or None
        What the compaction ran in; None for data without a coordinate system.
    """

    geometries: gpd.GeoDataFrame
    source: gpd.GeoDataFrame
    target_areas: np.ndarray
    landmarks: dict[str, gpd.GeoDataFrame] | None = None
    projection: Any = None
    # the compacted map, on the sphere or in the plane of the computation, and the coordinates of the computation,
    # in which a following step continues
    _map: Map | None = field(default=None, repr=False)
    _resolution: Resolution | None = field(default=None, repr=False)

    @property
    def area_error_pct(self) -> np.ndarray:
        """Percent difference of each area from its target area; NaN for a region with the target zero."""
        areas = (
            geodesic_area(self.geometries)
            if measured_on_earth(self.projection, self.geometries)
            else self.geometries.geometry.area
        )
        actual = np.asarray(areas, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            error = (actual / self.target_areas - 1.0) * 100.0
        return np.where(self.target_areas > 0, error, np.nan)

    def to_geodataframe(self) -> gpd.GeoDataFrame:
        """The compacted regions with the columns of the input."""
        return self.geometries.copy()

    def _computed_geodataframe(self) -> gpd.GeoDataFrame:
        """:meth:`to_geodataframe` of a compaction in the plane, in the coordinates that it ran in."""
        from .._map import view

        assert self._map is not None and self._resolution is not None  # noqa: S101
        frame = self.to_geodataframe()
        return frame.set_geometry(view(self._map), crs=self._resolution.crs)

    def to_geojson(self, path: str | Path | None = None, to_wgs84: bool = False) -> str | None:
        """Export the compacted regions as GeoJSON.

        Parameters
        ----------
        path : str or Path, optional
            File to write. If None, the GeoJSON text is returned.
        to_wgs84 : bool, default False
            Convert the coordinates to WGS 84 and write no CRS, as RFC 7946 requires.

        Returns
        -------
        str or None
            The GeoJSON text if ``path`` is None, otherwise None.
        """
        from carto_flow._geojson import geodataframe_to_geojson

        return geodataframe_to_geojson(self.to_geodataframe(), path, to_wgs84)

    def plot(self, ax: Any = None, projection: Any = "auto", **kwargs: Any) -> Any:
        """Plot the compacted regions with ``GeoDataFrame.plot`` (which receives ``kwargs``) and the landmarks.

        ``projection`` sets the coordinates of the axes: ``"auto"`` (default) is an equal-area projection, the one of
        the computation or Equal Earth for the sphere; None is the coordinate system of the input.

        Returns the axes.
        """
        from carto_flow.geo_utils.landmark_sets import is_transient
        from carto_flow.geo_utils.view import view_crs, view_frame

        view = view_crs(projection, self.projection, self.geometries.crs)
        kwargs.setdefault("edgecolor", "white")
        ax = view_frame(self.geometries, view).plot(ax=ax, **kwargs)
        for name, frame in (self.landmarks or {}).items():
            if not is_transient(name):
                view_frame(frame, view).plot(ax=ax, color="black", markersize=8)
        ax.set_axis_off()
        return ax
