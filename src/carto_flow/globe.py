"""
Globe views of cartograms.

:func:`plot_globe` draws any result, or any GeoDataFrame, in an orthographic view: the earth as seen from far away.
The coordinates are converted to longitude and latitude, the parts on the far side are cut off, and the cuts of
polygons at longitude 180 are not drawn as borders.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray

from ._fill import fill_plan, plot_fill
from .geo_utils.sphere import to_lonlat
from .style import resolve_style, styled

if TYPE_CHECKING:
    import geopandas as gpd
    from matplotlib.axes import Axes

__all__ = ["GlobePlotResult", "plot_globe"]

#: Longest edge in degrees; longer edges are curves in the view and get more vertices.
_STEP = 1.0
#: Angle in radians from the view point to the outline of the visible side, just inside the horizon.
_HORIZON = 0.999 * np.pi / 2
#: Longitudes and latitudes this close to ±180 or ±90 lie on a cut of the map.
_ON_CUT = 1e-7
_BUILTINS = {"errors_pct": "_morph_error_pct", "density": "_morph_density"}


@dataclass
class GlobePlotResult:
    """The artists of a :func:`plot_globe` call.

    Attributes
    ----------
    ax : Axes
        The axes of the globe. Coordinates are those of the orthographic view on a sphere of radius 1.
    view : tuple of float
        Longitude and latitude at the center of the view.
    collections : list
        The regions or points.
    outlines : list
        The borders of the regions.
    """

    ax: Any
    view: tuple[float, float]
    collections: list = field(default_factory=list)
    outlines: list = field(default_factory=list)


def _lonlat(data: Any) -> gpd.GeoDataFrame:
    """The data as a GeoDataFrame in longitude and latitude."""
    import geopandas as gpd

    if not isinstance(data, (gpd.GeoDataFrame, gpd.GeoSeries)):
        if not hasattr(data, "to_geodataframe"):
            raise TypeError(f"expected a GeoDataFrame or a result with to_geodataframe(), got {type(data).__name__}")
        data = data.to_geodataframe()
    if isinstance(data, gpd.GeoSeries):
        data = gpd.GeoDataFrame(geometry=data)
    if data.crs is None:
        raise ValueError("the data has no coordinate system; set it with set_crs")
    if data.crs.is_projected:
        if data.geom_type.isin(["Point", "MultiPoint"]).all():
            return data.to_crs("EPSG:4326")
        return to_lonlat(data)
    return data


def _unit_vectors(lon: NDArray, lat: NDArray) -> NDArray:
    lon, lat = np.radians(lon), np.radians(lat)
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def _default_view(geometries: NDArray) -> tuple[float, float]:
    """The mean direction of the regions, weighted by their size."""
    present = geometries[~(shapely.is_missing(geometries) | shapely.is_empty(geometries))]
    if not len(present):
        return 0.0, 0.0
    points = shapely.get_coordinates(shapely.point_on_surface(present))
    weights = shapely.area(present) * np.cos(np.radians(points[:, 1]))
    if not weights.sum() > 0:
        weights = np.ones(len(present))
    x, y, z = (_unit_vectors(points[:, 0], points[:, 1]) * weights[:, None]).sum(axis=0)
    return float(np.degrees(np.arctan2(y, x))), float(np.degrees(np.arctan2(z, np.hypot(x, y))))


def _orthographic(coordinates: NDArray, view: tuple[float, float]) -> NDArray:
    lon = np.radians(coordinates[:, 0] - view[0])
    lat, lat0 = np.radians(coordinates[:, 1]), np.radians(view[1])
    x = np.cos(lat) * np.sin(lon)
    y = np.cos(lat0) * np.sin(lat) - np.sin(lat0) * np.cos(lat) * np.cos(lon)
    return np.column_stack([x, y])


def _visible_side(view: tuple[float, float]) -> Any:
    """The part of the longitude-latitude map that faces the viewer."""
    angle = np.linspace(0.0, 2.0 * np.pi, 721)
    disk = shapely.Polygon(_HORIZON * 6_371_000 * np.column_stack([np.cos(angle), np.sin(angle)]))
    crs = pyproj.CRS.from_proj4(f"+proj=aeqd +lon_0={view[0]} +lat_0={view[1]} +R=6371000 +units=m +no_defs")
    return shapely.make_valid(to_lonlat(disk, crs, densify=50_000))


def _project(geometries: Any, view: tuple[float, float]) -> NDArray:
    return shapely.transform(geometries, lambda c: _orthographic(c, view))


def _clip_polygons(geometries: NDArray, view: tuple[float, float], visible: Any) -> NDArray:
    """The visible part of every polygon, in the view."""
    out = np.empty(len(geometries), dtype=object)
    for i, geometry in enumerate(geometries):
        parts = shapely.get_parts(shapely.make_valid(geometry)) if geometry is not None else []
        parts = [p for p in parts if p.geom_type in ("Polygon", "MultiPolygon")]
        if not parts:
            out[i] = shapely.Polygon()
            continue
        clipped = shapely.intersection(
            shapely.segmentize(shapely.multipolygons(shapely.get_parts(parts)), _STEP), visible
        )
        faces = [p for p in shapely.get_parts(clipped) if p.geom_type == "Polygon"]
        out[i] = _project(shapely.multipolygons(faces), view) if faces else shapely.Polygon()
    return out


def _borders(geometries: NDArray) -> NDArray:
    """The ring segments of polygons that are not cuts of the map at longitude ±180 or at a pole."""
    present = geometries[~(shapely.is_missing(geometries) | shapely.is_empty(geometries))]
    rings = shapely.get_rings(shapely.get_parts(present))
    coordinates, ring = shapely.get_coordinates(rings, return_index=True)
    if not len(coordinates):
        return np.empty(0, dtype=object)
    start, end = coordinates[:-1], coordinates[1:]
    cut = np.zeros(len(start), dtype=bool)
    for axis, limit in ((0, 180.0), (1, 90.0)):
        cut |= (np.abs(np.abs(start[:, axis]) - limit) < _ON_CUT) & (np.abs(start[:, axis] - end[:, axis]) < _ON_CUT)
    keep = (ring[1:] == ring[:-1]) & ~cut
    return shapely.linestrings(np.stack([start[keep], end[keep]], axis=1))


def _draw_lines(ax: Any, lines: Any, view: tuple[float, float], visible: Any, **style: Any) -> Any:
    """Draw the visible part of lines given in longitude and latitude."""
    from matplotlib.collections import LineCollection

    clipped = shapely.get_parts(shapely.intersection(shapely.segmentize(lines, _STEP), visible))
    clipped = clipped[(shapely.get_type_id(clipped) == shapely.GeometryType.LINESTRING) & ~shapely.is_empty(clipped)]
    segments = [_orthographic(shapely.get_coordinates(line), view) for line in clipped]
    collection = LineCollection(segments, capstyle="round", **style)
    ax.add_collection(collection, autolim=False)
    return collection


def _draw_globe(ax: Any, view: tuple[float, float], visible: Any, st: Any, ocean: Any, graticule: float | None) -> None:
    from matplotlib.patches import Circle

    color = st.pick("reference_facecolor", "#dde8f0") if ocean is None else ocean
    ax.add_patch(Circle((0, 0), 1.0, facecolor=color, edgecolor="#888888", linewidth=0.6, zorder=0))
    if graticule:
        lines = [
            shapely.LineString([(lon, lat) for lat in np.arange(-90.0, 90.5, 1.0)])
            for lon in np.arange(-180.0, 180.0, graticule)
        ]
        lines += [
            shapely.LineString([(lon, lat) for lon in np.arange(-180.0, 180.5, 1.0)])
            for lat in np.arange(-90.0 + graticule, 90.0, graticule)
        ]
        _draw_lines(ax, lines, view, visible, colors="#999999", linewidths=0.3, zorder=0.5)
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    ax.set_aspect("equal")
    ax.set_axis_off()


@styled
def plot_globe(
    data: Any,
    facecolor: Any = None,
    *,
    view: tuple[float, float] | None = None,
    cmap: Any = None,
    norm: Any = None,
    center: float | None = None,
    categorical: bool | None = None,
    legend: bool = True,
    legend_kwargs: dict | None = None,
    legend_label: str | None = None,
    edgecolor: Any = None,
    linewidth: float | None = None,
    ocean: Any = None,
    graticule: float | None = 30.0,
    ax: Axes | None = None,
    **kwargs: Any,
) -> GlobePlotResult:
    """Draw a cartogram or a GeoDataFrame on a globe.

    Parameters
    ----------
    data : GeoDataFrame, GeoSeries or result
        Polygons or points with a coordinate system, or a cartogram result with ``to_geodataframe()``. The active
        geometry column is drawn.
    facecolor : str, array-like, or None
        Fill: a column of the data, ``"errors_pct"`` or ``"density"`` of a flow cartogram, one number per row, or a
        color. ``None`` takes the fill of the style.
    view : (longitude, latitude), optional
        The point of the earth at the center of the view. Defaults to the middle of the data, or to the view of
        ``ax`` if it already holds a globe.
    cmap, norm, center, categorical, legend, legend_kwargs, legend_label
        As in the other plot functions: the colormap and normalization of data, ``center`` for diverging data, and
        the colorbar or legend.
    edgecolor, linewidth : optional
        Borders of the regions. Defaults to those of the style, else dark gray and 0.3.
    ocean : color, optional
        Color of the globe behind the data.
    graticule : float or None, default 30
        Spacing of the meridians and parallels in degrees; None draws none.
    ax : matplotlib Axes, optional
        Axes to draw on. A second call on the same axes adds a layer, for example points over regions.
    **kwargs
        Passed to ``GeoDataFrame.plot()``, for example ``alpha`` or ``markersize``.

    Returns
    -------
    GlobePlotResult

    Notes
    -----
    The view shows one hemisphere. Areas shrink toward the edge of the globe, as on any globe seen from one side.

    The ``style`` keyword (a ``PlotStyle`` or a registered name) sets the look of the plot.

    Examples
    --------
    >>> from carto_flow import plot_globe
    >>> plot_globe(cartogram, "pop_est", view=(20, 10))
    """
    import matplotlib.pyplot as plt

    st = resolve_style()
    frame = _lonlat(data)
    geometries = np.asarray(frame.geometry.values, dtype=object)
    drawn_on = getattr(ax, "_carto_globe_view", None)
    if view is None:
        view = drawn_on or _default_view(geometries)
    elif drawn_on is not None and tuple(view) != drawn_on:
        raise ValueError(f"ax already holds a globe seen from {drawn_on}; use that view or other axes")
    view = (float(view[0]), float(view[1]))
    if not -90.0 <= view[1] <= 90.0:
        raise ValueError(f"the latitude of view must be in [-90, 90], got {view[1]}")
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))
    visible = _visible_side(view)
    if drawn_on is None:
        _draw_globe(ax, view, visible, st, ocean, graticule)
        ax._carto_globe_view = view  # type: ignore[attr-defined]

    columns = frame.columns
    frame, fill = fill_plan(
        frame,
        facecolor,
        categorical,
        center,
        builtins={name: column for name, column in _BUILTINS.items() if column in columns},
        diverging=("_morph_error_pct",),
        labels={"_morph_error_pct": "area error (%)", "_morph_density": "density"},
        none_kwargs={"facecolor": st.channel_value("fill", "steelblue")},
        stacklevel=5,
    )

    points = frame.geom_type.isin(["Point", "MultiPoint"]).to_numpy()
    if points.any() and not points.all():
        raise ValueError("draw points and polygons in separate calls on the same axes")
    kwargs = dict(kwargs)
    if points.any():
        coordinates = shapely.get_coordinates(geometries)
        faces = _unit_vectors(coordinates[:, 0], coordinates[:, 1]) @ _unit_vectors(*np.atleast_2d(view).T)[0]
        if len(coordinates) != len(frame):
            raise ValueError("MultiPoint geometries are not supported; explode them first")
        shown = faces > 0
        projected = _project(geometries, view)
    else:
        projected = _clip_polygons(geometries, view, visible)
        shown = ~shapely.is_empty(projected)

    # The color scale comes from all rows, so that it does not change with the view
    cmap_used = cmap
    if fill.role == "categorical" and cmap is None:
        categories = list(np.unique(frame[fill.column].dropna()))
        colors = st.categorical_colors(categories)
        if colors is not None:
            cmap_used = dict(zip(categories, colors, strict=False))
    elif fill.role == "categorical" and not isinstance(cmap, Mapping):
        categories = list(np.unique(frame[fill.column].dropna()))
        frame = frame.copy()
        frame[fill.column] = frame[fill.column].astype("category").cat.set_categories(categories)
    elif fill.role is not None and (norm is None or isinstance(norm, str)):
        values = np.asarray(frame[fill.column], dtype=float)
        values = values[np.isfinite(values)]
        if len(values) and center is None and fill.role == "sequential":
            kwargs.setdefault("vmin", values.min())
            kwargs.setdefault("vmax", values.max())

    colors_by_row = fill.kwargs.get("facecolor")
    many = fill.role is None and colors_by_row is not None and not isinstance(colors_by_row, str)
    if many and np.asarray(colors_by_row).ndim == 2:
        fill.kwargs["facecolor"] = np.asarray(colors_by_row)[shown]

    layer = frame[shown].copy()
    layer[layer.geometry.name] = type(layer.geometry)(projected[shown], index=layer.index, crs=layer.crs)
    layer = layer.set_crs(None, allow_override=True)

    result = GlobePlotResult(ax=ax, view=view)
    zorder = kwargs.setdefault("zorder", 2 if points.any() else 1)
    if len(layer):
        if not points.any():
            # an edge in the color of the face closes the hairline between the parts of a region cut at 180
            kwargs.update(edgecolor="face", linewidth=0.2)
        else:
            # the edge color of the style is meant for polygon borders and would cover small dots
            kwargs.update(edgecolor="none" if edgecolor is None else edgecolor)
            if linewidth is not None:
                kwargs["linewidth"] = linewidth
        if fill.role == "categorical":  # beside the globe, which fills the axes
            legend_kwargs = {"loc": "center left", "bbox_to_anchor": (1.0, 0.5), **(legend_kwargs or {})}
        before = len(ax.collections)
        plot_fill(
            ax,
            layer,
            fill,
            st,
            cmap=cmap_used,
            default_cmap="viridis",
            norm=norm,
            center=center,
            legend=legend,
            legend_kwargs=legend_kwargs,
            legend_label=legend_label,
            categorical=categorical,
            kwargs=kwargs,
        )
        result.collections = list(ax.collections[before:])
    if not points.any():
        borders = _borders(geometries)
        if len(borders):
            color = edgecolor if edgecolor is not None else st.channel_value("edge", "#333333")
            width = linewidth if linewidth is not None else st.channel_value("linewidth", 0.3)
            result.outlines = [
                _draw_lines(ax, borders, view, visible, colors=color, linewidths=width, zorder=zorder + 0.1)
            ]
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    ax.set_aspect("equal")
    return result
