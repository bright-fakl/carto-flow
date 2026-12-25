"""
Globe views of cartograms.

:func:`plot_globe` draws any result, or any GeoDataFrame, in an orthographic view: the earth as seen from far away.
The coordinates are converted to longitude and latitude, the parts on the far side are cut off, and the cuts of
polygons at longitude 180 are not drawn as borders.

:func:`to_globe_html` writes one HTML file that draws a cartogram on a globe with d3-geo. The reader can turn the
globe by dragging, zoom with the wheel and read the values of a region by pointing at it. The file holds the data; the
d3 library is loaded from a public CDN, so showing the file needs network access.
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyproj
import shapely
from matplotlib import colormaps
from matplotlib.colors import Colormap, ListedColormap, Normalize, to_hex
from numpy.typing import NDArray

from ._fill import fill_plan, plot_fill
from .geo_utils.sphere import _central_point, _mean_direction, _unit_vectors, to_lonlat
from .style import _si, resolve_style, styled

if TYPE_CHECKING:
    import geopandas as gpd
    from matplotlib.axes import Axes

__all__ = ["GlobeHTML", "GlobePlotResult", "orthographic", "plot_globe", "to_globe_html"]

#: Longest edge in degrees. Longer edges are curves in the orthographic view, and d3 joins vertices by great circles,
#: which leave parallels.
_STEP = 1.0
#: Angle in radians from the view point to the outline of the visible side, just inside the horizon.
_HORIZON = 0.999 * np.pi / 2
#: Longitudes and latitudes this close to ±180 or ±90 lie on a cut of the map.
_ON_CUT = 1e-7
_BUILTINS = {"errors_pct": "_morph_error_pct", "density": "_morph_density"}
#: Shortest mean of the unit vectors of the parts of geometries that gives a center to view them from.
_MIN_MEAN_LENGTH = 0.1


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


def _view_point(view: Any) -> tuple[float, float]:
    """Longitude and latitude at the center of a view given as such a pair or as geometries to center on."""
    import geopandas as gpd
    from shapely.geometry.base import BaseGeometry

    if isinstance(view, BaseGeometry):
        view = gpd.GeoSeries([view])
    if not isinstance(view, (gpd.GeoDataFrame, gpd.GeoSeries)):
        lon, lat = float(view[0]), float(view[1])
        if not -90.0 <= lat <= 90.0:
            raise ValueError(f"the latitude of view must be in [-90, 90], got {lat}")
        return lon, lat

    geometries = np.asarray(view.geometry.values, dtype=object)
    present = ~(shapely.is_missing(geometries) | shapely.is_empty(geometries))
    if not present.any():
        raise ValueError("view has no geometry to center on")
    view = view[present]
    if view.crs is not None and view.crs.is_projected:
        view = _lonlat(view)
    geometries = np.asarray(view.geometry.values, dtype=object)
    if view.crs is None and np.abs(shapely.total_bounds(geometries)[[1, 3]]).max() > 90.0:
        raise ValueError("view has no coordinate system and is not in longitude and latitude; set it with set_crs")

    # more than half of the sphere, from the area in the cylindrical equal-area map of the unit sphere
    covered = shapely.union_all(shapely.make_valid(shapely.segmentize(geometries, _STEP)))
    covered = shapely.transform(covered, lambda c: np.column_stack([np.radians(c[:, 0]), np.sin(np.radians(c[:, 1]))]))
    mean = _mean_direction(geometries)
    if covered.area > 2.0 * np.pi or mean is None or np.linalg.norm(mean) < _MIN_MEAN_LENGTH:
        raise ValueError(
            "the geometries of view have no center: they cover most of the earth or lie on opposite sides of it; "
            "pass view as (longitude, latitude)"
        )
    return _central_point(geometries)


def orthographic(center: Any) -> pyproj.CRS:
    """The coordinate system of a view of the earth from far away, centered on a point or on geometries.

    Pass it as ``projection`` to a plot function to draw a map as a globe. The far side of the earth has no place in
    it: shapes are cut off at the horizon, and points and labels behind it are not drawn.

    Parameters
    ----------
    center : (longitude, latitude), geometry, GeoSeries or GeoDataFrame
        The point at the center, as ``view`` of :func:`~carto_flow.globe.plot_globe`.

    Returns
    -------
    pyproj.CRS
        An orthographic projection of a sphere, in meters.

    Raises
    ------
    ValueError
        For no geometry, and for geometries without a center, as those that cover more than half of the earth. A plot
        function raises it when all its shapes are behind the horizon.

    Examples
    --------
    >>> from carto_flow import orthographic
    >>> from carto_flow.data import load_world
    >>> world = load_world()
    >>> kenya = orthographic(world[world.name == "Kenya"])
    >>> _ = cartogram.plot(projection=orthographic((-95, 40)))
    """
    lon, lat = _view_point(center)
    return pyproj.CRS.from_proj4(f"+proj=ortho +lat_0={lat} +lon_0={lon} +R=6371000 +units=m +no_defs")


def _graticule(spacing: float) -> list:
    """Meridians and parallels every *spacing* degrees, in longitude and latitude."""
    meridians = [
        shapely.LineString([(lon, lat) for lat in np.arange(-90.0, 90.5, 1.0)])
        for lon in np.arange(-180.0, 180.0, spacing)
    ]
    return meridians + [
        shapely.LineString([(lon, lat) for lon in np.arange(-180.0, 180.5, 1.0)])
        for lat in np.arange(-90.0 + spacing, 90.0, spacing)
    ]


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
    visible = shapely.make_valid(to_lonlat(disk, crs, densify=50_000))
    # the conversion leaves parts that share a meridian, which would cut the clipped shapes in two along it
    return shapely.union_all(shapely.get_parts(visible), grid_size=1e-9)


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


def _borders(geometries: NDArray, tolerance: float = _ON_CUT) -> NDArray:
    """The ring segments of polygons that are not cuts of the map at longitude ±180 or at a pole."""
    present = geometries[~(shapely.is_missing(geometries) | shapely.is_empty(geometries))]
    rings = shapely.get_rings(shapely.get_parts(present))
    coordinates, ring = shapely.get_coordinates(rings, return_index=True)
    if not len(coordinates):
        return np.empty(0, dtype=object)
    start, end = coordinates[:-1], coordinates[1:]
    cut = np.zeros(len(start), dtype=bool)
    for axis, limit in ((0, 180.0), (1, 90.0)):
        cut |= (np.abs(np.abs(start[:, axis]) - limit) < tolerance) & (
            np.abs(start[:, axis] - end[:, axis]) < tolerance
        )
    point = (start == end).all(axis=1)  # a region without area is a ring of equal points
    keep = (ring[1:] == ring[:-1]) & ~cut & ~point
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
        _draw_lines(ax, _graticule(graticule), view, visible, colors="#999999", linewidths=0.3, zorder=0.5)
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    ax.set_aspect("equal")
    ax.set_axis_off()


@styled
def plot_globe(
    data: Any,
    facecolor: Any = None,
    *,
    view: Any = None,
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
    view : (longitude, latitude), geometry, GeoSeries or GeoDataFrame, optional
        The point of the earth at the center of the view, or geometries to center the view on, such as one country
        of a world map: their center on the sphere, weighted by the size of their parts. Geometries without a
        coordinate system are taken as longitude and latitude. ``ValueError`` is raised for no geometry and for
        geometries without a center, as those that cover more than half of the earth. Defaults to the middle of the
        data, or to the view of ``ax`` if it already holds a globe.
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
        Axes to draw on. A second call on the same axes adds a layer above the earlier ones, for example points over regions.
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
    >>> _ = plot_globe(cartogram, "pop_est", view=(20, 10))

    Center the view on a country:

    >>> from carto_flow.data import load_world
    >>> world = load_world()
    >>> _ = plot_globe(cartogram, "pop_est", view=world[world.name == "Kenya"])
    """
    import matplotlib.pyplot as plt

    st = resolve_style()
    frame = _lonlat(data)
    geometries = np.asarray(frame.geometry.values, dtype=object)
    drawn_on = getattr(ax, "_carto_globe_view", None)
    if view is None:
        view = drawn_on or _central_point(geometries)
    else:
        view = _view_point(view)
        if drawn_on is not None and view != drawn_on:
            raise ValueError(f"ax already holds a globe seen from {drawn_on}; use that view or other axes")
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
    elif fill.role not in (None, "categorical") and (norm is None or isinstance(norm, str)):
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
    # one zorder for every layer and its borders: matplotlib then draws them in the order they were added
    zorder = kwargs.setdefault("zorder", 1)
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
            result.outlines = [_draw_lines(ax, borders, view, visible, colors=color, linewidths=width, zorder=zorder)]
    ax.set_xlim(-1.02, 1.02)
    ax.set_ylim(-1.02, 1.02)
    ax.set_aspect("equal")
    return result


_D3_URL = "https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"
_D3_HASH = "sha384-CjloA8y00+1SDAUkjs099PVfnY2KmDC2BZnws9kh8D/lX1s46w6EPhpXdqMfjK6i"
#: Coordinates are rounded to this many degrees (about 1 km) to keep the file small.
_PRECISION = 0.01


class GlobeHTML(str):
    """The HTML page of a globe. A notebook shows it inline."""

    __slots__ = ()

    def _repr_html_(self) -> str:
        return (
            f'<iframe srcdoc="{html.escape(self, quote=True)}" width="100%" height="620" '
            'style="border:0" sandbox="allow-scripts"></iframe>'
        )


def to_globe_html(
    data: Any,
    path: str | Path | None = None,
    facecolor: Any = None,
    *,
    view: Any = None,
    cmap: Any = None,
    norm: Any = None,
    center: float | None = None,
    categorical: bool | None = None,
    legend: bool = True,
    legend_label: str | None = None,
    tooltip: str | Sequence[str] | None = None,
    title: str | None = None,
    edgecolor: Any = None,
    linewidth: float | None = None,
    ocean: Any = None,
    graticule: float | None = 30.0,
    style: Any = None,
) -> GlobeHTML:
    """Make an HTML page with a globe of a cartogram or a GeoDataFrame that can be turned and zoomed.

    Parameters
    ----------
    data : GeoDataFrame, GeoSeries or result
        Polygons or points with a coordinate system, or a cartogram result with ``to_geodataframe()``. The active
        geometry column is drawn.
    path : str or Path, optional
        File to write the page to.
    facecolor : str, array-like, or None
        Fill, as for :func:`~carto_flow.globe.plot_globe`.
    view : (longitude, latitude), geometry, GeoSeries or GeoDataFrame, optional
        The center when the page opens, as for :func:`~carto_flow.globe.plot_globe`. Defaults to the middle of the
        data.
    cmap, norm, center, categorical, legend, legend_label
        As in the other plot functions.
    tooltip : str or sequence of str, optional
        Columns shown when pointing at a region. Defaults to the first text column and the column of the fill.
    title : str, optional
        Heading of the page.
    edgecolor, linewidth, ocean, graticule : optional
        As for :func:`~carto_flow.globe.plot_globe`.
    style : PlotStyle or str, optional
        Style of the colors (default: the style of the block or session).

    Returns
    -------
    GlobeHTML
        The page as a string, which a notebook shows inline.

    Examples
    --------
    >>> from carto_flow import to_globe_html
    >>> _ = to_globe_html(cartogram, "globe.html", "pop_est", norm="log")
    """
    st = resolve_style(style)
    frame = _lonlat(data)
    geometries = np.asarray(frame.geometry.values, dtype=object)
    view = _central_point(geometries) if view is None else _view_point(view)

    columns = frame.columns
    geometry_name = frame.geometry.name
    frame, fill = fill_plan(
        frame,
        facecolor,
        categorical,
        center,
        builtins={name: column for name, column in _BUILTINS.items() if column in columns},
        diverging=("_morph_error_pct",),
        labels={"_morph_error_pct": "area error (%)", "_morph_density": "density"},
        none_kwargs={"facecolor": st.channel_value("fill", "steelblue")},
        stacklevel=3,
    )
    colors, guide = _colors(frame, fill, st, cmap, norm, center)
    if not legend:
        guide = None
    elif guide is not None:
        guide["label"] = legend_label if legend_label is not None else fill.label

    names = _tooltip_columns(frame, tooltip, fill.column, geometry_name)
    features = []
    for row, (geometry, color) in enumerate(zip(geometries, colors, strict=True)):
        shape = _shape(geometry)
        if shape is None:
            continue
        values = [[name, _text(frame[column].iloc[row])] for column, name in names]
        features.append({"type": "Feature", "geometry": shape, "properties": {"color": color, "values": values}})

    features = _merge_points(features)

    borders = _borders(geometries)
    if len(borders):
        lines = shapely.segmentize(shapely.line_merge(shapely.multilinestrings(borders)), _STEP)
        parts = [shapely.get_coordinates(line).round(2).tolist() for line in shapely.get_parts(lines)]
        border_shape = {"type": "MultiLineString", "coordinates": parts}
    else:
        border_shape = None

    rc = st.rc_params()
    settings: dict[str, Any] = {
        "view": [round(view[0], 3), round(view[1], 3)],
        "ocean": to_hex(st.pick("reference_facecolor", "#dde8f0") if ocean is None else ocean),
        "edge": to_hex(edgecolor if edgecolor is not None else st.channel_value("edge", "#333333")),
        "width": float(linewidth if linewidth is not None else st.channel_value("linewidth", 0.5)),
        "graticule": graticule or 0,
        "page": to_hex(rc.get("figure.facecolor", "white")),
        "text": to_hex(rc.get("text.color", "black")),
        "guide": guide,
        "title": title or "",
    }
    page = GlobeHTML(
        _PAGE.replace("__TITLE__", html.escape(title or "Globe"))
        .replace("__D3_URL__", _D3_URL)
        .replace("__D3_HASH__", _D3_HASH)
        .replace("__SETTINGS__", _embed(settings))
        .replace("__FEATURES__", _embed({"type": "FeatureCollection", "features": features}))
        .replace("__BORDERS__", _embed(border_shape))
    )
    if path is not None:
        Path(path).write_text(page, encoding="utf-8")
    return page


def _merge_points(features: list[dict]) -> list[dict]:
    """One feature for all points with the same color and values, which keeps a dot map small."""
    merged: dict[str, dict] = {}
    out = []
    for feature in features:
        if feature["geometry"]["type"] != "MultiPoint":
            out.append(feature)
            continue
        key = json.dumps(feature["properties"])
        if key in merged:
            merged[key]["geometry"]["coordinates"] += feature["geometry"]["coordinates"]
        else:
            merged[key] = feature
            out.append(feature)
    return out


def _embed(value: Any) -> str:
    """*value* as JSON that is safe inside a script element."""
    return json.dumps(value, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def _shape(geometry: Any) -> dict | None:
    """GeoJSON geometry in the form d3 expects: clockwise outer rings, short edges."""
    if geometry is None or geometry.is_empty:
        return None
    if geometry.geom_type in ("Point", "MultiPoint"):
        coordinates = shapely.get_coordinates(geometry).round(2).tolist()
        return {"type": "MultiPoint", "coordinates": coordinates}
    parts = shapely.get_parts(
        shapely.set_precision(shapely.segmentize(shapely.make_valid(geometry), _STEP), _PRECISION)
    )
    polygons = []
    for part in shapely.get_parts(parts):
        # d3 reads a ring without area as one that covers the whole sphere
        if part.geom_type != "Polygon" or not part.area > _PRECISION**2:
            continue
        part = shapely.orient_polygons(part, exterior_cw=True)
        rings = [part.exterior, *part.interiors]
        polygons.append([
            shapely.get_coordinates(ring).round(2).tolist()
            for ring in rings
            if shapely.Polygon(ring).area > _PRECISION**2
        ])
    return {"type": "MultiPolygon", "coordinates": polygons} if polygons else None


def _text(value: Any) -> str:
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return f"{value:,}"
    return str(value)


def _tooltip_columns(frame: Any, tooltip: Any, filled: str | None, geometry_name: str) -> list[tuple[str, str]]:
    """The (column, name) pairs of the values shown for a region."""
    import pandas as pd

    if tooltip is None:
        names = [
            c
            for c in frame.columns
            if c != geometry_name
            and not str(c).startswith("_")
            and (pd.api.types.is_string_dtype(frame[c]) or frame[c].dtype == object)
        ][:1]
        if filled is not None and filled != "_facecolor" and filled not in names:
            names.append(filled)
    else:
        names = [tooltip] if isinstance(tooltip, str) else list(tooltip)
        missing = [c for c in names if c not in frame.columns]
        if missing:
            raise ValueError(f"tooltip columns not in the data: {missing}")
    shown = {"_morph_error_pct": "area error (%)", "_morph_density": "density"}
    return [(c, shown.get(c, str(c))) for c in names]


def _colormap(cmap: Any) -> Colormap:
    return cmap if isinstance(cmap, Colormap) else colormaps[cmap]


def _colors(
    frame: Any, fill: Any, st: Any, cmap: Any, norm: Any, center: float | None
) -> tuple[list[str], dict | None]:
    """One color per row, and the content of the legend."""
    n = len(frame)
    if fill.role is None:
        color = fill.kwargs.get("facecolor", "steelblue")
        if not isinstance(color, str) and np.asarray(color).ndim == 2:
            return [to_hex(c) for c in color], None
        return [to_hex(color)] * n, None

    column = frame[fill.column]
    if fill.role == "categorical":
        categories = list(np.unique(column.dropna()))
        if isinstance(cmap, Mapping):
            from .style import Palettes, PlotStyle

            palette = PlotStyle(palettes=Palettes(categorical=dict(cmap))).categorical_colors(categories)
        elif cmap is None:
            palette = st.categorical_colors(categories)
        else:
            palette = None
        if palette is None:
            listed = _colormap(cmap if cmap is not None else "tab10")
            if isinstance(listed, ListedColormap):
                palette = [to_hex(listed(i % listed.N)) for i in range(len(categories))]
            else:
                palette = [to_hex(listed(i / max(len(categories) - 1, 1))) for i in range(len(categories))]
        by_category = {c: to_hex(color) for c, color in zip(categories, palette, strict=False)}
        guide = {"kind": "categories", "items": [[str(c), by_category[c]] for c in categories]}
        return [by_category.get(v, "#bbbbbb") for v in column], guide

    values = np.asarray(column, dtype=float)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return ["#bbbbbb"] * n, None
    scale = st.resolve_norm(norm, fill.role, values, center=center)
    if scale is None:
        scale = Normalize(finite.min(), finite.max())
    colormap = _colormap(cmap if cmap is not None else (st.colormap(fill.role) or "viridis"))
    colors = [to_hex(colormap(scale(v))) if np.isfinite(v) else "#bbbbbb" for v in values]
    stops = np.linspace(0.0, 1.0, 11)
    guide = {
        "kind": "colorbar",
        "stops": [to_hex(colormap(t)) for t in stops],
        "ticks": [_si(float(scale.inverse(t))) for t in (0.0, 0.5, 1.0)],
    }
    return colors, guide


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  html, body { margin: 0; height: 100%; font: 14px system-ui, sans-serif; }
  canvas { display: block; width: 100%; height: 100%; cursor: grab; touch-action: none; }
  #title, #legend, #tip { position: fixed; }
  #title { top: 10px; left: 12px; font-size: 17px; }
  #legend { left: 12px; bottom: 12px; }
  #legend .item span { display: inline-block; width: 12px; height: 12px; margin-right: 6px; }
  #legend { min-width: 220px; }
  #bar { width: 220px; height: 12px; }
  #ticks { display: flex; justify-content: space-between; width: 220px; }
  #tip { display: none; pointer-events: none; padding: 4px 8px; border-radius: 4px; background: #222; color: #fff; }
  #error { padding: 20px; }
</style>
</head>
<body>
<canvas id="globe"></canvas>
<div id="title"></div>
<div id="legend"></div>
<div id="tip"></div>
<script src="__D3_URL__" integrity="__D3_HASH__" crossorigin="anonymous"></script>
<script>
"use strict";
const settings = __SETTINGS__;
const data = __FEATURES__;
const borders = __BORDERS__;
document.body.style.background = settings.page;
document.body.style.color = settings.text;
if (typeof d3 === "undefined") {
  document.body.innerHTML = '<p id="error">This globe needs the d3 library from cdn.jsdelivr.net, which did not load.</p>';
} else {
  draw();
}

function element(parent, tag, text) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  parent.appendChild(node);
  return node;
}

function legend() {
  const guide = settings.guide, box = document.getElementById("legend");
  document.getElementById("title").textContent = settings.title;
  if (!guide) return;
  if (guide.label) element(box, "div", guide.label);
  if (guide.kind === "categories") {
    for (const [name, color] of guide.items) {
      const row = element(box, "div");
      row.className = "item";
      element(row, "span").style.background = color;
      row.appendChild(document.createTextNode(name));
    }
  } else {
    const bar = element(box, "div");
    bar.id = "bar";
    bar.style.background = "linear-gradient(to right," + guide.stops.join(",") + ")";
    const ticks = element(box, "div");
    ticks.id = "ticks";
    for (const tick of guide.ticks) element(ticks, "span", tick);
  }
}

function draw() {
  legend();
  const canvas = document.getElementById("globe"), context = canvas.getContext("2d");
  const tip = document.getElementById("tip");
  const projection = d3.geoOrthographic().clipAngle(90).rotate([-settings.view[0], -settings.view[1]]);
  const path = d3.geoPath(projection, context).pointRadius(2);
  const graticule = settings.graticule ? d3.geoGraticule().step([settings.graticule, settings.graticule])() : null;
  const sphere = {type: "Sphere"};
  let width = 0, height = 0, zoom = 1, pending = false;

  function paint(object, fill, stroke, lineWidth) {
    context.beginPath();
    path(object);
    if (fill) { context.fillStyle = fill; context.fill(); }
    if (stroke) { context.strokeStyle = stroke; context.lineWidth = lineWidth; context.stroke(); }
  }

  function render() {
    pending = false;
    context.clearRect(0, 0, width, height);
    paint(sphere, settings.ocean, null, 0);
    if (graticule) paint(graticule, null, "rgba(128,128,128,0.5)", 0.5);
    for (const feature of data.features) {
      const color = feature.properties.color;
      const points = feature.geometry.type === "MultiPoint";
      // a stroke in the fill color closes the hairline between the parts of a region cut at longitude 180
      paint(feature, color, points ? null : color, 0.5);
    }
    if (borders) paint(borders, null, settings.edge, settings.width);
    paint(sphere, null, "#888", 1);
  }

  function redraw() {
    if (!pending) { pending = true; requestAnimationFrame(render); }
  }

  function resize() {
    const ratio = window.devicePixelRatio || 1;
    width = canvas.clientWidth;
    height = canvas.clientHeight;
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    projection.translate([width / 2, height / 2]).scale(zoom * 0.47 * Math.min(width, height));
    redraw();
  }

  function find(x, y) {
    const radius = projection.scale();
    if (Math.hypot(x - width / 2, y - height / 2) > radius) return null;
    const at = projection.invert([x, y]);
    for (let i = data.features.length - 1; i >= 0; i--) {
      const feature = data.features[i];
      if (feature.geometry.type === "MultiPoint") {
        for (const point of feature.geometry.coordinates) {
          const p = projection(point);
          if (d3.geoDistance(point, at) < Math.PI / 2 && Math.hypot(p[0] - x, p[1] - y) < 5) return feature;
        }
      } else if (d3.geoContains(feature, at)) {
        return feature;
      }
    }
    return null;
  }

  function show(event) {
    const feature = find(event.offsetX, event.offsetY);
    if (!feature || !feature.properties.values.length) { tip.style.display = "none"; return; }
    tip.textContent = "";
    for (const [name, value] of feature.properties.values) element(tip, "div", name + ": " + value);
    tip.style.display = "block";
    tip.style.left = event.clientX + 12 + "px";
    tip.style.top = event.clientY + 12 + "px";
  }

  d3.select(canvas).call(d3.drag().on("drag", (event) => {
    const angle = 60 / projection.scale();
    const [lambda, phi] = projection.rotate();
    projection.rotate([lambda + event.dx * angle, Math.max(-90, Math.min(90, phi - event.dy * angle))]);
    tip.style.display = "none";
    redraw();
  }));
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    zoom = Math.max(0.5, Math.min(20, zoom * Math.exp(-event.deltaY * 0.0015)));
    resize();
  }, {passive: false});
  canvas.addEventListener("pointermove", show);
  canvas.addEventListener("pointerleave", () => { tip.style.display = "none"; });
  window.addEventListener("resize", resize);
  resize();
}
</script>
</body>
</html>
"""
