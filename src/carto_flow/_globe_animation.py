"""
Animations on a turning globe: :func:`animate_globe`.

The animation functions of the cartograms make the frames. They interpolate in the coordinates of the computation and
ask the active :class:`Globe` to convert each frame to its orthographic view and to draw what is behind the regions.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from numbers import Real
from typing import TYPE_CHECKING, Any

import numpy as np
import pyproj
import shapely
from numpy.typing import NDArray

from .geo_utils.sphere import _central_point, _unit_vectors
from .globe import _STEP, _borders, _graticule, _orthographic, _view_point, _visible_side
from .style import resolve_style

if TYPE_CHECKING:
    from collections.abc import Iterator

    from matplotlib.animation import FuncAnimation

__all__ = ["animate_globe"]

#: Longitudes and latitudes this close to a cut of the map are not drawn as borders. Wider than for ``plot_globe``:
#: regions cut at longitude 180 end slightly off the meridian.
_SEAM = 1e-5

_ACTIVE: ContextVar[Globe | None] = ContextVar("carto_flow_globe", default=None)


def active_globe() -> Globe | None:
    """The globe the animation being made is drawn on; None for a map."""
    return _ACTIVE.get()


@contextmanager
def _drawn_on(globe: Globe) -> Iterator[None]:
    token = _ACTIVE.set(globe)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def _places(view: Any) -> list | None:
    """The centers of the first and last frame of ``view``: one place, or a start and an end."""
    if view is None:
        return None
    if isinstance(view, (tuple, list)) and len(view) == 2 and not all(isinstance(v, Real) for v in view):
        return [_view_point(view[0]), _view_point(view[1])]
    return [_view_point(view)] * 2


class Globe:
    """The orthographic view of every frame of an animation, on a sphere of radius 1."""

    #: ``(xmin, ymin, xmax, ymax)`` of the axes.
    limits = (-1.02, -1.02, 1.02, 1.02)

    def __init__(
        self, view: Any, *, ocean: Any, graticule: float | None, edgecolor: Any, linewidth: float | None
    ) -> None:
        self.places = _places(view)
        self.ocean = ocean
        self.edgecolor = edgecolor
        self.linewidth = linewidth
        self.frames = 1
        self._borders: dict[int, NDArray] = {}
        self._visible: dict[tuple, Any] = {}
        self._artists: list = []
        lines = shapely.segmentize(np.array(_graticule(graticule), dtype=object), _STEP) if graticule else []
        self._graticule = _segments(lines)

    def start(self, frames: int, regions: Any, source: Any) -> None:
        """Set the number of frames, and center on the *regions* of the first one if no view was given."""
        if source is None:
            raise ValueError("animate_globe needs data with a coordinate system; set it with set_crs")
        self.frames = frames
        if self.places is None:
            self.places = [_central_point(_lonlat(regions, source))] * 2

    def view(self, frame: int) -> tuple[float, float]:
        """Longitude and latitude at the center of *frame*; the turn takes the shorter way around the earth."""
        (lon, lat), (end_lon, end_lat) = self.places  # type: ignore[misc]
        t = frame / max(1, self.frames - 1)
        return lon + t * ((end_lon - lon + 180.0) % 360.0 - 180.0), lat + t * (end_lat - lat)

    def draw(self, geometries: Any, frame: int, source: Any) -> NDArray:
        """Geometries in the coordinates *source*, in the view of *frame*.

        Polygons and lines are cut off at the horizon; points behind it have no finite coordinates.
        """
        return self._project(_lonlat(geometries, source), self.view(frame))

    def regions(self, geometries: Any, frame: int, source: Any) -> NDArray:
        """As :meth:`draw`, for the regions, whose borders :meth:`show` draws."""
        lonlat = _lonlat(geometries, source)
        view = self.view(frame)
        borders = _borders(shapely.segmentize(lonlat, _STEP), _SEAM)
        self._borders[frame] = _front(shapely.get_coordinates(borders).reshape(-1, 2, 2), view)
        return self._project(lonlat, view)

    def show(self, ax: Any, frame: int) -> None:
        """Draw the ocean, the graticule and the borders of *frame* in place of those of the frame before."""
        from matplotlib.collections import LineCollection
        from matplotlib.patches import Circle

        for artist in self._artists:
            if artist in ax.patches or artist in ax.collections:  # not removed with the axes
                artist.remove()
        st = resolve_style()
        color = st.pick("reference_facecolor", "#dde8f0") if self.ocean is None else self.ocean
        ocean = ax.add_patch(Circle((0, 0), 1.0, facecolor=color, edgecolor="#888888", linewidth=0.6, zorder=0))
        graticule = LineCollection(
            list(_front(self._graticule, self.view(frame))), colors="#999999", linewidths=0.3, zorder=0.5
        )
        borders = LineCollection(
            list(self._borders.get(frame, [])),
            colors=self.edgecolor,
            linewidths=self.linewidth,
            capstyle="round",
            zorder=1.5,
        )
        self._artists = [ocean, ax.add_collection(graticule, autolim=False), ax.add_collection(borders, autolim=False)]
        ax.set_xlim(self.limits[0], self.limits[2])
        ax.set_ylim(self.limits[1], self.limits[3])

    def _project(self, lonlat: NDArray, view: tuple[float, float]) -> NDArray:
        out = lonlat.copy()
        dimensions = shapely.get_dimensions(lonlat)
        points = dimensions == 0
        if points.any():
            out[points] = shapely.transform(out[points], lambda c: _hidden_as_nan(c, view))
        shapes = np.flatnonzero((dimensions > 0) & ~shapely.is_empty(lonlat))
        if not len(shapes):
            return out
        if view not in self._visible:
            visible = _visible_side(view)
            shapely.prepare(visible)
            self._visible[view] = visible
        visible = self._visible[view]
        dense = shapely.segmentize(lonlat[shapes], _STEP)
        inside = shapely.contains(visible, dense)
        out[shapes[inside]] = dense[inside]
        # only the shapes on the horizon need the costly intersection; those behind it are left empty
        crossing = ~inside & shapely.intersects(visible, dense)
        cut = np.full(len(shapes), shapely.Polygon(), dtype=object)
        cut[crossing] = shapely.intersection(shapely.make_valid(dense[crossing]), visible)
        for i, geometry in zip(shapes[~inside], cut[~inside], strict=True):
            parts = shapely.get_parts(shapely.get_parts(geometry))
            parts = parts[(shapely.get_dimensions(parts) == dimensions[i]) & ~shapely.is_empty(parts)]
            if dimensions[i] == 2:
                out[i] = shapely.multipolygons(parts) if len(parts) else shapely.Polygon()
            else:
                out[i] = shapely.multilinestrings(parts) if len(parts) else shapely.LineString()
        out[shapes] = shapely.transform(out[shapes], lambda c: _orthographic(c, view))
        return out


def _lonlat(geometries: Any, source: Any) -> NDArray:
    from .geo_utils.view import frame_geometries

    return frame_geometries(geometries, source, pyproj.CRS.from_epsg(4326))


def _hidden_as_nan(coordinates: NDArray, view: tuple[float, float]) -> NDArray:
    front = (_unit_vectors(coordinates[:, 0], coordinates[:, 1]) @ _unit_vectors(*np.atleast_2d(view).T)[0]) > 0.0
    return np.where(front[:, None], _orthographic(coordinates, view), np.nan)


def _segments(lines: Any) -> NDArray:
    """The segments of lines as an array of shape (segments, 2, 2)."""
    coordinates, line = shapely.get_coordinates(np.asarray(lines, dtype=object), return_index=True)
    same = line[1:] == line[:-1]
    return np.stack([coordinates[:-1][same], coordinates[1:][same]], axis=1)


def _front(segments: NDArray, view: tuple[float, float]) -> NDArray:
    """The segments with both ends on the near side, in the view.

    Segments are at most 1 degree long, so leaving out those on the horizon is not visible at the edge of the globe.
    """
    if not len(segments):
        return segments
    ends = segments.reshape(-1, 2)
    front = (_unit_vectors(ends[:, 0], ends[:, 1]) @ _unit_vectors(*np.atleast_2d(view).T)[0]) > 0.0
    keep = front.reshape(-1, 2).all(axis=1)
    return _orthographic(segments[keep].reshape(-1, 2), view).reshape(-1, 2, 2)


def animate_globe(
    data: Any,
    view: Any = None,
    *,
    ocean: Any = None,
    graticule: float | None = 30.0,
    edgecolor: Any = None,
    linewidth: float | None = None,
    figsize: tuple[float, float] = (7, 7),
    **kwargs: Any,
) -> FuncAnimation:
    """Animate a cartogram on a globe, seen from a fixed or a turning point of view.

    Parameters
    ----------
    data : Cartogram, VoronoiCartogram or list
        A flow cartogram with snapshots (:func:`~carto_flow.flow_cartogram.animation.animate_morph_history`), a
        Voronoi cartogram with a recorded history (:func:`~carto_flow.voronoi_cartogram.animation.animate_voronoi_history`),
        or keyframes (:func:`~carto_flow.flow_cartogram.animation.animate_geometry_keyframes`). The data needs a
        coordinate system.
    view : place or (place, place), optional
        The point of the earth at the center of the view, or a start and an end to turn between. A place is
        ``(longitude, latitude)``, or a geometry, GeoSeries or GeoDataFrame to center on, as for
        :func:`~carto_flow.globe.plot_globe`. A turn goes the shorter way around the earth, at constant speed, from the
        first frame to the last; longitude and latitude change evenly. Defaults to the middle of the first frame.
    ocean : color, optional
        Color of the globe behind the regions.
    graticule : float or None, default 30
        Spacing of the meridians and parallels in degrees; None draws none.
    edgecolor, linewidth : optional
        Borders of the regions. Defaults to those of the style.
    figsize : tuple, default (7, 7)
        Figure size.
    **kwargs
        Arguments of the animation function for ``data``, such as ``duration``, ``fps``, ``facecolor``, ``legend``,
        ``style``, ``show_landmarks``, or ``cell_kwargs`` of a Voronoi cartogram. ``projection`` is not accepted. A
        Voronoi animation has one frame per recorded iteration.

    Returns
    -------
    matplotlib.animation.FuncAnimation
        Save it with :func:`~carto_flow.flow_cartogram.animation.save_animation`.

    Raises
    ------
    ValueError
        For data without a coordinate system, and for ``projection``.

    Examples
    --------
    >>> from carto_flow import animate_globe
    >>> anim = animate_globe(cartogram, view=((-100, 40), (20, 30)), duration=4.0)
    >>> anim.save("globe.gif")  # doctest: +SKIP
    """
    from .flow_cartogram.animation import animate_geometry_keyframes, animate_morph_history
    from .voronoi_cartogram.animation import animate_voronoi_history
    from .voronoi_cartogram.result import VoronoiCartogram

    if "projection" in kwargs:
        raise ValueError("animate_globe draws an orthographic view; set it with view, not projection")
    st = resolve_style(kwargs.get("style"))
    fill = st.channel_value("fill", "steelblue")
    if edgecolor is None:
        edgecolor = st.channel_value("edge", "#333333")
    if linewidth is None:
        linewidth = st.channel_value("linewidth", 0.3)
    with st.rc_context():
        globe = Globe(view, ocean=ocean, graticule=graticule, edgecolor=edgecolor, linewidth=linewidth)
    # an edge in the color of the face closes the hairline between the parts of a region cut at longitude 180
    seamless = {"edgecolor": "face", "linewidth": 0.2}
    with _drawn_on(globe):
        if isinstance(data, VoronoiCartogram):
            cells = {"facecolor": fill, "alpha": 1.0, **(kwargs.pop("cell_kwargs", None) or {}), **seamless}
            return animate_voronoi_history(data, figsize=figsize, projection="EPSG:4326", cell_kwargs=cells, **kwargs)
        animate = animate_geometry_keyframes if isinstance(data, (list, tuple)) else animate_morph_history
        if kwargs.get("facecolor") is None:
            kwargs["facecolor"] = fill
        kwargs.update(seamless, show_axes=False)
        return animate(data, figsize=figsize, projection="EPSG:4326", **kwargs)
