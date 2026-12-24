"""Landmarks and displacement coordinates drawn over the regions in the frames of an animation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import shapely

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from .style import PlotStyle

__all__ = ["COORDS", "LANDMARKS", "Overlay", "coords_style_of", "draw_geometries", "landmark_style_of"]

#: Kinds of overlays; a set of an overlay is keyed by ``(kind, name)``.
LANDMARKS = "landmarks"
COORDS = "coords"

_STYLE_KEYS = ("color", "facecolor", "edgecolor", "linewidth", "marker", "markersize", "alpha", "zorder")


def _merged(defaults: dict, given: Mapping[str, Any] | None, name: str) -> dict:
    unknown = set(given or ()) - set(_STYLE_KEYS)
    if unknown:
        raise ValueError(f"unknown keys {sorted(unknown)} in {name}; the keys are {_STYLE_KEYS}")
    return {**defaults, **(given or {})}


def landmark_style_of(style: PlotStyle, given: Mapping[str, Any] | None) -> dict:
    """The drawing arguments of landmarks: the defaults of *style*, updated with ``landmark_style`` of the call."""
    defaults = {"color": style.pick("highlight_color", "#d98200"), "markersize": 14, "linewidth": 1.2, "zorder": 2.8}
    return _merged(defaults, given, "landmark_style")


def coords_style_of(style: PlotStyle, given: Mapping[str, Any] | None) -> dict:
    """The drawing arguments of displacement coordinates: the defaults of *style*, updated with ``coords_style``."""
    defaults = {"color": style.pick("series_color", "#1a5276"), "markersize": 4, "zorder": 2.5}
    return _merged(defaults, given, "coords_style")


def draw_geometries(ax: Axes, geometries: Any, look: Mapping[str, Any]) -> list:
    """Draw points, lines and polygons on *ax* without changing its limits; returns the artists."""
    from matplotlib.collections import LineCollection, PatchCollection
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MplPath

    array = np.asarray(geometries, dtype=object)
    array = array[~(shapely.is_missing(array) | shapely.is_empty(array))]
    parts = shapely.get_parts(shapely.get_parts(array))
    dimensions = shapely.get_dimensions(parts)
    color = look["color"]
    edgecolor = look.get("edgecolor", color)
    shared = {"zorder": look["zorder"], "alpha": look.get("alpha")}
    artists: list = []

    polygons = parts[dimensions == 2]
    if len(polygons):
        patches = []
        for polygon in polygons:
            rings = [polygon.exterior, *polygon.interiors]
            patches.append(
                PathPatch(
                    MplPath.make_compound_path(*[MplPath(shapely.get_coordinates(r), closed=True) for r in rings])
                )
            )
        collection = PatchCollection(
            patches,
            facecolor=look.get("facecolor", "none"),
            edgecolor=edgecolor,
            linewidth=look.get("linewidth", 1.2),
            **shared,
        )
        artists.append(ax.add_collection(collection, autolim=False))

    lines = parts[dimensions == 1]
    if len(lines):
        segments = LineCollection(
            [shapely.get_coordinates(line) for line in lines],
            colors=edgecolor,
            linewidths=look.get("linewidth", 1.2),
            **shared,
        )
        artists.append(ax.add_collection(segments, autolim=False))

    xy = shapely.get_coordinates(parts[dimensions == 0])
    xy = xy[np.isfinite(xy).all(axis=1)]  # points behind the horizon of an orthographic view are not drawn
    if len(xy):
        artists.append(
            ax.scatter(
                xy[:, 0],
                xy[:, 1],
                s=look["markersize"],
                c=[look.get("facecolor", color)],
                marker=look.get("marker", "o"),
                linewidths=0,
                **shared,
            )
        )
    return artists


def _same_shape(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two sets have the same number of geometries with the same types and numbers of vertices."""
    return (
        len(a) == len(b)
        and np.array_equal(shapely.get_type_id(a), shapely.get_type_id(b))
        and np.array_equal(shapely.get_num_coordinates(a), shapely.get_num_coordinates(b))
    )


def _along_sphere(start: np.ndarray, end: np.ndarray, straight: np.ndarray, t: float) -> np.ndarray:
    """Vertices in the plane of the sphere at the fraction *t* of the shortest paths from *start* to *end*.

    *straight* is the straight interpolation in the plane; each longitude is taken in the turn closest to it.
    """
    from ._map import sphere
    from .geo_utils.plane import lonlat_to_plane, plane_to_lonlat

    a, b = sphere.from_lonlat(plane_to_lonlat(start)), sphere.from_lonlat(plane_to_lonlat(end))
    lonlat = sphere.to_lonlat(sphere.interpolate(a, b, np.full(len(a), t)))
    near = plane_to_lonlat(straight)[:, 0]
    lonlat[:, 0] += 360.0 * np.round((near - lonlat[:, 0]) / 360.0)
    return lonlat_to_plane(lonlat)


class Overlay:
    """The overlay sets of the keyframes of an animation, in the coordinates it interpolates in.

    Parameters
    ----------
    sets : dict
        ``(kind, name)`` to one geometry array per keyframe, None where the keyframe does not have the set.
    looks : dict
        Kind to the drawing arguments of its sets.
    source, view
        The coordinates of the geometries and of the axes, as for :func:`~carto_flow.geo_utils.view.frame_geometries`.
    sphere : bool
        The coordinates are the plane of the sphere; vertices move along the sphere between keyframes.
    """

    def __init__(
        self,
        sets: Mapping[tuple[str, str], Sequence[np.ndarray | None]],
        looks: Mapping[str, Mapping[str, Any]],
        source: Any = None,
        view: Any = None,
        sphere: bool = False,
    ) -> None:
        self.sets = dict(sets)
        self.looks = looks
        self.source = source
        self.view = view
        self.sphere = sphere
        self._artists: list = []

    def __bool__(self) -> bool:
        return bool(self.sets)

    def _blend(self, a: np.ndarray | None, b: np.ndarray | None, t: float) -> np.ndarray | None:
        if t <= 0:
            return a
        if t >= 1:
            return b
        if a is None or b is None or not _same_shape(a, b):
            return a if t < 0.5 else b
        start, end = shapely.get_coordinates(a), shapely.get_coordinates(b)
        xy = (1.0 - t) * start + t * end
        if self.sphere and len(xy):
            xy = _along_sphere(start, end, xy, t)
        return shapely.set_coordinates(a.copy(), xy)

    def _in_view(self, geometries: np.ndarray, convert: Callable[[np.ndarray], np.ndarray] | None = None) -> np.ndarray:
        if convert is not None:
            return convert(geometries)
        if self.view is None or self.source is None:
            return geometries
        from .geo_utils.view import frame_geometries

        out = geometries.copy()
        present = ~(shapely.is_missing(out) | shapely.is_empty(out))
        if present.any():
            out[present] = frame_geometries(out[present], self.source, self.view)
        return out

    def draw(
        self, ax: Axes, i: int, j: int, t: float, convert: Callable[[np.ndarray], np.ndarray] | None = None
    ) -> None:
        """Draw the sets at the fraction *t* between keyframes *i* and *j*, in place of those of the frame before.

        *convert* gives the coordinates of the axes where they differ from frame to frame.
        """
        for artist in self._artists:
            if artist in ax.collections:  # not removed with the axes
                artist.remove()
        self._artists = []
        for (kind, _), keyframes in self.sets.items():
            geometries = self._blend(keyframes[i], keyframes[j], t)
            if geometries is not None and len(geometries):
                self._artists += draw_geometries(ax, self._in_view(geometries, convert), self.looks[kind])

    def limits(self, limits: tuple) -> tuple:
        """``(xmin, ymin, xmax, ymax)`` widened to the overlays of all keyframes."""
        bounds = [np.asarray(limits, dtype=float)]
        for keyframes in self.sets.values():
            for geometries in keyframes:
                if geometries is None or not len(geometries):
                    continue
                xy = shapely.get_coordinates(self._in_view(geometries))
                xy = xy[np.isfinite(xy).all(axis=1)]
                if len(xy):
                    bounds.append(np.concatenate([xy.min(axis=0), xy.max(axis=0)]))
        stacked = np.array(bounds)
        return (*stacked[:, :2].min(axis=0), *stacked[:, 2:].max(axis=0))
