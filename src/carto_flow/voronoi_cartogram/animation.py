"""Animation utilities for Voronoi cartogram results.

Functions
---------
animate_voronoi_history
    Animate Lloyd relaxation through per-iteration snapshots.
save_animation
    Save a matplotlib animation to file (GIF, MP4, etc.).

Examples
--------
>>> from carto_flow.voronoi_cartogram import create_voronoi_cartogram, VoronoiOptions
>>> from carto_flow.voronoi_cartogram.animation import animate_voronoi_history, save_animation
>>> options = VoronoiOptions(record_history=True, record_cells=True, n_iter=50)
>>> result = create_voronoi_cartogram(gdf, options=options)
>>> anim = animate_voronoi_history(result, fps=10)
>>> save_animation(anim, "voronoi.gif", fps=10)  # doctest: +SKIP
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .._globe_animation import active_globe
from .._overlays import LANDMARKS, Overlay, landmark_style_of
from .._plot_params import deprecated_params
from ..style import PlotStyle, rc_wrapped, resolve_style

if TYPE_CHECKING:
    from matplotlib.animation import FuncAnimation

    from .result import VoronoiCartogram

__all__ = [
    "animate_voronoi_history",
    "save_animation",
]


@deprecated_params(cell_kwargs="cell_style", point_kwargs="point_style")
def animate_voronoi_history(
    result: VoronoiCartogram,
    *,
    show_cells: bool = True,
    show_points: bool = True,
    show_convergence_title: bool = True,
    cell_kwargs: dict | None = None,
    point_kwargs: dict | None = None,
    figsize: tuple[float, float] = (8, 6),
    fps: int = 15,
    repeat: bool = True,
    style: Any = None,
    projection: Any = "auto",
    show_landmarks: bool = True,
    landmark_style: dict | None = None,
) -> FuncAnimation:
    """Animate Lloyd relaxation through per-iteration snapshots.

    Requires ``VoronoiOptions(record_history=True)`` when running
    :func:`~carto_flow.voronoi_cartogram.create_voronoi_cartogram`.  Set
    ``record_cells=True`` to also animate cell polygons.

    Parameters
    ----------
    result : VoronoiCartogram
        The cartogram with a populated :attr:`~VoronoiCartogram.history`.
    show_cells : bool
        Animate cell polygons if they were recorded (``record_cells=True``).
        Falls back to point scatter only when cells are unavailable.
        Default ``True``.
    show_points : bool
        Overlay generator point positions.  Default ``True``.
    show_convergence_title : bool
        Include iteration number and largest step in the title.  Default ``True``.
    projection : "auto", None or CRS, optional
        Coordinates of the axes. ``"auto"`` (default) is an equal-area projection: the one the result was computed
        in, or Equal Earth for a result computed on the sphere. None is the coordinate system of the input. Areas
        are proportional on screen only in an equal-area system.
    show_landmarks : bool
        Draw the landmarks of the result, placed in the cells of each iteration. Needs recorded cells
        (``record_cells=True``). Sets whose name starts with an underscore are not drawn. Default ``True``.
    landmark_style : dict or None
        Drawing of the landmarks: ``color``, ``linewidth``, ``markersize`` and ``marker`` of points, ``facecolor``
        (polygons are outlines by default), ``edgecolor``, ``alpha`` and ``zorder``. The default color is the
        ``highlight_color`` of the style.
    cell_kwargs : dict or None
        Styling for cell polygons, merged over defaults (the colors of ``style="classic"``)
        ``{"facecolor": "#d0e4f7", "edgecolor": "#1a5276", "linewidth": 0.4, "alpha": 0.7}``.
        The ``edge`` and ``linewidth`` channels of ``style`` replace the edge color and width where they differ from
        those of the built-in styles.
        All keys forwarded to ``GeoDataFrame.plot()``.
    point_kwargs : dict or None
        Styling for generator points, merged over defaults (the colors of ``style="classic"``)
        ``{"s": 14, "c": "#e74c3c", "zorder": 3, "linewidths": 0}``.
        All keys forwarded to ``ax.scatter()``.
    figsize : tuple of float
        Figure size.
    fps : int
        Frames per second (used as a hint for the interval; pass to
        ``save_animation`` separately to control output fps).
    repeat : bool
        Whether the animation loops.  Default ``True``.
    style : PlotStyle or str, optional
        Style of the animation (default: the style of the block or session, else ``"default"``).

    Returns
    -------
    matplotlib.animation.FuncAnimation

    Raises
    ------
    RuntimeError
        If ``result.history`` is ``None`` (history was not recorded).
    """
    import geopandas as gpd
    import matplotlib.pyplot as plt
    import shapely
    from matplotlib.animation import FuncAnimation

    from ..geo_utils.view import frame_geometries

    if result.history is None:
        raise RuntimeError("result.history is None — re-run with VoronoiOptions(record_history=True)")

    snapshots = list(result.history)
    if not snapshots:
        raise RuntimeError("result.history is empty — no snapshots were recorded")

    source_crs, view = result._view(projection)

    globe = active_globe()
    if globe is not None:
        globe.start(len(snapshots), result.cells, source_crs)

    def in_view(geometries: Any, frame: int) -> np.ndarray:
        if globe is not None:
            return globe.draw(geometries, frame, source_crs)
        return frame_geometries(geometries, source_crs, view)

    def positions_in_view(snap: Any, frame: int) -> np.ndarray:
        points = in_view(shapely.points(snap.positions), frame)
        xy = shapely.get_coordinates(points)
        # points behind the horizon of an orthographic view are not drawn
        return np.where(np.isfinite(xy), xy, np.nan)

    st = resolve_style(style)

    # Merge style defaults
    _cell_kw: dict = {
        "facecolor": st.pick("reference_facecolor", "#d0e4f7"),
        "edgecolor": _own_channel(st, "edge", st.pick("series_color", "#1a5276")),
        "linewidth": _own_channel(st, "linewidth", 0.4),
        "alpha": 0.7,
        **(cell_kwargs or {}),
    }
    _pt_kw: dict = {
        "s": 14,
        "c": st.pick("accent_color", "#e74c3c"),
        "zorder": 3,
        "linewidths": 0,
        **(point_kwargs or {}),
    }

    # Determine whether cell animation is possible
    has_cells = show_cells and any(s.cells is not None for s in snapshots)

    look = landmark_style_of(st, landmark_style)
    overlay = _landmark_overlay(result, snapshots, look, source_crs, view) if show_landmarks else None
    if globe is not None:
        x_min, y_min, x_max, y_max = globe.limits
        pad_x = pad_y = 0.0
    else:
        # Axis limits: the points and cells of all snapshots, and the final cells, which cover the outline of the
        # map also where cells were not recorded; plus a small margin
        all_pos = np.vstack([positions_in_view(s, i) for i, s in enumerate(snapshots)])
        every_cells = [result.cells, *(s.cells for s in snapshots if s.cells is not None)]
        corners = np.array([shapely.total_bounds(in_view(cells, i)) for i, cells in enumerate(every_cells)])
        all_pos = np.vstack([all_pos, corners[:, :2], corners[:, 2:]])
        x_min, y_min = np.nanmin(all_pos, axis=0)
        x_max, y_max = np.nanmax(all_pos, axis=0)
        if overlay:
            x_min, y_min, x_max, y_max = overlay.limits((x_min, y_min, x_max, y_max))
        pad_x = (x_max - x_min) * 0.05 or 1.0
        pad_y = (y_max - y_min) * 0.05 or 1.0

    with st.rc_context():
        fig, ax = plt.subplots(figsize=figsize)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(x_min - pad_x, x_max + pad_x)
    ax.set_ylim(y_min - pad_y, y_max + pad_y)

    # Get CRS from source GDF if available
    if globe is not None:
        crs = None  # the axes are in the coordinates of the view, which have no system
    else:
        crs = view if view is not None else getattr(getattr(result, "_source_gdf", None), "crs", None)

    def _draw_frame(frame: int) -> None:
        snap = snapshots[frame]
        # Clear the cells and points of the frame before; the axes hold nothing else
        for coll in list(ax.collections):
            coll.remove()

        # Draw cells
        if has_cells and snap.cells is not None:
            if globe is None:
                cells = in_view(snap.cells, frame)
            else:
                cells = globe.regions(snap.cells, frame, source_crs)
                cells = cells[~shapely.is_empty(cells)]
            gdf_cells = gpd.GeoDataFrame(geometry=list(cells), crs=crs)
            if not gdf_cells.is_empty.all():
                gdf_cells.plot(ax=ax, **_cell_kw)

        # Draw / update scatter
        if show_points:
            positions = positions_in_view(snap, frame)
            ax.scatter(positions[:, 0], positions[:, 1], **_pt_kw)

        if globe is not None:
            globe.show(ax, frame)

        if overlay:
            convert = None if globe is None else partial(globe.draw, source=source_crs, frame=frame)
            overlay.draw(ax, frame, frame, 0.0, convert)

        # Title
        if show_convergence_title:
            step = "" if np.isnan(snap.max_step) else f"  —  largest step = {snap.max_step:.3g}"
            ax.set_title(f"Iteration {snap.iteration}{step}", fontsize=10)

    # Draw first frame immediately so the figure is not blank
    with st.rc_context():
        _draw_frame(0)

    def _update(frame_idx: int) -> None:
        _draw_frame(frame_idx)

    interval_ms = max(1, round(1000 / fps))
    anim = FuncAnimation(
        fig,
        rc_wrapped(st, _update),
        frames=len(snapshots),
        interval=interval_ms,
        repeat=repeat,
        blit=False,
    )
    return anim


def _own_channel(style: PlotStyle, channel: str, default: Any) -> Any:
    """The value of a channel of *style* if it is not that of a built-in style, else *default*.

    The edges of the cells are in the series color unless a style asks for others.
    """
    value = style.channel_value(channel)
    builtin = {PlotStyle.default().channel_value(channel), PlotStyle.dark().channel_value(channel)}
    return default if value is None or value in builtin else value


def _landmark_overlay(result: VoronoiCartogram, snapshots: list, look: dict, source: Any, view: Any) -> Overlay | None:
    """The landmarks of *result* placed in the cells of each snapshot; None without landmarks or recorded cells."""
    from ..geo_utils.landmark_sets import is_transient, set_slices

    sets = result._source_landmarks
    if sets is None or result._source_gdf is None or all(s.cells is None for s in snapshots):
        return None
    slices = {name: rows for name, rows in set_slices(sets).items() if not is_transient(name)}
    frames: dict = {(LANDMARKS, name): [] for name in slices}
    for snap in snapshots:
        placed = None if snap.cells is None else np.asarray(result._placed_in(list(snap.cells))[1], dtype=object)
        for name, rows in slices.items():
            frames[LANDMARKS, name].append(None if placed is None else placed[rows])
    return Overlay(frames, {LANDMARKS: look}, source, view)


def save_animation(
    anim: FuncAnimation,
    path: str | Path,
    *,
    fps: int = 15,
    dpi: int = 100,
    writer: str | None = None,
    **kwargs: Any,
) -> None:
    """Save a matplotlib animation to file.

    Parameters
    ----------
    anim : FuncAnimation
        The animation to save (e.g. from :func:`animate_voronoi_history`).
    path : str or Path
        Output path.  The format is inferred from the file extension:
        ``.gif`` uses Pillow, ``.mp4`` / ``.mov`` use ffmpeg,
        ``.html`` produces an HTML widget.
    fps : int
        Frames per second.  Default ``15``.
    dpi : int
        Dots per inch.  Default ``100``.
    writer : str or None
        Explicit matplotlib writer name (e.g. ``"pillow"``, ``"ffmpeg"``).
        ``None`` (default) infers from the file extension.
    **kwargs
        Additional keyword arguments forwarded to
        ``FuncAnimation.save()``.
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if writer is None:
        if suffix == ".gif":
            writer = "pillow"
        elif suffix in (".mp4", ".mov", ".avi"):
            writer = "ffmpeg"
        elif suffix == ".html":
            writer = "html"
        # else: let matplotlib decide

    save_kwargs: dict = {"fps": fps, "dpi": dpi}
    if writer is not None:
        save_kwargs["writer"] = writer
    save_kwargs.update(kwargs)
    # The saved frames have the surface of the figure (the style's), not the default white of the writer
    savefig_kwargs = dict(save_kwargs.get("savefig_kwargs") or {})
    savefig_kwargs.setdefault("facecolor", anim._fig.get_facecolor())  # type: ignore[attr-defined]
    save_kwargs["savefig_kwargs"] = savefig_kwargs

    anim.save(str(path), **save_kwargs)
