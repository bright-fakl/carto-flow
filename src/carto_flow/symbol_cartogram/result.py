"""Result container for symbol cartogram operations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from .._plot_params import deprecated_params
from ..style import styled
from .status import SymbolCartogramStatus

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import geopandas as gpd
    import matplotlib.pyplot as plt

    from .layouts import LayoutResult
    from .plot_results import SymbolsPlotResult, TilingPlotResult
    from .styling import Styling


def _center_on_sphere(region: Any, crs: Any) -> Any:
    """The centroid of a region in longitude and latitude, taken in the projection centered on it."""
    import shapely

    from ..geo_utils.local import local_projection
    from ..geo_utils.sphere import ellipsoid_parameters

    projection, flat = local_projection(region, ellipsoid_parameters(crs))
    return shapely.Point(projection(flat.centroid.x, flat.centroid.y, inverse=True))


@dataclass
class SymbolCartogram:
    """Rendered symbol cartogram ready for visualization and export.

    Supports the layout-styling separation pattern with layout_result and
    styling fields for the new API.

    Attributes
    ----------
    symbols : gpd.GeoDataFrame
        GeoDataFrame containing symbol geometries with columns:
        - geometry: Symbol polygon (circle/square/hexagon)
        - _symbol_x, _symbol_y: Symbol center position
        - _symbol_size: Symbol size (radius for circles, half-side for squares)
        - _displacement: Distance from original centroid to symbol center
        - original_index: Index in original GeoDataFrame

    landmarks : dict of str to GeoDataFrame or None
        Copies of the sets of the ``landmarks`` argument with each landmark placed in the symbol of its region. The
        positions are approximate. None without the argument.

    status : SymbolCartogramStatus
        Computation status (CONVERGED, COMPLETED, ORIGINAL)

    placement_metrics : dict
        Placement quality metrics:
        - displacement_mean: Mean distance from original centroid
        - displacement_max: Maximum displacement
        - displacement_std: Standard deviation of displacement
        - n_skipped: Number of geometries skipped due to null values

    layout_result : LayoutResult | None
        Immutable layout result (new API). Contains canonical symbol, transforms,
        preprocessing data, algorithm metrics, and simulation history.

    styling : Styling | None
        Styling configuration used (new API).

    Private Attributes
    ------------------
    _source_gdf : gpd.GeoDataFrame | None
        Reference to original input GeoDataFrame (for attribute merging).
        Only set when created via create_symbol_cartogram() with the original gdf.
    _valid_mask : np.ndarray | None
        Boolean mask indicating which rows had valid (non-null) values.

    """

    # Core results
    symbols: gpd.GeoDataFrame
    status: SymbolCartogramStatus = field(default_factory=lambda: SymbolCartogramStatus.COMPLETED)
    placement_metrics: dict[str, Any] = field(default_factory=dict)

    # New API fields (layout-styling separation)
    layout_result: LayoutResult | None = field(default=None, repr=False)
    styling: Styling | None = field(default=None, repr=False)

    # Source reference (not shown in repr) - for attribute merging
    _source_gdf: Any | None = field(default=None, repr=False)
    _valid_mask: NDArray[np.bool_] | None = field(default=None, repr=False)

    landmarks: Any | None = field(default=None, repr=False)
    _source_landmarks: Any | None = field(default=None, repr=False)

    def _place_landmarks(self) -> None:
        """Set :attr:`landmarks` from the source landmarks and the present symbols."""
        import shapely

        from ..geo_utils.landmark_sets import join_geometries, landmark_sets_to_lonlat, split_geometries
        from ..geo_utils.landmarks import place_landmarks
        from ..geo_utils.sphere import to_lonlat
        from ..geo_utils.sphere_landmarks import place_landmarks_on_sphere

        source, regions = self._source_landmarks, self._source_gdf
        if source is None or regions is None:
            return
        if self._valid_mask is not None:
            regions = regions.loc[self._valid_mask]
        crs = self.symbols.crs
        here = source
        sphere = self.projection == "sphere"
        if sphere:  # the symbols are in longitude and latitude
            regions = to_lonlat(regions) if regions.crs.is_projected else regions.to_crs(crs)
            here = landmark_sets_to_lonlat(source, crs)
        elif crs is not None and regions.crs is not None:
            regions = regions.to_crs(crs)
            here = {name: frame.to_crs(crs) for name, frame in source.items()}
        shapes = np.asarray(self.symbols.geometry.values, dtype=object)
        owner = np.asarray(self.symbols["original_index"])
        # A region without a symbol (no tiles) keeps its landmarks at its centroid
        targets = [
            shapely.union_all(shapes[owner == i])
            if (owner == i).any()
            else (_center_on_sphere(region, crs) if sphere else region.centroid)
            for i, region in enumerate(regions.geometry)
        ]
        if sphere:
            placed = place_landmarks_on_sphere(join_geometries(here), regions.geometry, targets, crs)
        else:
            placed = place_landmarks(join_geometries(here), list(regions.geometry), targets)
        self.landmarks = {name: self._in_input_crs(frame) for name, frame in split_geometries(here, placed).items()}

    def restyle(
        self,
        styling: Styling | None = None,
        *,
        size: str | None = None,
        size_scale: Literal["sqrt", "linear", "log"] | None = None,
        size_reference: Literal["max", "mean"] | float | None = None,
        size_clip: bool | None = None,
        spacing: float | None = None,
        **kwargs,
    ) -> SymbolCartogram:
        """Create a NEW cartogram with different styling, symbol sizes or gap.

        Requires that the cartogram was created using the new API
        (with layout_result stored).

        Parameters
        ----------
        styling : Styling or None
            Pre-configured Styling object. If None, creates from kwargs; with no kwargs but with one of the size or
            gap arguments, the present styling is kept.
        size : str, optional
            Column of the data to size the symbols by, as in :func:`create_symbol_cartogram`. This argument and the
            four below are for tile cartograms: ``layout="tiles"`` and :meth:`from_tilegram`.
        size_scale : {"sqrt", "linear", "log"}, optional
            As in :func:`create_symbol_cartogram`.
        size_reference : {"max", "mean"} or float, optional
            As in :func:`create_symbol_cartogram`.
        size_clip : bool, optional
            As in :func:`create_symbol_cartogram`.
        spacing : float, optional
            Gap between the symbols, between 0 and 1, as in ``TileLayout(spacing=...)``.
        **kwargs
            Convenience kwargs for simple cases (symbol, scale, etc.)
            Creates a temporary Styling object internally.

        Returns
        -------
        SymbolCartogram
            New cartogram with updated styling.

        Raises
        ------
        ValueError
            If layout_result is not available (legacy cartogram). For the size and gap arguments also if the layout is
            not a tile layout, the column is missing or has a null value, or the cartogram lacks the data.

        Notes
        -----
        A size or gap argument replaces the earlier setting and the others stay; an argument cannot be unset. The tiles
        of every region stay. With ``pre_scale=True``, or ``point_shapes="disk"`` for points, the sizes also shaped
        the arrangement when the cartogram was created: it still reflects the settings of that time, and creating the
        cartogram again with other settings may place the tiles differently.

        Examples
        --------
        >>> # Other sizes and a wider gap on the same tiles (tile cartograms)
        >>> resized = tiles.restyle(size="population", spacing=0.1)  # doctest: +SKIP

        >>> # Restyle with different symbol
        >>> new_cartogram = cartogram.restyle(symbol="hexagon")

        >>> # Restyle with Styling object
        >>> from carto_flow.symbol_cartogram import Styling
        >>> styling = Styling().set_symbol("hexagon").transform(scale=0.9)
        >>> new_cartogram = cartogram.restyle(styling)

        """
        if self.layout_result is None:
            raise ValueError(
                "Cannot restyle: layout_result not available. "
                "This cartogram was created using the legacy API. "
                "Use create_layout() + style() for the new API.",
            )

        from .styling import Styling

        layout_result = self.layout_result
        settings: dict[str, Any] = {
            "size": size,
            "size_scale": size_scale,
            "size_reference": size_reference,
            "size_clip": size_clip,
            "spacing": spacing,
        }
        if any(value is not None for value in settings.values()):
            from ._resize import _resize

            layout_result = _resize(layout_result, self._source_gdf, self._valid_mask, **settings)
            if styling is None and not kwargs:
                styling = self.styling
        if styling is None:
            styling = Styling(**kwargs)
        new_cartogram = styling.apply(layout_result)
        # Preserve source_gdf reference for attribute merging
        new_cartogram._source_gdf = self._source_gdf
        new_cartogram._valid_mask = self._valid_mask
        new_cartogram._source_landmarks = self._source_landmarks
        new_cartogram._place_landmarks()
        return new_cartogram

    @deprecated_params(assigned_facecolor="assigned_color", unassigned_facecolor="unassigned_color")
    @styled
    def plot_tiling(
        self,
        ax: plt.Axes | None = None,
        show_symbols: bool = True,
        show_assigned: bool = True,
        show_unassigned: bool = True,
        assigned_facecolor: str | None = None,
        unassigned_facecolor: str | None = None,
        tile_edgecolor: str | None = None,
        tile_linewidth: float | None = None,
        tile_alpha: float | None = None,
        **kwargs,
    ) -> TilingPlotResult:
        """Visualize the tiling grid underlying a tile layout.

        Delegates to ``layout_result.plot_tiling()``; further keyword arguments
        (for example ``show_allowed`` for a tile result) are passed on.
        ``projection``, as in :meth:`plot`, applies to the tiles and the symbols.
        Raises ``TypeError`` if the layout does not use a tiling.
        """
        from .layouts.layout_result import TileLayoutResult

        if not isinstance(self.layout_result, TileLayoutResult):
            raise TypeError("plot_tiling() requires a tile layout result.")
        return self.layout_result.plot_tiling(
            cartogram=self,
            ax=ax,
            show_symbols=show_symbols,
            show_assigned=show_assigned,
            show_unassigned=show_unassigned,
            assigned_facecolor=assigned_facecolor,
            unassigned_facecolor=unassigned_facecolor,
            tile_edgecolor=tile_edgecolor,
            tile_linewidth=tile_linewidth,
            tile_alpha=tile_alpha,
            **kwargs,
        )

    @deprecated_params(
        _both="new",
        facecolor="column",
        legend_kwargs="legend_kwds",
        edge_legend_kwargs="edge_legend_kwds",
        hatch_legend_kwargs="hatch_legend_kwds",
        linewidth_legend_kwargs="linewidth_legend_kwds",
        alpha_legend_kwargs="alpha_legend_kwds",
        label_legend_kwargs="label_legend_kwds",
        labels="label",
    )
    def plot(
        self,
        facecolor: Any = None,
        cmap: Any = None,
        norm: Any | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        legend: bool = True,
        legend_kwargs: dict[str, Any] | None = None,
        ax: plt.Axes | None = None,
        figsize: tuple[float, float] = (10, 8),
        source_gdf: Any | None = None,
        alpha: Any = None,
        alpha_range: tuple[float, float] | None = None,
        alpha_norm: Any = None,
        edgecolor: Any = None,
        edge_cmap: str | dict[str, Any] | None = None,
        linewidth: Any = None,
        linewidth_range: tuple[float, float] | None = None,
        linewidth_norm: Any = None,
        hatch: Any = None,
        hatch_map: dict[str, str] | None = None,
        # Legend
        edge_legend: bool = True,
        edge_legend_kwargs: dict[str, Any] | None = None,
        hatch_legend: bool = True,
        hatch_legend_kwargs: dict[str, Any] | None = None,
        linewidth_legend: bool = True,
        linewidth_legend_kwargs: dict[str, Any] | None = None,
        alpha_legend: bool = True,
        alpha_legend_kwargs: dict[str, Any] | None = None,
        # Labels
        labels: Any = None,
        label_color: Any = None,
        label_cmap: str | dict[str, Any] | None = None,
        label_legend: bool = True,
        label_legend_kwargs: dict[str, Any] | None = None,
        label_fontsize: Any = None,
        label_fontsize_range: tuple[float, float] | None = None,
        label_fontsize_norm: Any = None,
        label_kwargs: dict[str, Any] | None = None,
        title: str | None = None,
        zorder: int = 1,
        center: float | None = None,
        categorical: bool | None = None,
        style: Any = None,
        projection: Any = "auto",
    ) -> SymbolsPlotResult:
        """Plot the symbol cartogram with per-symbol visual styling.

        Every visual property can be set **globally** (scalar / color string),
        **data-driven** (column name → automatic mapping), or
        **per-symbol** (list / NumPy array, one value per symbol).

        Parameters
        ----------
        cmap : str or dict
            Colormap for data-driven *facecolor*.  Pass a **colormap name**
            string for numeric columns (e.g. ``"viridis"``, ``"plasma"``), or
            a **dict** of ``{category: color}`` for categorical columns
            (e.g. ``{"Europe": "#2ca02c", "Africa": "#d62728"}``).
            Unspecified categories take the categorical colors of the style,
            else ``"tab10"``. Defaults to the sequential palette of the style
            (the diverging palette with *center*), else ``"viridis"``.
        norm : matplotlib Normalize, optional
            Custom normalization for the color mapping.
        vmin, vmax : float, optional
            Explicit data limits for the colormap normalization.
        legend : bool
            Display a colorbar (numeric) or patch legend (categorical) when
            *facecolor* is data-driven.  Default ``True``.
        legend_kwargs : dict, optional
            Extra keyword arguments forwarded to ``Figure.colorbar()``
            (numeric columns) or ``Axes.legend()`` (categorical columns).
            Use ``"title"`` or ``"label"`` to label the legend.
        ax : plt.Axes, optional
            Axes to draw on.  A new figure is created when ``None``.
        figsize : tuple
            Figure size when a new figure is created.  Default ``(10, 8)``.
        source_gdf : gpd.GeoDataFrame, optional
            External GeoDataFrame for column lookups (highest priority).
            Useful when the column you want to map is not stored on the
            cartogram's own ``symbols`` table.
        facecolor : color, column name, or array-like, optional
            Symbol fill color.  Accepts:

            * A matplotlib color string (``"steelblue"``).
            * A **column name** → numeric: mapped via *cmap* / *norm*;
              categorical: auto-assigned from the ``"tab10"`` palette
              (pass a dict to *cmap* to override specific categories).
            * A 1-D numeric array → mapped via *cmap* / *norm*.
            * An ``(n, 3)`` or ``(n, 4)`` float array (RGB / RGBA).
            * A list of color strings or RGBA tuples.

            Defaults to ``"steelblue"`` when ``None``.
        alpha : float, column name, or array-like, optional
            Symbol opacity (0 = transparent, 1 = opaque).  A column name is
            spread over *alpha_range* (see *alpha_norm*).  Defaults to the alpha of the
            style, else ``0.9``.
        alpha_range : (float, float)
            ``(min, max)`` alpha range for column-driven transparency.
            Defaults to the range of the alpha channel of the style, else ``(0.2, 1.0)``.
        alpha_norm : str or Normalize, optional
            How a column of *alpha* is spread over *alpha_range*: ``"linear"``, ``"sqrt"``, ``"log"`` (positive data),
            ``"auto"`` (log when the data spans more than a decade), ``"rank"`` (equal steps for equal numbers of
            symbols) or a ``Normalize`` instance. Defaults to the scale of the alpha channel of the style, else linear.
        edgecolor : color, column name, or array-like, optional
            Symbol edge color.  Same forms as *facecolor*.
            Defaults to the edge color of the style, else ``"none"`` (no visible border); when *linewidth* is
            data-driven or *hatch* is set, the stroke color of the style, else ``"black"``.
        edge_cmap : str or dict, optional
            Colormap for edge color column mapping.  Accepts the same forms
            as *cmap* (string name for numeric, dict for categorical).
            Falls back to *cmap* (string only) when ``None``.
        linewidth : float, column name, or array-like, optional
            Edge line width.  A column name is linearly interpolated into
            *linewidth_range*.  Defaults to the line width of the style, else
            ``0.5``.
        linewidth_range : (float, float)
            ``(min, max)`` linewidth range for column-driven widths.
            Defaults to the range of the linewidth channel of the style, else
            ``(0.5, 3.0)``.
        linewidth_norm : str or Normalize, optional
            How a column of *linewidth* is spread over *linewidth_range*: ``"linear"``, ``"sqrt"``, ``"log"`` (positive data),
            ``"auto"`` (log when the data spans more than a decade), ``"rank"`` (equal steps for equal numbers of
            symbols) or a ``Normalize`` instance. Defaults to the scale of the linewidth channel of the style, else linear.
        hatch : str, column name, or sequence, optional
            Fill hatching.  A matplotlib hatch pattern string (``"///"``) is
            applied globally; a column name maps each category to a pattern
            from *hatch_map* or the default cycle; a list / array applies
            per-symbol patterns.

            .. note::
                Hatching is only visible when *edgecolor* is not ``"none"``.
        hatch_map : dict, optional
            Per-category hatch overrides when *hatch* is a column name.
            Example: ``{"urban": "///", "rural": "..."}``.
        edge_legend : bool
            Show a separate legend for *edgecolor* when it is data-driven from
            a different column than *facecolor*.  Default ``True``.
        edge_legend_kwargs : dict, optional
            Same as *legend_kwargs* but for the edge-color legend.
        hatch_legend : bool
            Show a patch legend for the hatch ↔ category mapping when *hatch*
            is a column name.  No effect for global patterns or lists.
            Default ``True``.
        hatch_legend_kwargs : dict, optional
            ``Axes.legend()`` kwargs for the hatch legend, plus an optional
            nested ``"patch_kw"`` dict controlling legend-patch appearance.
        linewidth_legend : bool
            Show a discrete line-sample legend when *linewidth* is data-driven.
            Displays ~5 representative values as gray lines of increasing
            thickness.  Default ``True``.
        linewidth_legend_kwargs : dict, optional
            ``Axes.legend()`` kwargs for the linewidth legend.
            Use ``"title"`` to override the legend title.
        alpha_legend : bool
            Show a colorbar for *alpha* when it is data-driven and *facecolor*
            is a constant color.  The colorbar displays the constant color
            ramping from transparent to opaque across the data range.
            Default ``True``.
        alpha_legend_kwargs : dict, optional
            Extra keyword arguments forwarded to ``Figure.colorbar()``.
            Use ``"title"`` to override the colorbar label.
        labels : str, column name, or sequence, optional
            Per-symbol text labels.  A column name uses the string
            representation of each value; a list / array provides explicit
            strings.
        label_color : color, column name, or array-like, optional
            Text color for labels.  Accepts the same forms as *facecolor*.
            Defaults to the text color of the style, else black.
        label_cmap : str or dict, optional
            Colormap for data-driven *label_color*.  Accepts the same forms
            as *cmap*.  Defaults to *cmap* (string only) when ``None``.
        label_fontsize : float, column name, or array-like, optional
            Label font size.  A column name is linearly interpolated into
            *label_fontsize_range*.  Defaults to the annotation size of the style,
            else ``8``.
        label_fontsize_range : (float, float)
            ``(min, max)`` font-size range for column-driven sizing.
            Defaults to the range of the label channel of the style, else
            ``(6.0, 14.0)``.
        label_fontsize_norm : str or Normalize, optional
            How a column of *label_fontsize* is spread over *label_fontsize_range*: ``"linear"``, ``"sqrt"``, ``"log"`` (positive data),
            ``"auto"`` (log when the data spans more than a decade), ``"rank"`` (equal steps for equal numbers of
            symbols) or a ``Normalize`` instance. Defaults to the scale of the label channel of the style, else linear.
        label_kwargs : dict, optional
            Extra keyword arguments forwarded to ``Axes.text()`` for every
            label (e.g. ``{"fontweight": "bold"}``).
        title : str, optional
            Axes title.
        zorder : int
            Matplotlib drawing order.  Default ``1``.
        center : float, optional
            Treat numeric data-driven colors as diverging around this value (the diverging palette of the style,
            symmetric around the center).
        categorical : bool, optional
            Force (True) or prevent (False) the categorical treatment of a data-driven color; by default the data
            type decides.
        style : PlotStyle or str, optional
            Style of the plot (default: the style of the block or session, else ``"default"``).

        projection : "auto", None or CRS, optional
            Coordinates of the axes. ``"auto"`` (default) is an equal-area projection: the one of the computation, or
            Equal Earth for symbols on the sphere. None is the coordinate system of the input.

        Returns
        -------
        SymbolsPlotResult
            Result with the axes and captured artists (collections, labels,
            colorbars, legends).  Access the axes via ``result.ax``.

        Examples
        --------
        >>> # Backward-compatible usage
        >>> _ = result.plot(column="pop_est", cmap="YlOrRd")

        >>> # Global style
        >>> _ = result.plot(facecolor="steelblue", edgecolor="white", linewidth=0.8)

        >>> # Data-driven fill → automatic colorbar
        >>> _ = result.plot(facecolor="gdp_per_capita", cmap="plasma")

        >>> # Categorical fill with qualitative palette
        >>> _ = result.plot(facecolor="continent")

        >>> # Per-symbol alpha driven by a data column
        >>> _ = result.plot(facecolor="#4C72B0", alpha="pop_est", alpha_range=(0.3, 1.0))

        >>> # Hatching by category (needs visible edge color)
        >>> _ = result.plot(facecolor="none", edgecolor="black", linewidth=0.5,
        ...             hatch="region",
        ...             hatch_map={"A": "///", "B": "...", "C": "xxx"})

        >>> # Explicit per-symbol color array
        >>> import numpy as np
        >>> colors = np.random.rand(len(result.symbols), 4)
        >>> _ = result.plot(facecolor=colors, legend=False)

        >>> # Data-driven edge color → second legend auto-added
        >>> _ = result.plot(facecolor="steelblue", edgecolor="region")

        >>> # Labels from a column
        >>> _ = result.plot(facecolor="pop_est", label="name")

        >>> # Labels with column-driven color and size
        >>> _ = result.plot(facecolor="steelblue",
        ...             label="iso_a3",
        ...             label_color="region",
        ...             label_fontsize="pop_est",
        ...             label_fontsize_range=(6, 12))

        """
        from .visualization import plot_symbols

        shown, source_gdf = self._view(projection, source_gdf)

        return plot_symbols(
            shown,
            ax=ax,
            figsize=figsize,
            source_gdf=source_gdf,
            facecolor=facecolor,
            cmap=cmap,
            norm=norm,
            vmin=vmin,
            vmax=vmax,
            alpha=alpha,
            alpha_range=alpha_range,
            alpha_norm=alpha_norm,
            edgecolor=edgecolor,
            edge_cmap=edge_cmap,
            linewidth=linewidth,
            linewidth_range=linewidth_range,
            linewidth_norm=linewidth_norm,
            hatch=hatch,
            hatch_map=hatch_map,
            legend=legend,
            legend_kwargs=legend_kwargs,
            edge_legend=edge_legend,
            edge_legend_kwargs=edge_legend_kwargs,
            hatch_legend=hatch_legend,
            hatch_legend_kwargs=hatch_legend_kwargs,
            linewidth_legend=linewidth_legend,
            linewidth_legend_kwargs=linewidth_legend_kwargs,
            alpha_legend=alpha_legend,
            alpha_legend_kwargs=alpha_legend_kwargs,
            labels=labels,
            label_color=label_color,
            label_cmap=label_cmap,
            label_legend=label_legend,
            label_legend_kwargs=label_legend_kwargs,
            label_fontsize=label_fontsize,
            label_fontsize_range=label_fontsize_range,
            label_fontsize_norm=label_fontsize_norm,
            label_kwargs=label_kwargs,
            zorder=zorder,
            title=title,
            center=center,
            categorical=categorical,
            style=style,
        )

    @property
    def projection(self) -> Any:
        """What the symbols were placed in: ``"sphere"``, a CRS, or None for data without a coordinate system.

        :attr:`symbols` is in these coordinates (longitude and latitude on the sphere).
        """
        if self.layout_result is not None and self.layout_result.projection == "sphere":
            return "sphere"
        return self.symbols.crs

    def _in_input_crs(self, frame: Any) -> Any:
        """A frame in the coordinates of :attr:`symbols`, in the coordinate system of the input."""
        import pyproj

        from ..geo_utils.projection import Resolution

        if self.layout_result is None or self.layout_result.input_crs is None or frame.crs is None:
            return frame
        resolution = Resolution(self.projection == "sphere", frame.crs, pyproj.CRS(self.layout_result.input_crs))
        if resolution.sphere:  # longitude and latitude
            input_crs = pyproj.CRS(self.layout_result.input_crs)
            if input_crs.is_geographic:
                return frame
            from ..geo_utils.reprojection import to_input

            return to_input(frame, input_crs)
        return frame.set_geometry(resolution.backward(frame.geometry), crs=resolution.input_crs)

    def _view_target(self, projection: Any) -> Any:
        """The coordinate system of the axes for a ``projection`` argument, or None without a coordinate system."""
        import pyproj

        from ..geo_utils.view import view_crs

        crs = self.symbols.crs
        if crs is None:
            return None
        input_crs = None if self.layout_result is None else self.layout_result.input_crs
        return view_crs(projection, self.projection, crs if input_crs is None else pyproj.CRS(input_crs))

    def _view(self, projection: Any, source_gdf: Any) -> tuple[SymbolCartogram, Any]:
        """This cartogram and *source_gdf* in the coordinates of a plot."""
        import dataclasses

        from ..geo_utils.view import view_frame, view_geometries

        crs = self.symbols.crs
        view = self._view_target(projection)
        if view is None or view == crs:
            return self, source_gdf
        symbols = view_frame(self.symbols, view)
        if "_symbol_x" in symbols.columns:
            import shapely

            centers = shapely.points(symbols[["_symbol_x", "_symbol_y"]].to_numpy(dtype=float))
            xy = shapely.get_coordinates(view_geometries(centers, crs, view))
            symbols["_symbol_x"], symbols["_symbol_y"] = xy[:, 0], xy[:, 1]
        shown = dataclasses.replace(self, symbols=symbols, _source_gdf=view_frame(self._source_gdf, view))
        return shown, view_frame(source_gdf, view)

    def to_geodataframe(
        self,
        source_gdf: gpd.GeoDataFrame | None = None,
        level: Literal["tile", "group"] = "tile",
    ) -> gpd.GeoDataFrame:
        """Export symbols as GeoDataFrame with original attributes.

        Parameters
        ----------
        source_gdf : gpd.GeoDataFrame, optional
            Original GeoDataFrame to merge attributes from. If None, uses
            the stored reference from creation time (if available).
        level : str
            ``"tile"`` (default): one row per symbol tile, joined to source
            rows via original_index.
            ``"group"``: one row per group (requires group_by was used);
            returns union geometry and tile_count per group. Attribute
            columns come from the group's first source row.

        Returns
        -------
        gpd.GeoDataFrame
            Symbol geometries with original data columns, in the coordinate system of the input. The index is that
            of the input: a row with several tiles has its label on every tile, and a group that of its first row.

        """
        import geopandas as gpd
        from shapely.ops import unary_union

        if level == "group":
            if "group_index" not in self.symbols.columns:
                raise ValueError("level='group' requires group_by or tile_count to have been set.")
            gdf_src = source_gdf if source_gdf is not None else self._source_gdf
            valid_source = (
                gdf_src.loc[self._valid_mask] if (gdf_src is not None and self._valid_mask is not None) else gdf_src
            )
            group_column = np.asarray(self.symbols["group_index"])
            source_column = (
                np.asarray(self.symbols["original_index"])
                if "original_index" in self.symbols.columns
                else np.arange(len(self.symbols))
            )
            rows = []
            first_rows = []
            for g_id in np.unique(group_column):
                mask = group_column == g_id
                geom = unary_union(self.symbols.geometry[mask].values)
                row: dict = {
                    "group_index": int(g_id),
                    "geometry": geom,
                    "tile_count": int(mask.sum()),
                }
                if valid_source is not None:
                    first = int(source_column[mask].min())
                    first_rows.append(first)
                    src_row = valid_source.iloc[first]
                    for col in valid_source.columns:
                        if col != valid_source.geometry.name:
                            row[col] = src_row[col]
                rows.append(row)
            index = None if valid_source is None else valid_source.index[first_rows]
            return self._in_input_crs(gpd.GeoDataFrame(rows, crs=self.symbols.crs, index=index))

        # level == "tile" (default)
        # Use provided source_gdf or fall back to stored reference
        gdf = source_gdf if source_gdf is not None else self._source_gdf

        if gdf is None:
            # No source reference, return symbols as-is
            return self._in_input_crs(self.symbols.copy())

        # Get valid rows from source
        valid_source = gdf.loc[self._valid_mask].copy() if self._valid_mask is not None else gdf.copy()

        # Join via original_index (supports tile_count expansion)
        if "original_index" in self.symbols.columns:
            orig_idx = self.symbols["original_index"].values
            result = valid_source.iloc[orig_idx].copy()
        else:
            result = valid_source.copy()

        # Replace geometry with symbols
        result = result.set_geometry(self.symbols.geometry.values, crs=self.symbols.crs)

        # Add symbol-specific columns
        for col in ["_symbol_x", "_symbol_y", "_symbol_size", "_displacement"]:
            if col in self.symbols.columns:
                result[col] = self.symbols[col].values

        return self._in_input_crs(result)

    def to_geojson(
        self,
        path: str | Path | None = None,
        to_wgs84: bool = False,
        source_gdf: gpd.GeoDataFrame | None = None,
        level: Literal["tile", "group"] = "tile",
    ) -> str | None:
        """Export the symbols as GeoJSON.

        The features are the rows of :meth:`to_geodataframe`, with the same
        columns and geometries. Coordinates stay in the CRS of the cartogram, which is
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
        source_gdf : gpd.GeoDataFrame, optional
            Original GeoDataFrame to merge attributes from, as in
            :meth:`to_geodataframe`.
        level : str
            ``"tile"`` (default) or ``"group"``, as in :meth:`to_geodataframe`.

        Returns
        -------
        str or None
            The GeoJSON text if ``path`` is None, otherwise None.

        Examples
        --------
        >>> text = result.to_geojson()
        >>> result.to_geojson("symbols.geojson")

        """
        from carto_flow._geojson import geodataframe_to_geojson

        return geodataframe_to_geojson(self.to_geodataframe(source_gdf=source_gdf, level=level), path, to_wgs84)

    def to_tilegram(
        self,
        path: str | Path | None = None,
        *,
        properties: Sequence[str] | str | None = None,
        name: str | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        """Export the tiles as a tilegram document that an editor can display and change.

        The document is a JSON-compatible dictionary (see :func:`~carto_flow.symbol_cartogram.tilegram_schema`
        for its schema). It holds the lattice of the tiles (in the plane the periodic lattice: polygons of the
        prototiles and which tiles touch; on the sphere every tile of the grid, with its center and corners in
        longitude and latitude, and the pairs that share an edge), in the plane also every tile of the layout, used or
        not (``lattice.canvas``), the regions, the tiles of each region, the groups of ``group_by``, the bordering pairs of regions,
        and the outlines of the input simplified to 3 % of a tile width (in longitude and latitude on the sphere).
        Regions are identified by the index label
        of their row, as text. A group has its ``group_by`` value, as text, as id and name. A region with a null
        value in the sizing column is not part of the layout and not of the document.

        A cartogram made by :meth:`from_tilegram` writes the fields of its document that carto-flow uses.

        Parameters
        ----------
        path : str or Path, optional
            File to write the document to.
        properties : str or sequence of str, optional
            Columns of the input to write as ``properties`` of each region, in addition to the sizing column
            (``size``, else ``tile_count``), which is always written.
        name : str, optional
            Column of the input that holds the region names. A region with a missing value gets no name.
        title : str, optional
            Title of the document.

        Returns
        -------
        dict
            The document.

        Raises
        ------
        ValueError
            If the cartogram was not made with ``layout="tiles"``, has no tile set or, on the sphere, no grid (read by
            :meth:`load` from a file that holds none), has no input GeoDataFrame, a column is missing, or index labels or group values are
            not unique as text.

        Examples
        --------
        >>> document = cartogram.to_tilegram("states.tilegram.json", name="State Name")
        """
        from .tilegram import _build_tilegram

        return _build_tilegram(self, path, properties=properties, name=name, title=title)

    def apply_tilegram(self, document: dict[str, Any] | str | Path) -> SymbolCartogram:
        """Apply the edited tiles of a tilegram document and return a new cartogram.

        Only the assignment of the document is used: the tiles of every region. On the sphere the lattice must hold the
        tiles of the grid in the same order. The result has the same data and
        styling as this cartogram, tiles and region tables of the edited tiles, symbol transforms for the new
        tiles, and metrics recomputed for them (``regions_correct``, ``n_split_groups``, ``n_stray_tiles``,
        ``n_pockets``, ``n_holes`` and ``n_land_holes``). Nothing is solved again.

        Parameters
        ----------
        document : dict, str or Path
            The document, or the path of its file.

        Returns
        -------
        SymbolCartogram
            The cartogram of the edited tiles. It plots, restyles and saves like a computed one.

        Raises
        ------
        ValueError
            If the document breaks a rule of the format, or changes something other than the assignment: the
            regions, their tile counts or group membership, the tile outlines of the lattice (compared to a
            thousandth of a tile). Any tile of the lattice may be used: in the plane the cartogram takes
            those assigned outside its own.
            :meth:`from_tilegram` loads such a document as a new cartogram. Also raised for a tile that reaches beyond
            the outline of the map of a projected ``crs``, and for the cases of :meth:`to_tilegram`.
        TypeError
            If *document* is not a dictionary or a path.

        Examples
        --------
        >>> edited = cartogram.apply_tilegram("states.tilegram.json")
        >>> _ = edited.plot("population")
        """
        from .tilegram import _apply_tilegram

        return _apply_tilegram(self, document)

    @classmethod
    def from_tilegram(
        cls,
        document: dict[str, Any] | str | Path,
        *,
        size: str | None = None,
        size_scale: Literal["sqrt", "linear", "log"] = "sqrt",
        size_reference: Literal["max", "mean"] | float | None = None,
        size_clip: bool = True,
        spacing: float | None = None,
        styling: Styling | None = None,
    ) -> SymbolCartogram:
        """Build a cartogram from a tilegram document alone.

        The document may come from any producer; only ``format``, ``version``, ``lattice``, ``regions`` and
        ``assignment`` are required. ``properties``, ``name`` and ``group`` of the regions are the columns of the
        data. Its index holds the region ids as text; convert it to join other data, for example
        ``cartogram.to_geodataframe().index.astype(int)``, or compare on ``str(label)``.

        The tiles of the cartogram are those of the document: for a periodic lattice the tiles of its ``canvas`` and
        the assigned tiles, without a canvas the assigned tiles only; for an explicit and a sphere lattice all listed
        tiles. Each symbol is its tile with the gap of ``spacing``, all of one size without ``size``. The input
        geometry of a region is taken from the first of ``references``
        that holds shapes for regions; without it the geometry is None, the region has no displacement, and the
        metrics have no land holes. A reference by ``href`` is not read. A ``crs`` that cannot be parsed, or that
        is not geographic with a sphere lattice, is ignored with a warning. A sphere lattice gives a cartogram on
        the sphere, in longitude and latitude. Fields that carto-flow does not use are not kept.

        A region may hold more or fewer tiles than its ``tiles``; ``regions_correct`` counts those that hold
        exactly that many. ``n_split_groups`` counts the regions, and the groups with ``contiguous`` true, whose
        tiles are in more pieces than their outline has parts large enough to receive a tile (one piece without an
        outline), and ``n_stray_tiles`` the tiles outside the allowed pieces.

        Parameters
        ----------
        document : dict, str or Path
            A document of major version 1, with a periodic, explicit or sphere lattice, or the path of its file.
        size : str, optional
            Column of the data (a property of the regions) to size the symbols by, as in
            :func:`create_symbol_cartogram`. Every region needs a value.
        size_scale : {"sqrt", "linear", "log"}
            As in :func:`create_symbol_cartogram`.
        size_reference : {"max", "mean"} or float, optional
            As in :func:`create_symbol_cartogram`; None is ``"max"``.
        size_clip : bool
            As in :func:`create_symbol_cartogram`.
        spacing : float, optional
            Gap between the symbols, between 0 and 1, as in ``TileLayout(spacing=...)``; None is its default, 0.05.
            With 0 the symbols are the full tiles.
        styling : Styling, optional
            As in :func:`create_symbol_cartogram`.

        Returns
        -------
        SymbolCartogram
            The cartogram of the document, with ``layout_type`` ``"tilegram"``. It plots, restyles and saves like
            a computed one, and supports :meth:`to_tilegram` and :meth:`apply_tilegram`.

        Raises
        ------
        ValueError
            If the document breaks a rule of the format; the message lists the problems found. Also if it assigns a
            tile that reaches beyond the outline of the map of its projected ``crs``; the message names the tiles and
            regions.
        TypeError
            If *document* is not a dictionary or a path.

        Examples
        --------
        >>> cartogram = SymbolCartogram.from_tilegram("states.tilegram.json")
        >>> _ = cartogram.plot("population")
        >>> sized = SymbolCartogram.from_tilegram("states.tilegram.json", size="population", spacing=0.1)
        """
        from .tilegram_import import _from_tilegram

        return _from_tilegram(
            document,
            size=size,
            size_scale=size_scale,
            size_reference=size_reference,
            size_clip=size_clip,
            spacing=spacing,
            styling=styling,
        )

    def save(self, path: str | Path) -> None:
        """Save the symbol cartogram to a JSON file.

        Saves the symbol geometries, layout result, source GeoDataFrame and
        metrics, so that SymbolCartogram.load() restores them. For a tile layout this
        includes the tile set, the tile adjacency, the tile counts, the metrics and the
        region table. The styling is not saved.

        Parameters
        ----------
        path : str
            Output file path (typically .json extension).

        Examples
        --------
        >>> result.save('cartogram.json')
        >>> loaded = SymbolCartogram.load('cartogram.json')
        >>> _ = loaded.plot(facecolor='population')

        """
        import json
        from pathlib import Path

        from carto_flow import _result_io as io

        from ._table_values import _encode, _encode_index

        path = Path(path)

        data: dict = {
            "status": self.status.value,
            "placement_metrics": {
                k: (v.item() if hasattr(v, "item") else v) for k, v in self.placement_metrics.items()
            },
        }

        # Symbols GeoDataFrame — stored as GeoJSON FeatureCollection
        symbols_fc = json.loads(self.symbols.to_json())
        data["symbols"] = symbols_fc
        if self.symbols.crs is not None:
            data["symbols_crs"] = self.symbols.crs.to_string()

        # Layout result; one built from a tilegram document holds the document, which rebuilds it
        if self.layout_result is not None:
            data["layout_result"] = self.layout_result.serialize()

        # Source GeoDataFrame
        if self._source_gdf is not None:
            src = self._source_gdf
            if src.crs is not None:
                data["source_crs"] = src.crs.to_string()
            data.update(_encode_index(src.index))
            non_geom_cols = [c for c in src.columns if c != src.geometry.name]
            data["source_columns"] = non_geom_cols
            records = src[non_geom_cols].to_dict(orient="records")
            data["source_records"] = [{k: _encode(v) for k, v in row.items()} for row in records]
            data["source_geometries"] = [None if g is None else g.__geo_interface__ for g in src.geometry]

        if self.landmarks is not None:
            data["landmarks"] = io.frame_sets_data(self.landmarks)
            data["source_landmarks"] = io.frame_sets_data(self._source_landmarks)

        # Valid mask
        if self._valid_mask is not None:
            data["valid_mask"] = self._valid_mask.tolist()

        # Tile layout data: tiling polygons/transforms and symbol assignments, and for a
        # tile result everything else that LayoutResult.serialize does not hold.
        from .layouts.layout_result import TiledLayoutResult, TileLayoutResult

        from_document = getattr(self.layout_result, "document", None) is not None
        layout = self.layout_result
        if isinstance(layout, TiledLayoutResult) and not from_document:
            tr = layout.tiling_result
            if tr is not None:
                data["tiling_result"] = {
                    "polygons": [p.__geo_interface__ for p in tr.polygons],
                    "transforms": [
                        {"center": list(t.center), "rotation": t.rotation, "flipped": t.flipped} for t in tr.transforms
                    ],
                    "tile_size": tr.tile_size,
                    "inscribed_radius": tr.inscribed_radius,
                    "canonical_tile": tr.canonical_tile.__geo_interface__,
                    "n_base_vertices": tr.n_base_vertices,
                }
            if layout.assignments is not None:
                data["assignments"] = layout.assignments.tolist()

        if isinstance(self.layout_result, TileLayoutResult) and not from_document:
            from .layouts.tiles._persist import tile_data_to_dict

            data["tile_data"] = tile_data_to_dict(self.layout_result)

        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> SymbolCartogram:
        """Load a symbol cartogram from a JSON file.

        Restores a SymbolCartogram saved by save(), including symbol geometries,
        layout result, source GeoDataFrame, and metrics.

        Parameters
        ----------
        path : str
            Path to saved JSON file.

        Returns
        -------
        SymbolCartogram
            Restored cartogram. Supports plot(), to_geodataframe(), and restyle()
            (if layout_result was present at save time). A tile layout also supports
            to_tilegram() and apply_tilegram(). A file written by carto-flow 2
            holds no tile data; those fields are then None.

        Examples
        --------
        >>> loaded = SymbolCartogram.load('cartogram.json')
        >>> _ = loaded.plot(facecolor='population')
        >>> restyled = loaded.restyle(symbol='hexagon')

        """
        import json
        from pathlib import Path

        import geopandas as gpd
        import numpy as np
        from shapely.geometry import shape

        from carto_flow import _result_io as io

        from ._table_values import _decode, _decode_index
        from .layouts import LayoutResult
        from .status import SymbolCartogramStatus

        path = Path(path)
        with open(path) as f:
            data = json.load(f)

        # Reconstruct symbols GeoDataFrame
        symbols = gpd.GeoDataFrame.from_features(data["symbols"]["features"])
        if "symbols_crs" in data:
            symbols = symbols.set_crs(data["symbols_crs"])

        # Reconstruct layout_result
        layout_result = None
        if "layout_result" in data:
            symbol = data["layout_result"].get("canonical_symbol", {})
            if symbol.get("class") == "TileSymbol" and "polygon" not in symbol.get("params", {}):
                # Files written before the polygon of a TileSymbol was saved: the canonical tile has its shape.
                symbol["params"] = {"polygon": data["tiling_result"]["canonical_tile"]["coordinates"][0]}
            layout_result = LayoutResult.from_serialized(data["layout_result"])

        # Reconstruct source GeoDataFrame
        source_gdf = None
        if "source_geometries" in data:
            src_geoms = [None if g is None else shape(g) for g in data["source_geometries"]]
            records = [{k: _decode(v) for k, v in row.items()} for row in data.get("source_records", [])]
            records = records or [{} for _ in src_geoms]
            index = _decode_index(data, len(src_geoms))
            source_gdf = gpd.GeoDataFrame(records, geometry=src_geoms, index=index)
            if "source_crs" in data:
                source_gdf = source_gdf.set_crs(data["source_crs"])

        # Reconstruct valid_mask
        valid_mask = None
        if "valid_mask" in data:
            valid_mask = np.array(data["valid_mask"])

        # Reconstruct tiling data (tile layouts only)
        tiling_result = None
        if "tiling_result" in data:
            from scipy.sparse import csr_array
            from shapely.geometry import shape as shapely_shape

            from .tiling import TileTransform, TilingResult

            tr_data = data["tiling_result"]
            n = len(tr_data["polygons"])
            tiling_result = TilingResult(
                polygons=[shapely_shape(p) for p in tr_data["polygons"]],
                transforms=[
                    TileTransform(
                        center=tuple(t["center"]),
                        rotation=t["rotation"],
                        flipped=t["flipped"],
                    )
                    for t in tr_data["transforms"]
                ],
                adjacency=csr_array((n, n), dtype=bool),  # not needed post-assignment
                vertex_adjacency=None,
                tile_size=tr_data["tile_size"],
                inscribed_radius=tr_data["inscribed_radius"],
                canonical_tile=shapely_shape(tr_data["canonical_tile"]),
                n_base_vertices=tr_data.get("n_base_vertices"),
            )

        assignments = None
        if "assignments" in data:
            assignments = np.array(data["assignments"], dtype=np.intp)

        try:
            status = SymbolCartogramStatus(data.get("status", "completed"))
        except ValueError:
            status = SymbolCartogramStatus.COMPLETED

        # Restore tiling data onto the layout_result subclass
        from .layouts.layout_result import TiledLayoutResult, TileLayoutResult

        # a tile result on the sphere has tile data and no tiling
        if isinstance(layout_result, TiledLayoutResult) and (tiling_result is not None or "tile_data" in data):
            layout_result.tiling_result = tiling_result
            layout_result.assignments = assignments
            if "tile_data" in data and isinstance(layout_result, TileLayoutResult):
                from .layouts.tiles._persist import restore_tile_data

                restore_tile_data(layout_result, tiling_result, data["tile_data"])
                layout_result.valid_mask = valid_mask

        return cls(
            symbols=symbols,
            status=status,
            placement_metrics=data.get("placement_metrics", data.get("metrics", {})),
            layout_result=layout_result,
            _source_gdf=source_gdf,
            _valid_mask=valid_mask,
            landmarks=io.frame_sets_from(data["landmarks"]) if "landmarks" in data else None,
            _source_landmarks=io.frame_sets_from(data["source_landmarks"]) if "source_landmarks" in data else None,
        )

    def get_displacement_vectors(self) -> NDArray[np.floating]:
        """Get displacement vectors from original centroid to symbol center.

        For a layout on the sphere (``projection="sphere"``) they are differences of longitude and latitude, the
        short way around the earth, from the middle of the region. They are NaN for a region without an outline, as in
        a cartogram loaded from a tilegram without reference outlines.

        Returns
        -------
        np.ndarray of shape (n, 2)
            Displacement vectors [dx, dy] for each symbol.

        Raises
        ------
        ValueError
            If no original positions are available (via layout_result or _source_gdf).

        """
        # Prefer layout_result.positions (new API)
        if self.layout_result is not None:
            original = self.layout_result.positions
            if self.layout_result.source_indices is not None:
                # one origin per symbol: the centroid of the region the symbol belongs to
                original = original[self.layout_result.source_indices]
        elif self._source_gdf is not None:
            # Fall back to computing from source geometries
            if self._valid_mask is not None:
                source_geoms = self._source_gdf.loc[self._valid_mask].geometry
            else:
                source_geoms = self._source_gdf.geometry
            original = np.array([[g.centroid.x, g.centroid.y] for g in source_geoms])
        else:
            raise ValueError(
                "No original positions available. "
                "This cartogram was created without storing layout_result or source_gdf.",
            )

        final = np.column_stack([self.symbols["_symbol_x"], self.symbols["_symbol_y"]])
        vectors = final - original
        if self.layout_result is not None and self.layout_result.projection == "sphere":
            vectors[:, 0] = (vectors[:, 0] + 180.0) % 360.0 - 180.0
        return vectors
