"""Layout result classes for symbol cartograms.

This module defines the immutable LayoutResult that captures the output
of layout algorithms, and the Transform dataclass for per-geometry transforms.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import shapely
from numpy.typing import NDArray
from shapely.geometry import Polygon

from ..._plot_params import deprecated_params
from ...style import _mix, resolve_style, styled

if TYPE_CHECKING:
    from ..symbols import Symbol
    from ..tiling import TilingResult


@dataclass
class AlgorithmMetrics:
    """Final scalar summaries common to all layouts.

    Attributes
    ----------
    converged : bool or None
        Whether the algorithm met its convergence criterion.
    iterations : int or None
        Number of iterations executed.
    final_overlaps : int or None
        Number of overlapping nearest-neighbor pairs at termination.
    algorithm : Any
        Algorithm-specific final scalars (PackingMetrics,
        FlowDensityMetrics, CentroidMetrics, TileMetrics, etc.).
    """

    converged: bool | None = None
    iterations: int | None = None
    final_overlaps: int | None = None
    algorithm: Any = None


@dataclass
class SimulationHistory:
    """Per-iteration arrays common to all iterative layouts.

    Attributes
    ----------
    positions : list[np.ndarray] | None
        Position snapshots, each of shape ``(n, 2)``.  Only populated
        when ``save_history=True``.
    overlaps : np.ndarray | None
        Per-iteration overlap count.  Shape: ``(n_iters,)``.
    algorithm : Any
        Algorithm-specific per-iteration arrays (PackingHistory or
        FlowDensityHistory depending on the layout used).
    """

    positions: list[NDArray[np.floating]] | None = None
    overlaps: NDArray[np.intp] | None = None
    algorithm: Any = None

    def __len__(self) -> int:
        """Number of recorded iterations."""
        if self.overlaps is not None:
            return len(self.overlaps)
        if self.algorithm is not None:
            for arr in vars(self.algorithm).values():
                if hasattr(arr, "__len__"):
                    return len(arr)
        if self.positions is not None:
            return len(self.positions)
        return 0


@dataclass(frozen=True)
class Transform:
    """Transformation applied to a symbol.

    Note: This is an internal class that stores rotation in radians.
    User-facing APIs (Styling, TransformedSymbol) use degrees for convenience.

    Attributes
    ----------
    position : tuple[float, float]
        Center position (x, y) for the symbol.
    rotation : float
        Rotation angle in radians (counter-clockwise). Default: 0.0
        User-facing APIs accept degrees and convert internally.
    scale : float
        Scale multiplier. Default: 1.0
    reflection : bool
        Whether to reflect the symbol about the vertical axis. Default: False

    """

    position: tuple[float, float] = (0.0, 0.0)
    rotation: float = 0.0
    scale: float = 1.0
    reflection: bool = False

    def compose(self, other: Transform) -> Transform:
        """Compose this transform with another.

        The resulting transform applies this transform first, then the other.

        Parameters
        ----------
        other : Transform
            Transform to apply after this one.

        Returns
        -------
        Transform
            Composed transform.

        """
        # Compose positions (add translation)
        new_x = self.position[0] + other.position[0]
        new_y = self.position[1] + other.position[1]

        # Compose rotations (add angles)
        new_rotation = self.rotation + other.rotation

        # Compose scales (multiply)
        new_scale = self.scale * other.scale

        # Compose reflections (XOR)
        new_reflection = self.reflection != other.reflection

        return Transform(
            position=(new_x, new_y),
            rotation=new_rotation,
            scale=new_scale,
            reflection=new_reflection,
        )


@dataclass
class LayoutResult:
    """Immutable output from layout algorithm.

    Contains canonical symbol and per-geometry transforms, plus the
    serializable preprocessing data (positions, sizes, adjacency, bounds, crs).
    The original GeoDataFrame is NOT stored here (too large for serialization).

    Attributes
    ----------
    canonical_symbol : Symbol
        The base symbol shape for this layout. With ``aspects`` it is the rectangle with the aspect 1.
    transforms : list[Transform]
        One transform per input geometry.
    base_size : float
        Reference size for scaling.
    positions : NDArray[np.floating]
        Original centroid positions, shape (n, 2).
    sizes : NDArray[np.floating]
        Symbol sizes, shape (n,).
    adjacency : NDArray[np.floating]
        Adjacency matrix from original geometries, shape (n, n).
    bounds : tuple[float, float, float, float]
        Geographic bounds (xmin, ymin, xmax, ymax).
    crs : str | None
        CRS information as WKT string from source GeoDataFrame.
    layout_type : str
        Registry key of the layout that produced the result (``"packing"``,
        ``"flow_density"``, ``"centroid"``, ``"tiles"``; ``"grid"`` and ``"mosaic"`` in files saved before 3.0.0). It
        records which layout ran, and selects the result class to rebuild
        when a serialized result is read back with :meth:`from_dict`.
    metrics : AlgorithmMetrics | None
        Final scalar summaries (converged, iterations, overlaps, algorithm-specific).
        Populated by all layout types.
    history : SimulationHistory | None
        Per-iteration diagnostics and optional position snapshots.
        Only populated by iterative layouts (packing, flow density, centroid).
    projection : str | None
        ``"sphere"`` for a layout on the sphere, else None. On the sphere ``positions``, ``bounds`` and the
        position history are in longitude and latitude, ``sizes`` are in meters, and ``transforms`` are in the
        cylindrical equal-area plane given by ``crs``; styled symbols are in longitude and latitude.
    aspects : NDArray[np.floating] | None
        Width / height of the rectangle of each symbol, shape (n,), when the symbols differ in it; None when all have
        the shape of ``canonical_symbol``. ``symbol_of(i)`` gives the rectangle of symbol *i*.

    """

    canonical_symbol: Symbol
    transforms: list[Transform]
    base_size: float
    positions: NDArray[np.floating]
    sizes: NDArray[np.floating]
    adjacency: NDArray[np.floating]
    bounds: tuple[float, float, float, float]
    crs: str | None = None
    layout_type: str = ""
    metrics: Any = None
    history: Any = None
    valid_mask: NDArray[np.bool_] | None = None
    source_indices: NDArray[np.intp] | None = None
    group_ids: NDArray[np.intp] | None = None
    projection: str | None = None
    #: Coordinate system (WKT) of the input, when the layout was not computed in it; None otherwise.
    input_crs: str | None = None
    aspects: NDArray[np.floating] | None = None
    _rectangles: dict[float, Symbol] = field(default_factory=dict, init=False, repr=False, compare=False)

    def symbol_of(self, i: int) -> Symbol:
        """Shape of the tile or place of symbol *i*: ``canonical_symbol`` unless the shapes differ per symbol."""
        if self.aspects is None:
            return self.canonical_symbol
        from ..symbols import RectangleSymbol

        # one object per ratio: the styling caches the fit of a symbol by its identity
        ratio = float(self.aspects[i])
        if ratio not in self._rectangles:
            self._rectangles[ratio] = RectangleSymbol(ratio)
        return self._rectangles[ratio]

    @property
    def converged(self) -> bool | None:
        """Whether the layout algorithm converged."""
        return self.metrics.converged if self.metrics is not None else None

    @property
    def iterations(self) -> int | None:
        """Number of iterations executed."""
        return self.metrics.iterations if self.metrics is not None else None

    @property
    def overlaps(self) -> Any:
        """Per-iteration overlap counts from simulation history."""
        if self.history is not None:
            return self.history.overlaps
        return None

    def style(
        self,
        styling: Styling | None = None,
        **kwargs,
    ) -> SymbolCartogram:
        """Apply styling to create symbol cartogram.

        Parameters
        ----------
        styling : Styling or None
            Pre-configured Styling object.
        **kwargs
            Convenience kwargs for simple cases (symbol, scale, etc.)
            Creates a temporary Styling object internally.

        Returns
        -------
        SymbolCartogram
            Rendered cartogram with styled symbols.

        """
        # Import here to avoid circular import
        from ..styling import Styling

        if styling is None:
            styling = Styling(**kwargs)
        return styling.apply(self)

    def serialize(self) -> dict[str, Any]:
        """Serialize for persistence.

        Returns
        -------
        dict
            Serialized representation of the layout result.

        Notes
        -----
        All data is serialized including positions, sizes, adjacency, bounds, crs.
        The original GeoDataFrame is NOT stored - it must be provided separately
        when attribute merging is needed via SymbolCartogram.to_geodataframe().

        Examples
        --------
        >>> import json
        >>> from carto_flow.symbol_cartogram import create_layout
        >>> result = create_layout(gdf, "population")
        >>> serialized = result.serialize()
        >>> json.dump(serialized, open("layout.json", "w"))

        """
        # Serialize transforms
        transforms_data = [
            {
                "position": list(t.position),
                "rotation": t.rotation,
                "scale": t.scale,
                "reflection": t.reflection,
            }
            for t in self.transforms
        ]

        # Serialize canonical symbol (by class name and params)
        symbol_class = type(self.canonical_symbol).__name__
        symbol_params: dict[str, Any] = {}

        # Handle different symbol types
        if symbol_class == "TileSymbol":
            symbol_params["polygon"] = [list(c) for c in self.canonical_symbol.unit_polygon().exterior.coords]
        if hasattr(self.canonical_symbol, "aspect"):
            symbol_params["aspect"] = self.canonical_symbol.aspect
        if hasattr(self.canonical_symbol, "pointy_top"):
            symbol_params["pointy_top"] = self.canonical_symbol.pointy_top
        if hasattr(self.canonical_symbol, "tiling_type"):
            # IsohedralTileSymbol
            symbol_params["tiling_type"] = self.canonical_symbol.tiling_type
            if (
                hasattr(self.canonical_symbol, "prototile_params")
                and self.canonical_symbol.prototile_params is not None
            ):
                symbol_params["prototile_params"] = self.canonical_symbol.prototile_params
            if hasattr(self.canonical_symbol, "edge_curves") and self.canonical_symbol.edge_curves:
                symbol_params["edge_curves"] = self.canonical_symbol.edge_curves
            if hasattr(self.canonical_symbol, "edge_curve_modes") and self.canonical_symbol.edge_curve_modes:
                symbol_params["edge_curve_modes"] = self.canonical_symbol.edge_curve_modes

        data: dict[str, Any] = {
            "canonical_symbol": {
                "class": symbol_class,
                "params": symbol_params,
            },
            "transforms": transforms_data,
            "base_size": self.base_size,
            "positions": self.positions.tolist(),
            "sizes": self.sizes.tolist(),
            "adjacency": self.adjacency.tolist(),
            "bounds": list(self.bounds),
            "crs": self.crs,
            "layout_type": self.layout_type,
            "source_indices": self.source_indices.tolist() if self.source_indices is not None else None,
            "group_ids": self.group_ids.tolist() if self.group_ids is not None else None,
        }
        if self.projection is not None:
            data["projection"] = self.projection
        if self.input_crs is not None:
            data["input_crs"] = self.input_crs
        if self.aspects is not None:
            data["aspects"] = self.aspects.tolist()
        return data

    @classmethod
    def from_serialized(cls, data: dict[str, Any]) -> LayoutResult:
        """Reconstruct from serialized data.

        Parameters
        ----------
        data : dict
            Serialized layout result from serialize().

        Returns
        -------
        LayoutResult
            Reconstructed layout result.

        Examples
        --------
        >>> import json
        >>> serialized = json.load(open("layout.json"))
        >>> result = LayoutResult.from_serialized(serialized)
        >>> cartogram = result.style(symbol="circle")

        """
        from ..symbols import (
            CircleSymbol,
            HexagonSymbol,
            IsohedralTileSymbol,
            RectangleSymbol,
            SquareSymbol,
            TileSymbol,
        )

        if "tilegram" in data:
            from ..tilegram_import import _layout_from_document

            return _layout_from_document(data["tilegram"])[0]

        # Reconstruct canonical symbol
        symbol_data = data["canonical_symbol"]
        symbol_class_name = symbol_data["class"]
        symbol_params = symbol_data.get("params", {})

        symbol_classes = {
            "CircleSymbol": CircleSymbol,
            "SquareSymbol": SquareSymbol,
            "RectangleSymbol": RectangleSymbol,
            "HexagonSymbol": HexagonSymbol,
            "IsohedralTileSymbol": IsohedralTileSymbol,
            "TileSymbol": TileSymbol,
        }

        symbol_cls = symbol_classes.get(symbol_class_name)
        if symbol_cls is None:
            raise ValueError(f"Unknown symbol class: {symbol_class_name}")

        # TileSymbol and IsohedralTileSymbol need their parameters converted
        canonical_symbol: Symbol
        if symbol_class_name == "TileSymbol":
            canonical_symbol = TileSymbol(Polygon(symbol_params["polygon"]))
        elif symbol_class_name == "IsohedralTileSymbol":
            tiling_type = symbol_params.get("tiling_type", 1)
            prototile_params = symbol_params.get("prototile_params")
            edge_curves = symbol_params.get("edge_curves")
            edge_curve_modes = symbol_params.get("edge_curve_modes")
            canonical_symbol = IsohedralTileSymbol(
                tiling_type=tiling_type,
                prototile_params=prototile_params,
                edge_curves={int(k): v for k, v in edge_curves.items()} if edge_curves else None,
                edge_curve_modes={int(k): v for k, v in edge_curve_modes.items()} if edge_curve_modes else None,
            )
        else:
            canonical_symbol = symbol_cls(**symbol_params)

        # Reconstruct transforms
        transforms = [
            Transform(
                position=tuple(t["position"]),
                rotation=t["rotation"],
                scale=t["scale"],
                reflection=t["reflection"],
            )
            for t in data["transforms"]
        ]

        # Reconstruct arrays
        positions = np.array(data["positions"], dtype=float)
        sizes = np.array(data["sizes"], dtype=float)
        adjacency = np.array(data["adjacency"], dtype=float)
        bounds = tuple(data["bounds"])
        crs = data.get("crs")

        source_indices_raw = data.get("source_indices")
        source_indices = np.array(source_indices_raw, dtype=np.intp) if source_indices_raw is not None else None
        group_ids_raw = data.get("group_ids")
        group_ids = np.array(group_ids_raw, dtype=np.intp) if group_ids_raw is not None else None

        layout_type = data.get("layout_type", "")
        result_cls: type[LayoutResult]
        # Saved grid and mosaic results load as tile results; ``layout_type`` keeps the name of the layout.
        result_cls = TileLayoutResult if layout_type in ("grid", "mosaic", "tiles") else LayoutResult

        aspects = data.get("aspects")
        result = result_cls(
            aspects=None if aspects is None else np.array(aspects, dtype=float),
            canonical_symbol=canonical_symbol,
            transforms=transforms,
            projection=data.get("projection"),
            input_crs=data.get("input_crs"),
            base_size=data["base_size"],
            positions=positions,
            sizes=sizes,
            adjacency=adjacency,
            bounds=bounds,
            crs=crs,
            layout_type=layout_type,
            source_indices=source_indices,
            group_ids=group_ids,
        )
        if "tile_symbols" in data and isinstance(result, TileLayoutResult):
            from ..symbols import _CenteredTileSymbol

            result.tile_symbols = [_CenteredTileSymbol(Polygon(c), (0.0, 0.0)) for c in data["tile_symbols"]]
        return result


@dataclass
class TiledLayoutResult(LayoutResult):
    """Base of the layout results that carry tiling-specific data.

    Attributes
    ----------
    tiling_result : TilingResult | None
        Tiling polygons, transforms, and adjacency. Set at creation;
        ``None`` immediately after ``from_serialized()`` until restored by
        ``SymbolCartogram.load()``.
    assignments : NDArray[np.intp] | None
        Per-tile geometry index. Shape ``(n_valid_tiles,)``.
    """

    tiling_result: TilingResult | None = None
    assignments: NDArray[np.intp] | None = None

    def _draw_tiling(
        self,
        cartogram: SymbolCartogram | None,
        ax: plt.Axes | None,
        show_symbols: bool,
        show_assigned: bool,
        show_unassigned: bool,
        assigned_facecolor: str | None,
        unassigned_facecolor: str | None,
        tile_edgecolor: str | None,
        tile_linewidth: float | None,
        tile_alpha: float | None,
        *,
        marked: bool,
        allowed_set: set[int],
        allowed_edgecolor: str | None,
        marked_linewidth: float,
        view: Any = None,
        **kwargs: Any,
    ) -> TilingPlotResult:
        """Draw the tiles; *allowed_set* holds the tiles given their own edge color when *marked*."""
        import matplotlib.pyplot as plt
        from matplotlib.collections import PatchCollection

        from ..plot_results import TilingPlotResult
        from ..visualization import _symbol_patch

        st = resolve_style()
        if assigned_facecolor is None:
            assigned_facecolor = st.channel_value("fill") or _assigned_color(st)
        if unassigned_facecolor is None:
            unassigned_facecolor = st.reference_facecolor or "#f5f5f5"
        if allowed_edgecolor is None:
            allowed_edgecolor = st.pick("highlight_color", "#e6972a")
        if tile_edgecolor is None:
            tile_edgecolor = st.reference_edgecolor or "#999999"
        if tile_linewidth is None:
            tile_linewidth = st.reference_linewidth if st.reference_linewidth is not None else 0.5
        if tile_alpha is None:
            tile_alpha = st.reference_alpha if st.reference_alpha is not None else 0.5

        if view is not None:
            if "projection" in kwargs:
                raise ValueError("pass view, for a globe, or projection, for a flat map, not both")
            if self.projection != "sphere":
                raise ValueError("view draws a globe and needs a layout on the sphere (projection='sphere')")
            empty = (unassigned_facecolor, tile_edgecolor, tile_linewidth)
            occupied = (assigned_facecolor, tile_edgecolor, tile_linewidth)
            marked_empty = (unassigned_facecolor, allowed_edgecolor, marked_linewidth)
            marked_occupied = (assigned_facecolor, allowed_edgecolor, marked_linewidth)
            # drawn in this order, as on the plane
            layers = {
                "other_unassigned": empty if show_unassigned else None,
                "allowed_unassigned": marked_empty if marked else None,
                "other_assigned": occupied if show_assigned else None,
                "allowed_assigned": (marked_occupied if marked else occupied) if show_assigned else None,
            }
            symbols = cartogram if show_symbols else None
            return _draw_globe_tiling(self, symbols, ax, view, layers, allowed_set, marked, tile_alpha, kwargs)

        polygons: Any
        if self.projection == "sphere":
            polygons = _sphere_tiles(self, kwargs.get("projection", "auto"))
        elif self.tiling_result is None:
            raise ValueError("Tiling data not available (result was deserialized without tiling).")
        else:
            polygons = _plane_tiles(self, cartogram, kwargs.get("projection", "auto"))

        if ax is None:
            _, ax = plt.subplots(1, 1, figsize=(10, 8))

        assigned_set = set(self.assignments.tolist()) if self.assignments is not None else set()

        # Classify each tile: allowed or not, occupied or not.
        buckets: dict[str, list[Patch]] = {
            "other_unassigned": [],
            "allowed_unassigned": [],
            "allowed_assigned": [],
            "other_assigned": [],
        }
        # a tile behind the horizon of an azimuthal projection has no position
        drawn = [(i, p) for i, p in enumerate(polygons) if np.isfinite(p.bounds).all()]
        for i, poly in drawn:
            patch = _symbol_patch(poly)  # a tile on the sphere has two parts where longitude 180 cuts it
            kind = "allowed" if i in allowed_set else "other"
            buckets[f"{kind}_{'assigned' if i in assigned_set else 'unassigned'}"].append(patch)

        def _pc(patches: list[Patch], facecolor: str, edgecolor: str, linewidth: float) -> PatchCollection | None:
            if not patches:
                return None
            pc = PatchCollection(
                patches,
                facecolor=facecolor,
                edgecolor=edgecolor,
                linewidth=linewidth,
                alpha=tile_alpha,
            )
            ax.add_collection(pc)
            return pc

        pc_unassigned = None
        if show_unassigned:
            pc_unassigned = _pc(buckets["other_unassigned"], unassigned_facecolor, tile_edgecolor, tile_linewidth)

        pc_assigned = pc_allowed = None
        if marked:
            pc_allowed = _pc(buckets["allowed_unassigned"], unassigned_facecolor, allowed_edgecolor, marked_linewidth)
            if show_assigned:
                # pc_assigned stays None: assigned tiles are split across the allowed and the other tiles.
                _pc(buckets["other_assigned"], assigned_facecolor, tile_edgecolor, tile_linewidth)
                _pc(buckets["allowed_assigned"], assigned_facecolor, allowed_edgecolor, marked_linewidth)
        elif show_assigned:
            pc_assigned = _pc(
                buckets["other_assigned"] + buckets["allowed_assigned"],
                assigned_facecolor,
                tile_edgecolor,
                tile_linewidth,
            )

        symbols_result = None
        if show_symbols and cartogram is not None:
            symbols_result = cartogram.plot(ax=ax, **kwargs)

        west, south, east, north = shapely.total_bounds([p for _, p in drawn])
        ax.set_xlim(west, east)
        ax.set_ylim(south, north)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title("Tiling Grid")

        return TilingPlotResult(
            ax=ax,
            assigned_tiles=pc_assigned,
            unassigned_tiles=pc_unassigned,
            allowed_tiles=pc_allowed,
            symbols=symbols_result,
        )


def _plane_tiles(result: Any, cartogram: Any, projection: Any) -> Any:
    """The tiles of a lattice in a plane, in the coordinates of ``plot()`` with *projection*."""
    import pyproj

    from ...geo_utils.view import view_crs, view_geometries

    polygons = result.tiling_result.polygons
    crs = result.crs if cartogram is None else cartogram.symbols.crs
    if crs is None:  # as plot(): without a coordinate system there is nothing to convert
        return polygons
    crs = pyproj.CRS(crs)
    view = view_crs(projection, crs, crs if result.input_crs is None else pyproj.CRS(result.input_crs))
    if view is None or view == crs:
        return polygons
    tiles = view_geometries(polygons, crs, view)
    if not np.isfinite(shapely.bounds(tiles)).all(axis=1).any():
        raise ValueError("No tile has a position in the requested projection.")
    return tiles


#: Arguments of ``plot()`` that the symbols of a globe take.
_GLOBE_SYMBOL_ARGUMENTS = (
    "facecolor",
    "cmap",
    "norm",
    "vmin",
    "vmax",
    "center",
    "categorical",
    "legend",
    "legend_kwargs",
    "edgecolor",
    "linewidth",
    "alpha",
    "source_gdf",
)


def _draw_globe_tiling(
    result: Any,
    cartogram: Any,
    ax: Any,
    view: Any,
    layers: dict[str, tuple[str, str, float] | None],
    allowed_set: set[int],
    marked: bool,
    tile_alpha: float,
    kwargs: dict[str, Any],
) -> TilingPlotResult:
    """The tiles of a layout on the sphere, and the symbols of *cartogram* if given, on a globe seen as *view* says.

    *layers* gives the fill, edge color and line width of each group of tiles, None for a group that is not drawn.
    """
    import geopandas as gpd
    from matplotlib.colors import to_hex, to_rgba

    from ...globe import plot_globe
    from ..plot_results import SymbolsPlotResult, TilingPlotResult
    from ..visualization import _find_column, _is_column, _map_colors
    from .tiles._on_sphere import grid_tiles

    if cartogram is not None:
        unsupported = sorted(set(kwargs) - set(_GLOBE_SYMBOL_ARGUMENTS))
        if unsupported:
            raise TypeError(
                f"a globe view does not take {', '.join(unsupported)}; its symbols take "
                f"{', '.join(_GLOBE_SYMBOL_ARGUMENTS)}"
            )

    tiles = gpd.GeoDataFrame(geometry=list(grid_tiles(result)), crs="EPSG:4326")
    # The first call draws the globe, also when no tile is shown. The empty tiles cover all of it and have the reference
    # fill, the default ocean of a globe: they are drawn over the page color, as on the plane, to stand out.
    page = resolve_style().rc_params().get("figure.facecolor", "white")
    ocean = page if layers["other_unassigned"] is not None else None
    globe = plot_globe(tiles.iloc[:0], "none", view=view, ax=ax, ocean=ocean)
    ax, view = globe.ax, globe.view

    assigned = set(result.assignments.tolist()) if result.assignments is not None else set()
    keys = [
        f"{'allowed' if i in allowed_set else 'other'}_{'assigned' if i in assigned else 'unassigned'}"
        for i in range(len(tiles))
    ]
    drawn: dict[str, Any] = {}
    for name, look in layers.items():
        subset = tiles[[key == name for key in keys]]
        if look is None or not len(subset):
            continue
        face, edge, width = look
        layer = plot_globe(
            subset,
            to_hex(face, keep_alpha=True),
            view=view,
            ax=ax,
            edgecolor=to_rgba(edge, tile_alpha),
            linewidth=width,
            alpha=tile_alpha,
        )
        drawn[name] = layer.collections[0] if layer.collections else None

    symbols_result = None
    if cartogram is not None:
        st = resolve_style()
        options = dict(kwargs)
        facecolor = options.pop("facecolor", None)
        source = options.pop("source_gdf", None)
        data = cartogram.symbols
        values = None
        if isinstance(facecolor, str) and _is_column(facecolor, cartogram, source):
            values = np.asarray(_find_column(facecolor, cartogram, source))
            data = data.assign(**{facecolor: values})
        elif facecolor is not None and not isinstance(facecolor, str):
            array = np.asarray(facecolor)
            values = array if array.ndim == 1 and array.dtype.kind in "iuf" else None
        if values is not None:  # the colors of plot(): plot_globe would order categories and scale numbers differently
            mapping = _map_colors(
                values,
                options.get("cmap"),
                options.get("norm"),
                options.pop("vmin", None),
                options.pop("vmax", None),
                st,
                center=options.pop("center", None),
                categorical=options.get("categorical"),
            )
            if mapping.cat_colors is None:
                options["cmap"], options["norm"] = mapping.cmap, mapping.norm
            else:
                options["cmap"] = {category: to_hex(color) for category, color in mapping.cat_colors.items()}
                if isinstance(facecolor, str):
                    data = data.assign(**{facecolor: values.astype(str)})
        for key, channel, default in (("alpha", "alpha", 0.9), ("edgecolor", "edge", "none")):
            if options.get(key) is None:
                options[key] = st.channel_value(channel, default)
        if options.get("linewidth") is None:
            options["linewidth"] = st.channel_value("linewidth", 0.5)
        layer = plot_globe(data, facecolor, view=view, ax=ax, **options)
        symbols_result = SymbolsPlotResult(ax=ax, collections=layer.collections, legend=ax.get_legend())

    ax.set_title("Tiling Grid")
    occupied = drawn.get("other_assigned", drawn.get("allowed_assigned"))
    return TilingPlotResult(
        ax=ax,
        assigned_tiles=None if marked else occupied,
        unassigned_tiles=drawn.get("other_unassigned"),
        allowed_tiles=drawn.get("allowed_unassigned"),
        symbols=symbols_result,
    )


def _sphere_tiles(result: Any, projection: Any) -> Any:
    """Every tile of the grid of a tile result on the sphere, in the coordinates of a plot with *projection*."""
    import pyproj

    from ...geo_utils.view import view_crs, view_geometries
    from .tiles._on_sphere import grid_tiles

    view = view_crs(projection, "sphere", None if result.input_crs is None else pyproj.CRS(result.input_crs))
    return view_geometries(grid_tiles(result), pyproj.CRS.from_epsg(4326), view)


def _assigned_color(st: Any) -> str:
    """Fill of the occupied tiles: the reference fill moved a quarter of the way to the text color, else light blue."""
    text = st.rc.get("text.color")
    if st.reference_facecolor is None or text is None:
        return "#d4e6f1"
    return _mix(st.reference_facecolor, text, 0.25)


@dataclass
class TileLayoutResult(TiledLayoutResult):
    """Layout result from TileLayout.

    Results of saved grid and mosaic layouts load as this class, with ``layout_type`` ``"grid"`` or ``"mosaic"``;
    the fields below that are not stored in a file stay ``None``.

    Attributes
    ----------
    tiles_gdf : gpd.GeoDataFrame | None
        Tile-level GeoDataFrame with ``geometry_id`` column.
    regions_gdf : gpd.GeoDataFrame | None
        Region-level GeoDataFrame with ``tile_count`` and ``target_count``.
    counts : NDArray[np.intp] | None
        Target tile count per geometry, shape ``(n_geometries,)``.
    allowed_tile_indices : NDArray[np.intp] | None
        Indices of the lattice tiles the layout was allowed to use.
    tile_symbols : list[Symbol] | None
        Shape of the tile under each symbol, for a result built from a tilegram document, whose tiles may differ in
        shape. ``None`` when all tiles have the shape of ``canonical_symbol``.
    document : dict | None
        The tilegram document the result was built from, with the current assignment; ``None`` for a computed layout.
    """

    layout_type: str = "tiles"
    tiles_gdf: Any = None
    regions_gdf: Any = None
    counts: NDArray[np.intp] | None = None
    allowed_tile_indices: NDArray[np.intp] | None = None
    tile_symbols: list[Symbol] | None = None
    document: dict[str, Any] | None = None
    # The sizing column and the group_by value of each group id, for the export of a tilegram document.
    _size_column: str | None = None
    _group_values: list | None = None

    def symbol_of(self, i: int) -> Symbol:
        return self.canonical_symbol if self.tile_symbols is None else self.tile_symbols[i]

    def serialize(self) -> dict[str, Any]:
        # A result built from a document is rebuilt from it.
        if self.document is not None:
            return {"layout_type": self.layout_type, "tilegram": self.document}
        data = super().serialize()
        if self.tile_symbols is not None:  # tiles that differ in shape, as on the sphere
            data["tile_symbols"] = [[list(c) for c in s.unit_polygon().exterior.coords] for s in self.tile_symbols]
        return data

    @deprecated_params(assigned_facecolor="assigned_color", unassigned_facecolor="unassigned_color")
    @styled
    def plot_tiling(
        self,
        cartogram: SymbolCartogram | None = None,
        ax: plt.Axes | None = None,
        show_symbols: bool = True,
        show_assigned: bool = True,
        show_unassigned: bool = True,
        show_allowed: bool = False,
        assigned_facecolor: str | None = None,
        unassigned_facecolor: str | None = None,
        allowed_edgecolor: str | None = None,
        tile_edgecolor: str | None = None,
        tile_linewidth: float | None = None,
        tile_alpha: float | None = None,
        view: Any = None,
        **kwargs: Any,
    ) -> TilingPlotResult:
        """Visualize the tiling grid underlying this layout result.

        Parameters
        ----------
        cartogram : SymbolCartogram, optional
            If provided and ``show_symbols=True``, overlays symbol geometries.
        ax : plt.Axes, optional
            Axes to plot on. Created if not provided.
        show_symbols : bool
            Overlay symbol geometries. Requires *cartogram*. Default True.
        show_assigned : bool
            Show occupied tiles. Default True.
        show_unassigned : bool
            Show empty tiles. Default True.
        show_allowed : bool
            Draw the tiles the layout was allowed to use (``allowed_tile_indices``) with *allowed_edgecolor*,
            whether or not they are occupied. Tiles outside this set keep *tile_edgecolor*. Has no effect when the
            result does not hold the allowed tiles (a loaded grid or mosaic result). Default False.
        assigned_facecolor : str, optional
            Fill color of occupied tiles. Default: the fill value of the style, else light blue.
        unassigned_facecolor : str, optional
            Fill color of empty tiles. Default: the reference fill of the style, else light gray.
        allowed_edgecolor : str, optional
            Edge color of the allowed tiles when *show_allowed* = True. Default: the highlight color of the style,
            else amber.
        tile_edgecolor : str, optional
            Edge color of the other tiles. Default: the reference edge of the style, else gray.
        tile_linewidth : float, optional
            Line width of the tile outlines. Default: the reference line width of the style, else 0.5.
        tile_alpha : float, optional
            Fill transparency of the tiles. Default: the reference alpha of the style, else 0.5.
        view : (longitude, latitude), geometry, GeoSeries or GeoDataFrame, optional
            Draw a globe seen from this point, or centered on these geometries, as ``view`` of
            :func:`~carto_flow.globe.plot_globe`. Only for a layout on the sphere (``projection="sphere"``), and
            not together with ``projection``.
        **kwargs
            Forwarded to ``cartogram.plot()`` when ``show_symbols=True``.

        Notes
        -----
        The tiles are drawn in the coordinates of the ``projection`` argument of ``plot()``, also with
        ``show_symbols=False``. Data without a coordinate system is drawn unchanged. Tiles without a position in the
        projection, as behind the horizon of an orthographic one, are left out; ``ValueError`` is raised when no tile
        has a position, or when tiles reach beyond the area that the projection of the layout covers.

        For a layout on the sphere (``projection="sphere"``) the tiles are those of the grid of the whole earth.
        They are drawn like the symbols of ``plot()``: in Equal Earth by default, else in the coordinates of its
        ``projection`` argument, which applies to the tiles also with ``show_symbols=False``. Tiles without a
        position in that projection, as behind the horizon of an orthographic one, are left out.

        With ``view`` the tiles and symbols are drawn as by :func:`~carto_flow.globe.plot_globe`, cut off at the
        horizon, over its ocean and graticule. The symbols then take the arguments ``facecolor``, ``cmap``,
        ``norm``, ``vmin``, ``vmax``, ``center``, ``categorical``, ``legend``, ``legend_kwargs``, ``edgecolor``,
        ``linewidth``, ``alpha`` and ``source_gdf`` of ``plot()``; others raise ``TypeError``. In the returned
        result, ``symbols`` holds the fill collections and the legend of the symbols, not a colorbar.
        """
        allowed = self.allowed_tile_indices if show_allowed else None
        return self._draw_tiling(
            cartogram,
            ax,
            show_symbols,
            show_assigned,
            show_unassigned,
            assigned_facecolor,
            unassigned_facecolor,
            tile_edgecolor,
            tile_linewidth,
            tile_alpha,
            marked=allowed is not None,
            allowed_set=set(allowed.tolist()) if allowed is not None else set(),
            allowed_edgecolor=allowed_edgecolor,
            marked_linewidth=1.5,
            view=view,
            **kwargs,
        )


# Import at end to avoid circular import
if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from ..plot_results import TilingPlotResult
    from ..result import SymbolCartogram
    from ..styling import Styling
