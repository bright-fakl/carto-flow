"""Layout ABC, registry, and shared helpers."""

from __future__ import annotations

import dataclasses
import numbers
import warnings
from abc import ABC, abstractmethod
from typing import Any, ClassVar, Literal, NoReturn

import numpy as np
from numpy.typing import NDArray

from ..symbols import CircleSymbol, Symbol
from ._aspect import is_unit_aspect
from .data_prep import LayoutData
from .layout_result import LayoutResult, Transform


def _apply_kwargs_to_options(options: Any, kwargs: dict) -> Any:
    """Apply kwargs to a dataclass options instance. Raises on unknown keys.

    Parameters
    ----------
    options : dataclass instance
        Options to update.
    kwargs : dict
        Keyword arguments to apply.

    Returns
    -------
    dataclass instance
        Updated options (new instance, original unchanged).

    Raises
    ------
    TypeError
        If kwargs contains unknown keys.

    """
    if not kwargs:
        return options
    unknown = {k for k in kwargs if not hasattr(options, k)}
    if unknown:
        valid_fields = [f.name for f in dataclasses.fields(options)]
        raise TypeError(f"Unknown option(s): {', '.join(sorted(unknown))}. Valid options: {', '.join(valid_fields)}")
    return dataclasses.replace(options, **kwargs)


def _validate_lattice_options(rotation: Any, offset: Any) -> None:
    """Raise ``ValueError`` unless *rotation* is a finite number and *offset* a pair of finite numbers."""
    from ..tiling import _finite_float, _validated_offset

    _finite_float(rotation, "rotation")
    _validated_offset(offset)


def _orient_tiling(tiling: Any, rotation: Any, offset: Any) -> Any:
    """*tiling* with its lattice rotated by *rotation* degrees about the region center and shifted by *offset*.

    A rotation of 0 and an offset of ``(0, 0)`` return *tiling* itself.
    """
    _validate_lattice_options(rotation, offset)
    if float(rotation) != 0.0:
        tiling = tiling.rotated(float(rotation))
    if tuple(float(v) for v in offset) != (0.0, 0.0):
        tiling = tiling.with_offset(offset)
    return tiling


# ---------------------------------------------------------------------------
# Layout Registry
# ---------------------------------------------------------------------------

_LAYOUT_REGISTRY: dict[str, type] = {}


def register_layout(name: str, cls: type) -> None:
    """Register a layout class by name.

    Parameters
    ----------
    name : str
        Name to register under.
    cls : type[Layout]
        Layout class to register.

    """
    _LAYOUT_REGISTRY[name] = cls


_MIGRATION = "See the 3.0 migration guide."

# Layout keys removed in 3.0.0; each maps to the layout that replaces it.
_REMOVED_LAYOUTS: dict[str, str] = {
    "grid": "tiles",
    "mosaic": "tiles",
}

# Names removed from the package namespaces in 3.0.0; each maps to its replacement (None: no replacement).
_REMOVED_NAMES: dict[str, str | None] = {
    "CirclePackingLayout": "PackingLayout",
    "CirclePackingLayoutOptions": "PackingLayoutOptions",
    "CirclePackingAdvancedOptions": "PackingAdvancedOptions",
    "GridBasedLayout": "TileLayout",
    "MosaicLayout": "TileLayout",
    "GridBasedLayoutOptions": "TileLayoutOptions",
    "MosaicLayoutOptions": "TileLayoutOptions",
    "GridMetrics": "TileMetrics",
    "MosaicMetrics": "TileMetrics",
    "HungarianOptions": None,
    "SymbolShape": None,
    "SymbolOrientation": None,
}


def removed_name(name: str, namespace: dict) -> NoReturn:
    """Raise for an attribute that does not exist in a package namespace.

    A name removed in 3.0.0 raises ``ImportError`` that names the replacement, so that the message
    survives ``from package import name``. Any other name raises ``AttributeError``.
    """
    if name in _REMOVED_NAMES:
        new = _REMOVED_NAMES[name]
        hint = f"use {new}" if new else "there is no replacement"
        raise ImportError(f"{name} was removed in carto-flow 3.0.0; {hint}. {_MIGRATION}")
    raise AttributeError(f"module {namespace['__name__']!r} has no attribute {name!r}")


def get_layout(name: str) -> Layout:
    """Instantiate a registered layout by name.

    Parameters
    ----------
    name : str
        Registered layout name.

    Returns
    -------
    Layout
        New layout instance.

    Raises
    ------
    ValueError
        If name is not registered, or names a layout removed in 3.0.0.

    """
    if name in _REMOVED_LAYOUTS:
        raise ValueError(
            f"The {name!r} layout was removed in carto-flow 3.0.0; use {_REMOVED_LAYOUTS[name]!r}. {_MIGRATION}"
        )
    if name not in _LAYOUT_REGISTRY:
        valid = ", ".join(sorted(_LAYOUT_REGISTRY.keys()))
        raise ValueError(f"Unknown layout {name!r}. Valid layouts: {valid}")
    return _LAYOUT_REGISTRY[name]()


# ---------------------------------------------------------------------------
# Layout ABC
# ---------------------------------------------------------------------------


def group_by_layouts() -> list[str]:
    """Return the registered layout names whose placement honors ``group_by``.

    Returns
    -------
    list[str]
        Registered names, one per supporting layout class (aliases dropped).

    """
    names: list[str] = []
    seen: set[type] = set()
    for name, cls in sorted(_LAYOUT_REGISTRY.items()):
        if getattr(cls, "supports_group_by", False) and cls not in seen:
            seen.add(cls)
            names.append(name)
    return names


def sphere_layouts() -> list[str]:
    """Return the registered layout names that can place symbols on the sphere.

    Returns
    -------
    list[str]
        Registered names, one per supporting layout class (aliases dropped).

    """
    names: list[str] = []
    seen: set[type] = set()
    for name, cls in sorted(_LAYOUT_REGISTRY.items()):
        if getattr(cls, "supports_sphere", False) and cls not in seen:
            seen.add(cls)
            names.append(name)
    return names


def check_group_by_support(layout: Layout, has_group_by: bool) -> None:
    """Raise if ``group_by`` was requested for a layout that ignores it.

    Parameters
    ----------
    layout : Layout
        Layout that will run.
    has_group_by : bool
        Whether the user supplied a ``group_by`` grouping.

    Raises
    ------
    ValueError
        If ``has_group_by`` is True and the layout does not support it.

    """
    if not has_group_by or layout.supports_group_by:
        return
    supported = ", ".join(group_by_layouts()) or "none"
    raise ValueError(
        f"Layout {type(layout).__name__} does not support group_by: it would ignore the "
        f"grouping and place symbols as if it were absent. Layouts that honor group_by: "
        f"{supported}. Drop group_by or use one of those layouts."
    )


def aspect_layouts() -> list[str]:
    """Return the registered layout names that take an aspect ratio for their symbols (``aspect`` of
    ``create_layout``).

    Returns
    -------
    list[str]
        Registered names, one per supporting layout class (aliases dropped).

    """
    names: list[str] = []
    seen: set[type] = set()
    for name, cls in sorted(_LAYOUT_REGISTRY.items()):
        if getattr(cls, "supports_aspect", False) and cls not in seen:
            seen.add(cls)
            names.append(name)
    return names


def check_aspect_support(layout: Layout, aspect: Any) -> None:
    """Raise if *aspect* does not fit *layout*, the one rule for every layout.

    An aspect of 1 for every symbol (or none) fits every layout and shape. Anything else (another number, an array
    with another value, a column or a name derived from the geometry) needs a layout that declares
    ``supports_aspect`` and the shape ``"rectangle"``: ``"square"`` is a rectangle with the aspect 1, and circles have
    no aspect.

    Parameters
    ----------
    layout : Layout
        Layout that will run.
    aspect : Any
        The ``aspect`` argument of ``create_layout``, or the ratios of the symbols; None if not given.

    Raises
    ------
    ValueError
        If *aspect* is not 1 and the layout does not support it, or its ``shape`` is ``"square"`` or ``"circle"``.

    """
    if is_unit_aspect(aspect):
        return
    if not layout.supports_aspect:
        raise ValueError(
            f"Layout {type(layout).__name__} does not support aspect: its symbols have no aspect ratio. "
            f"Layouts that take an aspect: {', '.join(aspect_layouts()) or 'none'}."
        )
    shape = getattr(getattr(layout, "_options", None), "shape", None)
    given = repr(aspect) if isinstance(aspect, (str, numbers.Real)) else "ratios other than 1"
    if shape == "square":
        raise ValueError(f"shape='square' has the aspect 1, got aspect={given}; use shape='rectangle' for other ratios")
    if shape == "circle":
        raise ValueError(f"circles have no aspect, got aspect={given}; use shape='rectangle' (ellipses are planned)")


def check_sphere_support(layout: Layout) -> None:
    """Raise if *layout*, or one of its options, cannot place symbols on the sphere.

    Parameters
    ----------
    layout : Layout
        Layout that will run.

    Raises
    ------
    ValueError
        If the layout has no sphere mode.

    """
    if not layout.supports_sphere:
        raise ValueError(
            f"Layout {type(layout).__name__} does not support projection='sphere'. "
            f"Layouts with a sphere mode: {', '.join(sphere_layouts()) or 'none'}."
        )


class Layout(ABC):
    """Abstract base for layout algorithms.

    Layouts compute positions and transforms, returning immutable LayoutResult.

    Subclasses implement :meth:`_compute`; the public :meth:`compute` validates
    the request first.

    Attributes
    ----------
    supports_group_by : bool
        Whether the layout lets the ``group_by`` grouping affect placement.
        Class-level flag; layouts that only pass the group labels through to
        the result for styling leave it False, and ``group_by`` then raises.
    supports_sphere : bool
        Whether the layout can place symbols on the sphere (``projection="sphere"``).
    supports_aspect : bool
        Whether the symbols of the layout have an aspect ratio, given with ``aspect`` of ``create_layout``. Class-level
        flag; the ratio applies to ``shape="rectangle"``. ``shape="square"`` is a rectangle with the aspect 1; an
        aspect other than 1 raises for it, for circles and for layouts without the flag.
    sphere_on_auto : bool
        Whether ``projection="auto"`` places the symbols on the sphere for data that covers too much of the earth
        for one local projection, when the layout supports the sphere. A layout with ``False`` is then computed in
        the Equal Earth projection, and uses the sphere only when asked for with ``projection="sphere"``.
    default_size_normalization : {"max", "total"}
        Which ``size_normalization`` the pipeline applies when the caller
        does not pass one. Class-level flag; layouts that set their own
        symbol scale from a tile lattice override it.
    needs_point_polygons : bool
        Whether the layout reads polygons for point input (``create_layout`` with points and a ``boundary``).
        Class-level flag; the default False gives the layout the positions and the neighbors of the points only.
        With True, the layout gets one polygon per point: by default the part of the boundary closest to the point
        (``"cell"``), or with the option ``point_shapes="disk"`` a disk around the point.

    """

    supports_group_by: ClassVar[bool] = False
    supports_sphere: ClassVar[bool] = False
    supports_aspect: ClassVar[bool] = False
    sphere_on_auto: ClassVar[bool] = True
    default_size_normalization: ClassVar[Literal["max", "total"]] = "total"
    needs_point_polygons: ClassVar[bool] = False

    def options_unsupported_on_sphere(self) -> list[str]:
        """Names of the options of this layout that its sphere mode does not support."""
        return []

    def compute(self, data: LayoutData, show_progress: bool = True, save_history: bool = False) -> LayoutResult:
        """Validate the request, then run the layout algorithm.

        Parameters
        ----------
        data : LayoutData
            Preprocessed data from prepare_layout_data().
        show_progress : bool
            Display progress feedback during placement.
        save_history : bool
            Record position snapshots per iteration.

        Returns
        -------
        LayoutResult
            Immutable result with canonical symbol and transforms.

        Raises
        ------
        ValueError
            If the data carries a ``group_by`` grouping and the layout does
            not support it.

        Warns
        -----
        UserWarning
            If the layout supports ``group_by`` but the option that acts on
            the grouping is still at its inert default.

        """
        if data.projection == "sphere":
            check_sphere_support(self)
        has_group_by = data.group_ids_G is not None
        check_group_by_support(self, has_group_by)
        check_aspect_support(self, data.aspect)
        if has_group_by:
            message = self._inert_group_by_warning()
            if message is not None:
                warnings.warn(message, UserWarning, stacklevel=2)
        return self._compute(data, show_progress=show_progress, save_history=save_history)

    def _inert_group_by_warning(self) -> str | None:
        """Describe why this layout's grouping force is currently inert.

        Layouts that act on ``group_by`` through an option which defaults to
        a no-op override this to explain which option to set. The default
        returns None (nothing to say).

        Returns
        -------
        str or None
            Warning message, or None when the grouping will take effect.

        """
        return None

    @abstractmethod
    def _compute(self, data: LayoutData, show_progress: bool = True, save_history: bool = False) -> LayoutResult:
        """Run layout algorithm and return immutable result.

        Parameters
        ----------
        data : LayoutData
            Preprocessed data from prepare_layout_data().
        show_progress : bool
            Display progress feedback during placement.
        save_history : bool
            Record position snapshots per iteration.

        Returns
        -------
        LayoutResult
            Immutable result with canonical symbol and transforms.

        """
        ...


# ---------------------------------------------------------------------------
# Shared result builder for the force-based layouts
# ---------------------------------------------------------------------------


def _build_force_layout_result(
    positions: NDArray[np.floating],
    info: dict[str, Any],
    history: list[NDArray[np.floating]] | None,
    data: LayoutData,
    layout_type: str,
    metrics: Any | None = None,
    sim_history: Any | None = None,
    canonical_symbol: Symbol | None = None,
    aspects: NDArray[np.floating] | None = None,
) -> LayoutResult:
    """Build LayoutResult from force-based simulation output.

    Parameters
    ----------
    positions : NDArray[np.floating]
        Final symbol positions, shape (n, 2).
    info : dict
        Simulation statistics.
    history : list[NDArray[np.floating]] or None
        Legacy position snapshots, used when ``sim_history`` is None.
    data : LayoutData
        Preprocessed input the layout ran on.
    layout_type : str
        Registry key of the layout that produced the result, recorded on
        the result as provenance.
    metrics : Any, optional
        Typed final metrics for the layout.
    sim_history : Any, optional
        Typed per-iteration history for the layout.
    canonical_symbol : Symbol, optional
        Symbol the sizes refer to (the half-extent of its unit polygon scaled by the size). Default: a circle.
    aspects : (n,) array, optional
        Width / height of each rectangle, if the symbols differ in it; see ``LayoutResult.aspects``.

    Returns
    -------
    LayoutResult
        Immutable result with canonical symbol and transforms.

    """
    # Compute base_size as average size
    base_size = float(np.mean(data.sizes))

    # Create transforms (position + scale, no rotation/reflection)
    transforms = [
        Transform(
            position=(float(positions[i, 0]), float(positions[i, 1])),
            scale=float(data.sizes[i] / base_size) if base_size > 0 else 1.0,
        )
        for i in range(len(positions))
    ]

    # Extract CRS from source_gdf (use WKT to preserve projection info)
    crs = None
    if data.projection == "sphere":  # the positions of the transforms are stored in the plane of the sphere
        from ...geo_utils.plane import plane_crs

        crs = plane_crs().to_wkt()
    elif data.source_gdf.crs is not None:
        crs = data.source_gdf.crs.to_wkt()

    # Fall back to legacy SimulationHistory(positions=...) when no typed history given
    if sim_history is None:
        from .layout_result import SimulationHistory

        if history is not None:
            sim_history = SimulationHistory(positions=history)

    return LayoutResult(
        canonical_symbol=canonical_symbol if canonical_symbol is not None else CircleSymbol(),
        aspects=aspects,
        transforms=transforms,
        base_size=base_size,
        positions=data.geometry_positions if data.geometry_positions is not None else data.positions,
        sizes=data.sizes,
        adjacency=data.adjacency,
        bounds=data.bounds,
        crs=crs,
        layout_type=layout_type,
        history=sim_history,
        metrics=metrics,
        valid_mask=data.valid_mask,
        source_indices=data.source_indices,
        group_ids=data.group_ids,
        projection=data.projection,
    )
