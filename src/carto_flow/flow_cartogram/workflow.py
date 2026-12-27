"""
Workflow class for iterative cartogram refinement.

This module provides the CartogramWorkflow class for managing iterative
cartogram refinement workflows. It stores a sequence of Cartogram objects
and provides methods for morphing, multi-resolution morphing, and state
management.

Classes
-------
CartogramWorkflow
    Container for managing cartogram refinement workflows.

Examples
--------
>>> from carto_flow import CartogramWorkflow, MorphOptions
>>>
>>> workflow = CartogramWorkflow(gdf, 'population')
>>> _ = workflow.morph()                      # Initial morph
>>> _ = workflow.morph(mean_tol=0.01)         # Refine with tighter tolerance
>>>
>>> # Access results
>>> _ = workflow.original                     # Initial unmorphed state
>>> _ = workflow.last                         # Most recent result
>>> _ = workflow[1]                           # First morph result
>>>
>>> # Export
>>> gdf_result = workflow.to_geodataframe()
"""

import copy
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal, cast

import geopandas as gpd
import numpy as np
import pyproj

from ..geo_utils.components import compute_polygon_components
from ..geo_utils.landmark_sets import check_sets, is_transient, join_geometries
from ..geo_utils.plane import plane_crs, read_to_plane
from ..geo_utils.projection import fits_flat_projection, resolve_projection, warn_off_the_map
from ..geo_utils.validity import check_input, collections_to_polygons, reject_points_with_value
from ._regions import PlaneRegions, SphereRegions
from ._state import State, mark_added, mark_points
from .algorithm import morph_geometries
from .cartogram import Cartogram
from .errors import compute_error_metrics, floor_areas
from .grid import Grid, LadderSpec, build_multilevel_grids
from .history import CartogramSnapshot, History
from .options import MorphOptions, MorphStatus
from .resolution import (
    MAX_RESOLUTION,
    auto_levels,
    auto_start,
    check_grid,
    check_resolution,
    check_segments,
    smallest_resolution,
    warn_small_targets,
)
from .sphere_component_flow import carry_components, sphere_polygon_components
from .sphere_landmarks import coords_to_plane, landmarks_to_plane

__all__ = ["CartogramWorkflow"]

# Unit conversion factors: value is how many m² equal one unit
# e.g., 1 km² = 1e6 m²
_AREA_UNIT_SCALES = {
    "m2": 1.0,
    "km2": 1e6,
    "ha": 1e4,  # hectare = 10,000 m²
    "acre": 4046.8564224,  # 1 acre ≈ 4046.86 m²
    "sqft": 0.09290304,  # 1 sq ft = 0.0929 m²
    "sqmi": 2.589988e6,  # 1 sq mile ≈ 2.59 km²
}


def _reproject_coords(coords: Any, source: Any, target: Any) -> Any:
    """Displacement coordinates in another coordinate system, in the format they were given in."""
    from .algorithm import _convert_coords_to_input_format, _detect_coordinate_format, _normalize_coordinates

    fmt, size = _detect_coordinate_format(coords)
    xy = np.asarray(_normalize_coordinates(coords, fmt), dtype=float)
    transformer = pyproj.Transformer.from_crs(source, target, always_xy=True)
    return _convert_coords_to_input_format(np.column_stack(transformer.transform(xy[:, 0], xy[:, 1])), fmt, size)


def _get_crs_area_unit(gdf: Any) -> str:
    """Detect the area unit from a GeoDataFrame's CRS.

    Raises
    ------
    ValueError
        If CRS is None or has an unrecognized unit.
    """
    if gdf.crs is None:
        raise ValueError(
            "Cannot determine area units: GeoDataFrame has no CRS. "
            "Either set a CRS or use area_scale in MorphOptions instead of density_per."
        )

    try:
        unit_name = gdf.crs.axis_info[0].unit_name.lower()
    except (AttributeError, IndexError) as e:
        raise ValueError(
            f"Cannot determine area units from CRS: {gdf.crs}. Use area_scale in MorphOptions instead of density_per."
        ) from e

    if "metre" in unit_name or "meter" in unit_name:
        return "m2"
    elif "foot" in unit_name or "feet" in unit_name:
        return "sqft"
    elif "kilometre" in unit_name or "kilometer" in unit_name:
        return "km2"
    else:
        raise ValueError(
            f"Unrecognized CRS unit: '{unit_name}'. "
            f"Supported units: metre, foot, kilometre. "
            "Use area_scale in MorphOptions instead of density_per."
        )


def _compute_area_scale(source_unit: str, target_unit: str) -> float:
    """Compute scale factor to convert areas from source to target units."""
    if source_unit not in _AREA_UNIT_SCALES:
        raise ValueError(f"Unknown source unit: {source_unit}")
    if target_unit not in _AREA_UNIT_SCALES:
        raise ValueError(f"Unknown target unit: {target_unit}. Supported: {list(_AREA_UNIT_SCALES.keys())}")
    return _AREA_UNIT_SCALES[source_unit] / _AREA_UNIT_SCALES[target_unit]


class CartogramWorkflow:
    """
    Workflow for iterative cartogram refinement.

    Manages a sequence of Cartogram objects where index 0 is the original
    (unmorphed) state. Provides methods for morphing, multi-resolution
    morphing, and state management.

    Parameters
    ----------
    gdf : GeoDataFrame
        GeoDataFrame containing polygon geometries and data values.
    column : str
        Name of the column containing data values for cartogram generation.
    landmarks : dict of str to GeoDataFrame, optional
        Named sets of points, lines or polygons to move with the geometries. A set whose name starts with an
        underscore is not kept in the history: it is only part of the input state and of the returned states.
    coords : array-like, optional
        Coordinates for displacement field computation.
    options : MorphOptions, optional
        Base options for morphing.
    density_per : {'m2', 'km2', 'ha', 'acre', 'sqft', 'sqmi'}, optional
        Unit for density calculations. If specified, automatically computes
        the appropriate area_scale based on the GeoDataFrame's CRS units.
    validate : bool, default=True
        Whether to check the input first (see :func:`~carto_flow.geo_utils.validate_geometries`): invalid, empty or
        null geometries and values that are not finite or are negative raise a ValueError that names the rows;
        overlapping polygons and geographic coordinates give a warning. A polygon collapsed to a single point
        (zero area) is accepted if its value is zero: it keeps zero area and density 0. With a nonzero value it
        raises a ValueError, because a region without area cannot grow.
    projection : "auto", None, "sphere" or CRS, default "auto"
        The coordinates the cartograms of the workflow are computed in, as in
        :func:`~carto_flow.flow_cartogram.create_flow_cartogram`. It is selected from the data and *options* when the
        workflow is created. A workflow that computes on the sphere raises an error for a later option or a ladder of
        grids that the sphere does not support.

    Examples
    --------
    >>> workflow = CartogramWorkflow(gdf, 'population')
    >>> _ = workflow.morph()                      # Initial morph
    >>> _ = workflow.morph(mean_tol=0.01)         # Refine
    >>>
    >>> # With density in people per km²
    >>> workflow = CartogramWorkflow(gdf, 'population', density_per='km2')
    >>> _ = workflow.morph()
    >>>
    >>> # Access results
    >>> _ = workflow.original                     # Initial state
    >>> _ = workflow.last                         # Most recent
    >>> _ = workflow[1]                           # First morph result
    >>>
    >>> # Export
    >>> gdf_result = workflow.to_geodataframe()
    """

    def __init__(
        self,
        gdf: Any,
        column: str,
        landmarks: Any = None,
        coords: Any = None,
        options: MorphOptions | None = None,
        density_per: Literal["m2", "km2", "ha", "acre", "sqft", "sqmi"] | None = None,
        validate: bool = True,
        projection: Any = "auto",
        _state: State | None = None,
    ):
        # _state: the map of a sphere result, one region per row of gdf, which then stands for the polygons of gdf
        landmarks = check_sets(landmarks)
        asked = options is not None and options.domain == "sphere"
        if asked and not (isinstance(projection, str) and projection == "sphere"):
            raise ValueError("MorphOptions(domain=...) is set by the cartogram functions; pass projection='sphere'")
        unsupported = options._unsupported_on_sphere() if options is not None else []
        gdf = collections_to_polygons(gdf)
        self._resolution = resolve_projection(
            gdf, projection, unsupported=unsupported, method="the flow cartogram", stacklevel=4
        )
        # On the sphere the whole workflow runs in the equal-area plane of the sphere
        self._domain = "sphere" if self._resolution.sphere else "plane"
        sphere_map = marks = None
        # whether a flat projection would hold the input, which the warning about the grid of the sphere then names
        self._local = False
        if self._resolution.sphere:
            self._local = fits_flat_projection(gdf)
            if _state is None:
                gdf, sphere_map = read_to_plane(gdf, check=validate)
            else:
                polygons = gpd.GeoSeries(_state.geometries(), index=gdf.index, crs=gdf.crs)
                gdf = gdf.set_geometry(polygons.rename(gdf.geometry.name)).set_crs(plane_crs(), allow_override=True)
            options = (options or MorphOptions()).copy_with(domain="sphere")
            if coords is not None:
                # given in the coordinate system of the input, which the sphere takes as longitude and latitude
                input_crs = cast("pyproj.CRS", self._resolution.input_crs)  # the sphere needs one
                if not input_crs.is_geographic:
                    coords = _reproject_coords(coords, input_crs, input_crs.geodetic_crs)
                coords = coords_to_plane(coords)
            if landmarks is not None:
                landmark_crs = self._resolution.input_crs
                landmarks = {
                    name: landmarks_to_plane(frame.set_crs(landmark_crs) if frame.crs is None else frame)
                    for name, frame in landmarks.items()
                }
        elif self._resolution.reprojected:
            gdf, marks = self._resolution.forward_marked(gdf)
            if landmarks is not None:
                landmarks = {name: self._resolution.forward(frame) for name, frame in landmarks.items()}
            if coords is not None:
                coords = _reproject_coords(coords, self._resolution.input_crs, self._resolution.crs)

        if validate:
            # A region collapsed to a point is valid input if its value is zero: it stays a point that the flow moves.
            check_input(gdf, column, coverage=True, zero="ok", stacklevel=3)
            reject_points_with_value(gdf, gdf[column])

        # Handle density_per by computing area_scale
        if density_per is not None:
            source_unit = _get_crs_area_unit(gdf)
            area_scale = _compute_area_scale(source_unit, density_per)

            if options is None:
                options = MorphOptions(area_scale=area_scale)
            else:
                options = options.copy_with(area_scale=area_scale)

        self._sphere_areas: np.ndarray | None = None
        self._original_gdf = gdf.copy()
        # the state of the input with its added points marked: on the sphere, and in a projection that added points
        # where edges would cross
        self._input_state: State | None
        if self._resolution.sphere:
            self._input_state = self._sphere_state(sphere_map) if _state is None else _state
        else:
            self._input_state = None if marks is None else self._plane_state(marks)
        self._column = column
        self._original_landmarks = landmarks
        self._coords0 = coords
        # Probe points, uniform in every region, carried with the landmarks to measure the crowding near the borders
        self._probe_xy0 = None
        self._probe_region = None
        if options is not None and options.landmark_probes > 0 and (landmarks is not None or coords is not None):
            from .landmarks import probe_points

            self._probe_xy0, self._probe_region = probe_points(
                self._original_gdf.geometry.values, options.landmark_probes
            )
        self._results: list[Cartogram] = [self._create_initial_cartogram(coords, options or MorphOptions())]

    def _plane_state(self, marks: Any) -> State:
        """The state of the input in the plane, with the points added where edges would cross marked."""
        state = State.of(PlaneRegions(self._original_gdf.geometry.values))
        return mark_points(state, marks.points, marks.start, marks.end, marks.at, 1e-6)

    def _sphere_state(self, map_: Any) -> State:
        """The state of the input on the sphere, with the points that reading it added marked."""
        if map_ is None:  # a row that is not a polygon, which the regions name in their error
            return State.of(SphereRegions.from_plane(self._original_gdf.geometry.values))
        return mark_added(State.of(SphereRegions.from_map(map_)), map_)

    def _areas(self) -> np.ndarray:
        """Areas of the input regions: on the sphere, those with the shortest paths as edges."""
        if self._domain != "sphere":
            return np.array(self._original_gdf.area)
        if self._sphere_areas is None:
            self._sphere_areas = self._input_state.regions().compute_areas()  # type: ignore[union-attr]
        return self._sphere_areas.copy()

    def _create_initial_cartogram(
        self,
        coords: Any,
        options: MorphOptions,
    ) -> Cartogram:
        """Create Cartogram representing original (unmorphed) state."""
        geometries = self._original_gdf.geometry.values
        values = np.array(self._original_gdf[self._column])
        original_areas = self._areas()
        target_areas = np.sum(original_areas) * values / np.sum(values)

        errors = compute_error_metrics(original_areas, target_areas, eps=floor_areas(target_areas, options.error_floor))
        # Apply area_scale for density calculation (e.g., m² to km²)
        density = np.divide(
            values, original_areas * options.area_scale, out=np.zeros(len(values)), where=original_areas > 0
        )
        landmarks_geoms = None if self._original_landmarks is None else join_geometries(self._original_landmarks)

        snapshot = CartogramSnapshot(
            iteration=0,
            geometry=geometries,
            errors=errors,
            density=density,
            landmarks=landmarks_geoms,
            coords=coords,
            probe_positions=self._probe_xy0,
            probe_area_scaling=np.ones(len(self._probe_xy0)) if self._probe_xy0 is not None else None,
            _state=self._input_state,
        )

        return Cartogram(
            snapshots=History([snapshot]),
            status=MorphStatus.ORIGINAL,
            niterations=0,
            duration=0.0,
            options=options,
            grid=options.grid if isinstance(options.grid, Grid) else None,
            _resolution=self._resolution,
            _source_gdf=self._original_gdf,
            _source_landmarks=self._original_landmarks,
            _value_column=self._column,
            _source_coords=self._coords0,
            _probe_region=self._probe_region,
        )

    # ========================================================================
    # Core Morphing Methods
    # ========================================================================

    def morph(
        self,
        options: MorphOptions | None = None,
        **overrides,
    ) -> Cartogram:
        """
        Morph geometries (initial or refinement).

        Parameters
        ----------
        options : MorphOptions, optional
            Complete options replacement. If None, uses previous options.
        **overrides
            Individual option overrides applied to previous options.
            Example: mean_tol=0.01, dt=0.3

        Returns
        -------
        Cartogram
            The morphing result (also appended to workflow).

        Examples
        --------
        >>> _ = workflow.morph()  # Use default/previous options
        >>> _ = workflow.morph(options=MorphOptions.preset_fast())
        >>> _ = workflow.morph(mean_tol=0.01, n_iter=200)
        """
        effective_options = self._effective_options(options, overrides)
        spec = effective_options.grid_spec
        if isinstance(spec, LadderSpec):
            return self._returned(self._run_ladder(spec, effective_options), ladder=True)
        return self._returned(self._morph(effective_options, check=True))

    def _returned(self, result: Cartogram, ladder: bool = False) -> Cartogram:
        """``result``, after the warnings about what it holds."""
        if self._resolution is not None:
            warn_off_the_map(result._computed_geometry(), self._resolution.crs, stacklevel=4)
        self._warn_small_targets(result, ladder)
        return self._warn_if_stalled(result, suggest_auto=self._auto_grid_applies(result, ladder))

    def _auto_grid_applies(self, result: Cartogram, ladder: bool) -> bool:
        """Whether ``grid="auto"`` can improve on the run: a single grid in the plane, coarser than its finest level."""
        grid = result.grid
        return not ladder and self._domain != "sphere" and grid is not None and max(grid.sx, grid.sy) < MAX_RESOLUTION

    def _warn_small_targets(self, result: Cartogram, ladder: bool) -> None:
        """Warn when a run that did not converge leaves regions with a target below a grid cell off."""
        errors = result.get_errors()
        if result.status == MorphStatus.CONVERGED or errors is None or result.grid is None:
            return
        values = np.asarray(self._original_gdf[self._column], dtype=float)
        cell = float(result.grid.dx * result.grid.dy)
        options = result.options
        targets = np.asarray(self._original_gdf.area).sum() * values / values.sum()
        # What resolves the regions depends on the sphere and on the grids up to the finest one: the warning before the
        # run says it, and this one does not repeat it
        needed = smallest_resolution(result.grid.bounds, targets, 0.0, False)
        if self._domain == "sphere" or needed is None or needed > MAX_RESOLUTION:
            advice = "See the Grid resolution warning of this run."
            if self._auto_grid_applies(result, ladder):
                advice += ' grid="auto" can bring the regions closer to their targets.'
        elif ladder:
            advice = "Use a finer grid."
        else:
            advice = 'Use a finer grid or grid="auto".'
        warn_small_targets(
            errors.log_errors,
            targets,
            cell,
            options.max_tol,  # type: ignore[union-attr]
            options.area_tol_cells * cell,  # type: ignore[union-attr]
            advice,
            stacklevel=5,
        )

    @staticmethod
    def _warn_if_stalled(result: Cartogram, suggest_auto: bool = False) -> Cartogram:
        """Warn that a run ended as stalled and what can improve it; returns ``result``.

        ``suggest_auto`` names ``grid="auto"`` as a remedy.
        """
        errors = result.get_errors()
        if result.status == MorphStatus.STALLED and errors is not None:
            auto = (
                'MorphOptions(grid="auto") morphs on successively finer grids and often reaches the targets more '
                "closely, at the cost of run time and memory. "
                if suggest_auto
                else ""
            )
            warnings.warn(
                f"The morph stalled after {result.niterations} iterations (mean error {errors.mean_error_pct:.2g} %, "
                f"max {errors.max_error_pct:.3g} %). {auto}The regions that are still off may keep improving: "
                "workflow.morph(stall_patience=None, n_iter=N) continues from the best iterate with the stall rule "
                "off and runs N more iterations; other options (a finer grid=, a looser max_tol=) can be passed in the same call.",
                UserWarning,
                stacklevel=4,
            )
        return result

    def _effective_options(self, options: MorphOptions | None, overrides: dict) -> MorphOptions:
        """Options of a pass: the given ones, or the previous ones with the overrides applied."""
        if options is not None:
            effective_options = copy.deepcopy(options)
        else:
            effective_options = copy.deepcopy(self._results[-1].options)  # type: ignore[assignment]
            if self._domain == "sphere":
                # _morph checks the options against the sphere, with a message that says how to get them
                effective_options.domain = "plane"
            for key, value in overrides.items():
                if hasattr(effective_options, key):
                    setattr(effective_options, key, value)
                else:
                    raise AttributeError(f"MorphOptions has no attribute '{key}'")
        return effective_options

    def _morph(self, effective_options: MorphOptions, check: bool) -> Cartogram:
        """One morphing pass with resolved options; ``check`` warns about the grid resolution."""
        if effective_options.domain == "sphere" and self._domain != "sphere":
            raise ValueError("the projection is set when the workflow is created; create a new CartogramWorkflow")
        if self._domain == "sphere":
            if unsupported := effective_options._unsupported_on_sphere():
                raise ValueError(
                    f"this workflow computes on the sphere, which does not support: {', '.join(unsupported)}. Create "
                    "the workflow with these options, or with projection=None or an equal-area coordinate system"
                )
            if effective_options.domain != "sphere":
                effective_options = effective_options.copy_with(domain="sphere")
        latest = self._results[-1].best
        values = np.array(self._original_gdf[self._column])

        # Compute target density from original data (invariant across refinements)
        # Apply area_scale for consistent density units (e.g., m² to km²)
        original_areas = self._areas()
        scaled_areas = original_areas * effective_options.area_scale
        target_density = float(np.sum(values) / np.sum(scaled_areas))

        if check:
            bounds = effective_options._calculate_bounds_from_geometries(latest.geometry)  # type: ignore[union-attr]
            grid = effective_options.get_grid(bounds)
            spec = effective_options.grid_spec
            check_grid(
                grid,
                bounds,
                np.sum(original_areas) * values / np.sum(values),
                0.0 if self._domain == "sphere" else getattr(spec, "margin", 0.5),
                getattr(spec, "square", False),
                sphere=self._domain == "sphere",
                local=getattr(self, "_local", False),  # absent in workflows saved by earlier versions
            )
            check_segments(
                latest.geometry,  # type: ignore[union-attr]
                np.sum(original_areas) * values / np.sum(values),
                max(grid.dx, grid.dy),
                5,
            )

        # the landmasses are those of the input: a morphed map can have other ones
        labels = None
        if effective_options.component_scaling == "flow":
            if self._domain == "sphere":
                input_rings = self._input_state.regions()  # type: ignore[union-attr]
                latest_rings = latest._state.regions()  # type: ignore[union-attr]
                labels = carry_components(sphere_polygon_components(input_rings), input_rings, latest_rings)
            else:
                first = self._results[0].best.geometry  # type: ignore[union-attr]
                labels = compute_polygon_components(first)[0]  # type: ignore[arg-type]

        transient = None
        if self._original_landmarks is not None:
            transient = np.concatenate([
                np.full(len(frame), is_transient(name)) for name, frame in self._original_landmarks.items()
            ])

        result = morph_geometries(
            geometries=latest.geometry,  # type: ignore[union-attr]
            _labels=labels,
            values=values,
            target_density=target_density,
            landmarks=latest.landmarks,  # type: ignore[union-attr]
            _transient_landmarks=transient,
            probes=latest.probe_positions,  # type: ignore[union-attr]
            coords=latest.coords,  # type: ignore[union-attr]
            options=effective_options,
            _start=latest._state,  # type: ignore[union-attr]
        )

        # The area scaling of the landmarks, the probes and the coordinates accumulates over the passes
        previous = self._results[-1]
        for name in ("landmark_area_scaling", "probe_area_scaling", "coords_area_scaling"):
            before = getattr(previous.best, name, None) if previous.best is not None else None
            for snapshot in result.snapshots.snapshots:
                current = getattr(snapshot, name)
                if current is None:
                    continue
                if before is not None:
                    setattr(snapshot, name, before * current)
                elif previous.status != MorphStatus.ORIGINAL:
                    setattr(snapshot, name, None)  # an earlier pass had none

        # Set source references for to_geodataframe()
        result._source_gdf = self._original_gdf
        result._source_coords = self._coords0
        result._probe_region = self._probe_region
        result._source_landmarks = self._original_landmarks
        result._value_column = self._column
        result._resolution = self._resolution

        self._results.append(result)
        return result

    def morph_multiresolution(
        self,
        min_resolution: int | Literal["auto"] = 128,
        levels: int | Literal["auto"] = 3,
        margin: float = 0.5,
        square: bool = True,
        options: MorphOptions | list[MorphOptions] | None = None,
    ) -> Cartogram:
        """
        Multi-resolution morphing with progressive refinement.

        Each level is stored as a separate Cartogram in the workflow.

        Parameters
        ----------
        min_resolution : int or "auto", default=128
            Resolution of the coarsest (first) grid level. Each subsequent
            level doubles this, up to ``min_resolution * 2^(levels-1)``.
            ``"auto"`` takes the smallest power of two from 64 to 512 at which
            the smallest target region covers at least 2.5 cells (512 if none does).
        levels : int or "auto", default=3
            Number of resolution levels. ``"auto"`` doubles up to a finest grid
            of 2048; the morph ends at the first level that converges.
        margin : float, default=0.5
            Margin around data bounds for grid creation.
        square : bool, default=True
            Whether to create square grids.
        options : MorphOptions, list[MorphOptions], or None
            Options for each level. When a single MorphOptions is provided (or
            None), the same options are used at every level. When a list is
            provided, each entry maps directly to a level. With a single
            MorphOptions, its ``n_iter`` is the total number of iterations of
            the ladder, and each level may use what is left; with a list, every
            level has its own ``n_iter``.

        Returns
        -------
        Cartogram
            Final level result (also accessible via self.last).

        Examples
        --------
        >>> _ = workflow.morph_multiresolution(min_resolution=128, levels=3)
        >>> for cartogram in workflow:
        ...     print(cartogram.status, cartogram.get_errors().mean_error_pct)
        original ...
        converged ...
        converged ...
        """
        if self._domain == "sphere":
            raise ValueError(
                "this workflow computes on the sphere, which does not support a ladder of grids; use morph(), or create "
                "the workflow with projection=None or an equal-area coordinate system"
            )
        spec = LadderSpec(min_resolution, levels, margin, square)
        return self._returned(self._run_ladder(spec, options), ladder=True)

    def _run_ladder(self, spec: LadderSpec, options: MorphOptions | list[MorphOptions] | None) -> Cartogram:
        """Run the levels of ``spec`` from coarse to fine, one pass each, ending at the first converged level.

        With one ``MorphOptions`` (or None), its ``n_iter`` is the total number of iterations of the ladder: each
        level may use what is left. With a list, every level has its own ``n_iter``.
        """
        margin, square = spec.margin, spec.square
        min_resolution, levels = spec.min_resolution, spec.levels
        bounds = self._original_gdf.total_bounds
        values = np.asarray(self._original_gdf[self._column], dtype=float)
        areas = np.asarray(self._original_gdf.area)
        targets = areas.sum() * values / values.sum()
        if min_resolution == "auto":
            min_resolution = auto_start(bounds, targets, margin, square)
        if levels == "auto":
            levels = auto_levels(min_resolution)
        check_resolution(bounds, targets, min_resolution, levels, margin, square)
        grids = build_multilevel_grids(
            bounds,
            min_resolution,
            levels,
            margin=margin,
            square=square,
        )
        check_segments(self._original_gdf.geometry, targets, max(grids[-1].dx, grids[-1].dy), 4)

        # Normalize options
        if options is None:
            options_list = [copy.deepcopy(self._results[-1].options) for _ in range(levels)]
        elif isinstance(options, MorphOptions):
            options_list = [copy.deepcopy(options) for _ in range(levels)]
        else:
            if len(options) != levels:
                raise ValueError(f"Options length ({len(options)}) must match levels ({levels})")
            options_list = [copy.deepcopy(opt) for opt in options]

        remaining: int | None = None if isinstance(options, list) else options_list[0].n_iter  # type: ignore[union-attr]
        for level, (grid, level_options) in enumerate(zip(grids, options_list, strict=False)):
            if remaining is not None:
                if remaining < 1:
                    break
                level_options.n_iter = remaining  # type: ignore[union-attr]
            level_options.grid = grid  # type: ignore[union-attr]
            if not isinstance(options, list) and level < len(grids) - 1:
                # the coarse levels cannot resolve their smallest regions: they would use the iterations of the finest
                level_options.wait_for_lagging_regions = False  # type: ignore[union-attr]
            # the same area at every level: area_tol_cells counts cells of the finest grid
            level_options.area_tol_cells *= (grids[-1].dx * grids[-1].dy) / (grid.dx * grid.dy)  # type: ignore[union-attr]
            level_options.progress_message = (  # type: ignore[union-attr]
                f"{'Refining' if self.is_morphed else 'Morphing'} with {grid.sx}x{grid.sy} grid"
            )

            if level > 0 and str(level_options.component_scaling).startswith("prescale"):  # type: ignore[union-attr]
                # Pre-scaling is a one-time correction on the initial geometry; suppress it on refinement levels where
                # geometry is already scaled. "flow" runs on every level.
                level_options.component_scaling = "none"  # type: ignore[union-attr]

            result = self._morph(level_options, check=False)  # type: ignore[arg-type]
            if remaining is not None:
                remaining -= result.niterations

            if result.status == MorphStatus.CONVERGED:
                break

        return self.last

    # ========================================================================
    # Container Access
    # ========================================================================

    def __len__(self) -> int:
        """Number of results (including original)."""
        return len(self._results)

    def __getitem__(self, idx: int) -> Cartogram:
        """Get result by index (0 = original)."""
        return self._results[idx]

    def __iter__(self) -> Iterator[Cartogram]:
        """Iterate over all results."""
        return iter(self._results)

    @property
    def original(self) -> Cartogram:
        """The original (unmorphed) state."""
        return self._results[0]

    @property
    def last(self) -> Cartogram:
        """The most recent result."""
        return self._results[-1]

    @property
    def results(self) -> list[Cartogram]:
        """All results (copy of list)."""
        return self._results.copy()

    @property
    def is_morphed(self) -> bool:
        """Whether any morphing has been performed."""
        return len(self._results) > 1

    # ========================================================================
    # GeoDataFrame Export
    # ========================================================================

    def to_geodataframe(
        self,
        run_id: int | None = None,
        iteration: int | None = None,
        include_errors: bool = True,
        include_density: bool = True,
        repair: bool = False,
        line_tolerance: float | None = None,
    ) -> Any:
        """
        Export a cartogram result as GeoDataFrame.

        Parameters
        ----------
        run_id : int, optional
            Which result to export (default: last).
        iteration : int, optional
            Which iteration snapshot (default: latest in result).
        include_errors : bool, default=True
            Add '_morph_error_pct' column.
        include_density : bool, default=True
            Add '_morph_density' column.
        repair : bool, default=False
            Make invalid (self-intersecting) regions valid; this adds vertices (see
            :meth:`Cartogram.to_geodataframe`).
        line_tolerance : float, optional
            On the sphere, add points where the straight lines of the table are more than this distance in meters from
            the shortest paths of the cartogram (see :meth:`Cartogram.get_geometry`).

        Returns
        -------
        GeoDataFrame
            Copy of original with morphed geometry and optional metrics.
        """
        cartogram = self._results[run_id] if run_id is not None else self.last
        return cartogram.to_geodataframe(
            iteration=iteration,
            include_errors=include_errors,
            include_density=include_density,
            repair=repair,
            line_tolerance=line_tolerance,
        )

    def to_geojson(
        self,
        path: "str | Path | None" = None,
        to_wgs84: bool = False,
        run_id: int | None = None,
        iteration: int | None = None,
        include_errors: bool = True,
        include_density: bool = True,
        repair: bool = False,
        line_tolerance: float | None = None,
    ) -> "str | None":
        """Export a cartogram result as GeoJSON.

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
        run_id, iteration, include_errors, include_density, repair, line_tolerance
            As in :meth:`to_geodataframe`.

        Returns
        -------
        str or None
            The GeoJSON text if ``path`` is None, otherwise None.
        """
        from .._geojson import geodataframe_to_geojson

        return geodataframe_to_geojson(
            self.to_geodataframe(
                run_id=run_id,
                iteration=iteration,
                include_errors=include_errors,
                include_density=include_density,
                repair=repair,
                line_tolerance=line_tolerance,
            ),
            path,
            to_wgs84,
        )

    # ========================================================================
    # State Management
    # ========================================================================

    def pop(self, n: int = 1) -> list[Cartogram]:
        """
        Remove and return the last n results.

        Cannot remove the original (index 0).

        Parameters
        ----------
        n : int, default=1
            Number of results to remove.

        Returns
        -------
        list[Cartogram]
            The removed cartograms.

        Raises
        ------
        ValueError
            If attempting to remove the original state.
        """
        if n >= len(self._results):
            raise ValueError("Cannot remove original state")
        removed = self._results[-n:]
        self._results = self._results[:-n]
        return removed

    def reset(self) -> None:
        """Remove all morph results, keeping only original."""
        self._results = [self._results[0]]

    # ========================================================================
    # Representation
    # ========================================================================

    def __repr__(self) -> str:
        """Concise string representation."""
        n_geoms = len(self._original_gdf)
        n_results = len(self._results)
        status = self.last.status.value

        if self.is_morphed:
            errors = self.last.get_errors()
            error_str = f", mean_error={errors.mean_error_pct:.1f}%" if errors else ""
        else:
            error_str = ""

        return f"CartogramWorkflow(geoms={n_geoms}, runs={n_results}, status={status}{error_str})"
