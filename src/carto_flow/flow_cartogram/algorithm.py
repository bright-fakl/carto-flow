"""
Core morphing algorithm for cartogram generation.

Low-level cartogram algorithm working directly with shapely geometries.

Functions
---------
morph_geometries
    Core morphing function for shapely geometries.

Examples
--------
>>> from carto_flow.flow_cartogram import morph_geometries, MorphOptions
>>> from shapely.geometry import Polygon
>>>
>>> polygons = [Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])]
>>> values = [100]
>>> options = MorphOptions(n_iter=50)
>>>
>>> result = morph_geometries(polygons, values, options=options)
>>> morphed = result.best.geometry
"""

import time
import warnings
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import shapely
import tqdm

from ..geo_utils.components import compute_polygon_components
from ..geo_utils.geometry import (
    GeometryCoordinates,
    reconstruct_geometries,
    unpack_geometries,
)
from ..geo_utils.projection import Resolution
from ..geo_utils.validity import collapsed_indices, invalid_indices
from ._sphere import SphereVelocityComputer
from .cartogram import Cartogram
from .component_flow import ComponentFlow, component_flow
from .density import DensityModulator, compute_density_field_from_geometries
from .displacement import (
    accumulate_log_area_scaling,
    displace_coords_numba,
    field_divergence,
    max_abs_velocity,
    max_velocity_magnitude,
)
from .errors import compute_error_metrics, count_unresolved, effective_log_errors, floor_areas, lagging_error
from .history import (
    CartogramInternalsSnapshot,
    CartogramSnapshot,
    ConvergenceHistory,
    History,
)
from .options import VALIDITY_REPAIR_CROSSINGS, VALIDITY_REPAIR_QUADTREE, MorphOptions, MorphStatus
from .recompute import score_rose, should_recompute
from .sphere_component_flow import sphere_component_flow, sphere_polygon_components
from .sphere_landmarks import SphereLandmarks, move_points
from .sphere_rings import DegradedRingError, SphereRings
from .stall import StallMonitor, cycle_length, region_size
from .stepsize import DEAD_BAND_FRACTION, StepController
from .validity import ValidatedWindows, ValidityMethod
from .validity_quadtree import QuadtreeWindows
from .velocity import VelocityComputerFFTW

if TYPE_CHECKING:
    from .grid import Grid
    from .timings import Benchmark

__all__ = [
    "morph_geometries",
]


def _longest_edge_segment_length(geometries) -> float:
    """Return the longest straight-line segment length across all rings.

    Vectorised over each ring's coordinate array (cheap: only geometries are
    looped in Python, one ``np.diff``/``np.hypot`` call per ring).
    """
    max_len = 0.0
    for geom in geometries:
        if geom is None or geom.is_empty:
            continue
        polys = geom.geoms if hasattr(geom, "geoms") else [geom]
        for poly in polys:
            for ring in (poly.exterior, *poly.interiors):
                coords = np.asarray(ring.coords)
                if len(coords) < 2:
                    continue
                deltas = np.diff(coords, axis=0)
                seg_lengths = np.hypot(deltas[:, 0], deltas[:, 1])
                ring_max = seg_lengths.max()
                if ring_max > max_len:
                    max_len = float(ring_max)
    return max_len


def _check_regions(geometries, values) -> None:
    """Raise for input that has no cartogram: a region without a position, a region without area whose value is not zero,
    and values that are all zero."""
    regions = np.empty(len(geometries), dtype=object)
    regions[:] = list(geometries)
    values = np.asarray(values, dtype=float)
    missing = np.flatnonzero(shapely.is_missing(regions) | shapely.is_empty(regions))
    if len(missing):
        raise ValueError(f"invalid input: null or empty geometry at positions {missing.tolist()[:10]}")
    collapsed = collapsed_indices(regions)
    grown = collapsed[values[collapsed] != 0]
    if len(grown):
        raise ValueError(
            "invalid input: region collapsed to a point has a value other than zero at positions "
            f"{grown.tolist()[:10]}. A region without area cannot grow."
        )
    if not np.any(values > 0):
        raise ValueError("invalid input: all values are zero; at least one region needs a value above zero")


# ============================================================================
# Coordinate Format Utilities
# ============================================================================


def _detect_coordinate_format(coords):
    """
    Automatically detect the format of displacement coordinates.

    Parameters
    ----------
    coords : array-like
        Input coordinates to analyze

    Returns
    -------
    (str, sz)
        Detected format ('points', 'grid', or 'mesh') and size of coordinate set

    Raises
    ------
    ValueError
        If format cannot be determined or is ambiguous
    """
    coords_array = np.asarray(coords)

    # Check for points format: (N, 2)
    if coords_array.ndim == 2 and coords_array.shape[1] == 2:
        # Additional check: ensure values look like coordinates (not too large)
        if np.any(np.abs(coords_array) > 1e10):
            raise ValueError("Coordinates appear to contain unreasonably large values")
        return "points", coords_array.shape

    # Check for grid format: tuple/list of (X, Y) arrays
    elif isinstance(coords, (tuple, list)) and len(coords) == 2:
        try:
            X, Y = coords
            X_array = np.asarray(X)
            Y_array = np.asarray(Y)

            # Check if they have the same shape
            if X_array.shape != Y_array.shape:
                raise ValueError("X and Y arrays in grid format must have the same shape")

            # Check for reasonable dimensions (not too large)
            if X_array.size > 1e6:
                raise ValueError("Grid format coordinates appear to be too large (>1M points)")
        except (ValueError, TypeError):
            pass
        else:
            return "grid", (X_array.shape, Y_array.shape)

    # Check for mesh format: (M, N, 2)
    elif coords_array.ndim == 3 and coords_array.shape[2] == 2:
        # Check for reasonable size
        if coords_array.size > 2e6:  # 1M coordinates * 2 values
            raise ValueError("Mesh format coordinates appear to be too large (>1M points)")
        return "mesh", coords_array.shape

    # If we get here, format is unclear
    raise ValueError(
        "Could not determine displacement_coords format. "
        "Expected: (N, 2) points, (X, Y) grid tuple, or (M, N, 2) mesh. "
        f"Got shape: {coords_array.shape if hasattr(coords_array, 'shape') else type(coords)}"
    )


def _convert_coords_to_input_format(coords, format_type, sz):
    """
    Convert displacement field back to the same format as input coordinates.

    Parameters
    ----------
    displacement_field : (N,2) array
        (Ux, Uy) displacement arrays as (N,2) array
    format_type : str
        The detected format of input coordinates
    sz : tuple
        The size of the original input coordinates (used for reshaping)

    Returns
    -------
    array-like
        Coordinates in same format as input coordinates
    """
    if format_type == "points":
        # Input was (N, 2), return (N, 2) displacement
        return coords
    elif format_type == "grid":
        # Input was (X, Y) tuple, return (X, Y) displacement tuple
        return (coords[:, 0].reshape(sz[0]), coords[:, 1].reshape(sz[1]))
    elif format_type == "mesh":
        # Input was (M, N, 2), return (M, N, 2) displacement
        return coords.reshape(sz)
    else:
        raise ValueError(f"Unknown format: {format_type}")


def _normalize_coordinates(coords, format_type=None):
    """
    Normalize displacement field coordinates to (N, 2) format.

    Parameters
    ----------
    coords : array-like
        Input coordinates in various formats
    format_type : str, optional
        Format of input coordinates. If None, will be auto-detected:
        - 'points': (N, 2) array of [x, y] coordinates
        - 'grid': Tuple of (X, Y) meshgrid arrays
        - 'mesh': (M, N, 2) array of coordinates

    Returns
    -------
    np.ndarray
        Normalized coordinates as (N, 2) array
    """
    if coords is None:
        return None

    # Auto-detect format if not provided
    if format_type is None:
        format_type, _ = _detect_coordinate_format(coords)

    if format_type == "points":
        # Already in correct format - create copy to prevent in-place modification
        return np.asarray(coords).copy()
    elif format_type == "grid":
        # Convert meshgrid to point coordinates - create copy
        X, Y = coords
        return np.column_stack([X.ravel(), Y.ravel()]).copy()
    elif format_type == "mesh":
        # Convert mesh format to points - create copy
        coords_array = np.asarray(coords)
        return coords_array.reshape(-1, 2).copy()
    else:
        raise ValueError(f"Unknown displacement_coords_format: {format_type}")


# ============================================================================
# Steps of the morph loop
# ============================================================================


def _solver_input(
    flat_geoms,
    values,
    grid: "Grid",
    unscaled_target_density: float,
    target_density: float,
    options: MorphOptions,
    parallel_density: bool,
    n_density: int,
    timings: "Benchmark | None",
    scaling: ComponentFlow | None,
) -> tuple[np.ndarray, np.ndarray, list | None]:
    """Input of the velocity solver for the current geometries.

    Returns the density on the grid, in values per display area and after the density modulation of the options, the
    mask of the grid cells inside the geometries, and the current geometries (None on the sphere). With component
    scaling, the density is that of its solver input, ``target_density * (1 + input)`` in every region.
    """
    if timings is not None:
        t0 = time.perf_counter()
    current_geoms = None
    if isinstance(flat_geoms, SphereRings):
        if scaling is not None:
            areas = np.maximum(flat_geoms.compute_areas(), scaling.tiny_area)
            values = (1.0 + scaling.solver_input(flat_geoms)) * areas * unscaled_target_density
        rho, geom_mask = flat_geoms.density(values, unscaled_target_density, grid)
    else:
        # Reconstruct Shapely geometries from the current displaced coordinates.
        # from_ragged_array rebuilds all geometries in a single C-level call
        # (~1 ms) vs the Python-loop reconstruct_geometries (~13 ms). Offsets
        # (topology) were computed once in unpack_geometries and remain valid
        # because morphing changes coordinate values only (validated windows
        # insert vertices and update them).
        current_geoms = list(
            shapely.from_ragged_array(
                flat_geoms.ragged_geometry_type,
                flat_geoms.coords,
                flat_geoms.ragged_offsets,
            )
        )
        if scaling is not None:
            areas = np.maximum(shapely.area(np.array(current_geoms, dtype=object)), scaling.tiny_area)
            values = (1.0 + scaling.solver_input(current_geoms)) * areas * unscaled_target_density

        rho, geom_mask = compute_density_field_from_geometries(
            current_geoms,
            values,
            grid,
            unscaled_target_density,
            return_geometry_mask=True,
            use_parallel=parallel_density,
            n_jobs=n_density,
            rasterization=options.density_rasterization,
        )
    if timings is not None:
        timings.density_s += time.perf_counter() - t0
        timings.density_calls += 1
    rho /= options.area_scale  # convert to display units (values / display-area)

    # Optional density modulation (e.g., border extension)
    if isinstance(options.density_mod, DensityModulator):
        rho = options.density_mod(rho, grid, geom_mask, target_density)
    return rho, geom_mask, current_geoms


def _velocity_field(
    velocity_computer: VelocityComputerFFTW | SphereVelocityComputer,
    rho: np.ndarray,
    geom_mask: np.ndarray,
    grid: "Grid",
    vmax_initial: float | None,
    options: MorphOptions,
    timings: "Benchmark | None",
    scaling: ComponentFlow | None,
    current_geoms: list | SphereRings | None,
    target_density: float,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, tuple[np.ndarray, np.ndarray] | None]:
    """Velocity field that moves the geometries, from the solver input.

    With component scaling, its field for the current geometries is added to the solver's. ``options.anisotropy``
    modulates the whole field without component scaling and only the solver's with it: the landmasses are scaled
    unchanged.

    The field's largest velocity is its value relative to that of the first field of the run, ``vmax_initial`` (None for
    the first field). Returns the field, ``vmax_initial``, the density of the total motion (the solver input plus the
    divergence of the component scaling's field, which is what a mesh that follows the field is refined by) and the part
    of the field that the component scaling contributes (None without it).
    """
    # Baseline velocity field
    if timings is not None:
        t0 = time.perf_counter()
    vx, vy = velocity_computer.compute(rho)
    total = rho
    scaling_field = None
    anisotropy = options.anisotropy
    if scaling is not None and current_geoms is not None:
        if anisotropy is not None:  # of the solver's field alone, keeping its largest velocity
            largest = max_velocity_magnitude(vx, vy)
            if largest > 1e-12:
                vx, vy = anisotropy(vx / largest, vy / largest, grid, geom_mask)
                largest /= max_velocity_magnitude(vx, vy) or 1.0
                vx, vy = vx * largest, vy * largest
            anisotropy = None
        # the solver's divergence is that of the density, target_density times the logarithmic rate of area change
        sx, sy = scaling.velocity(current_geoms, grid)
        sx *= target_density
        sy *= target_density
        vx += sx
        vy += sy
        scaling_field = (sx, sy)
        if not isinstance(current_geoms, SphereRings):  # no mesh follows the field on the sphere
            total = rho + np.gradient(sx, grid.dx, axis=1) + np.gradient(sy, grid.dy, axis=0)
    if timings is not None:
        timings.velocity_s += time.perf_counter() - t0

    # Normalize for stability
    vmax = max_velocity_magnitude(vx, vy)
    if vmax > 1e-12:
        vx /= vmax
        vy /= vmax

    if vmax_initial is None:
        vmax_initial = vmax

    vmax_scale = vmax / vmax_initial if vmax_initial > 1e-12 else 1.0

    # Optional velocity modulation + re-normalize
    if anisotropy is not None:
        vx, vy = anisotropy(vx, vy, grid, geom_mask)
        vmax = max_velocity_magnitude(vx, vy)
        if vmax > 1e-12:
            vx /= vmax
            vy /= vmax

    vx *= vmax_scale
    vy *= vmax_scale
    if scaling_field is not None:  # normalized like the whole field
        factor = (1.0 / vmax if vmax > 1e-12 else 1.0) * vmax_scale
        sx, sy = scaling_field
        scaling_field = (sx * factor, sy * factor)
    return vx, vy, vmax_initial, total, scaling_field


# ============================================================================
# Core Algorithm
# ============================================================================


def _warn_landmarks_outside(landmarks: Any, geometries: list, sphere: bool) -> None:
    """Warn for landmarks with a vertex outside every geometry, which the pre-scaling does not move."""
    xy, owner = shapely.get_coordinates(np.asarray(landmarks, dtype=object), return_index=True)
    if not len(xy):
        return
    turns: tuple[float, ...] = (0.0,)
    if sphere:  # regions next to an edge of the plane continue beyond it
        from .sphere_prescale import _TURN

        xy[:, 0] -= _TURN * np.round(xy[:, 0] / _TURN)
        turns = (0.0, -_TURN, _TURN)
    tree = shapely.STRtree(np.asarray(geometries, dtype=object))
    inside = np.zeros(len(xy), dtype=bool)
    for turn in turns:
        inside[tree.query(shapely.points(xy[:, 0] + turn, xy[:, 1]), predicate="intersects")[0]] = True
    n = len(np.unique(owner[~inside]))
    if n:
        warnings.warn(
            f"{n} of {len(landmarks)} landmarks lie partly or entirely outside every geometry. "
            "Pre-scaling moves only the points inside a geometry, so these landmarks do not follow "
            "the scaling of their landmass. Use component_scaling='flow' for landmarks in water.",
            UserWarning,
            stacklevel=3,
        )


def _without(geometries: Any, mask: np.ndarray) -> np.ndarray:
    """A copy of ``geometries`` with None where ``mask`` is True."""
    out = np.empty(len(mask), dtype=object)
    out[:] = list(geometries)
    out[mask] = None
    return out


def _point_sets(landmarks, probe_xy: np.ndarray | None, flat_coords: np.ndarray | None) -> list[np.ndarray]:
    """Coordinates of the landmarks, the probes and the displacement coordinates, empty where there are none."""
    none = np.empty((0, 2))
    return [
        none if landmarks is None else landmarks.coords,
        none if probe_xy is None else probe_xy,
        none if flat_coords is None else flat_coords,
    ]


def _check_output(snapshot) -> tuple[int, ...]:
    """Indices of the invalid regions of the returned snapshot; warns if there are any."""
    if snapshot is None or snapshot.geometry is None:
        return ()
    invalid = np.setdiff1d(invalid_indices(snapshot.geometry), collapsed_indices(snapshot.geometry))
    if len(invalid):
        warnings.warn(
            f"{len(invalid)} output regions are not valid polygons (self-intersecting boundary), "
            f"first indices {invalid[:5].tolist()}. Cartogram.to_geodataframe(repair=True) and "
            "Cartogram.get_geometry(repair=True) make them valid but add vertices; do not repair geometries "
            "that are animated between cartograms.",
            UserWarning,
            stacklevel=3,
        )
    return tuple(int(i) for i in invalid)


def morph_geometries(
    geometries,
    values,
    target_density=None,
    landmarks=None,
    _transient_landmarks: np.ndarray | None = None,
    coords=None,
    options: MorphOptions | None = None,
    probes=None,
    *,
    _labels: np.ndarray | None = None,
) -> Cartogram:
    """
    Core morphing algorithm working with shapely geometries.

    This function implements the fundamental cartogram algorithm that works
    directly with shapely geometries, making it suitable for users who want
    to work without dataframes.

    Parameters
    ----------
    geometries : List[Geometry]
        Shapely geometries to morph
    values : np.ndarray
        Data values driving the morphing (e.g., population sizes)
    target_density : float, optional
        Target density for refinement mode. If None, computed as the mean
        density from values and areas of geometries.
    landmarks : Any, optional
        Optional landmarks geometries for tracking reference points
    coords : array-like, optional
        User-defined coordinates, e.g. for displacement field computation, in various formats:
        - (N, 2) array for point coordinates
        - (X, Y) tuple for meshgrid coordinates
        - (M, N, 2) array for mesh format
        Format is automatically detected from the coordinate structure.
    options : MorphOptions, optional
        Algorithm options (dt, n_iter, density_smooth, etc.)
    probes : np.ndarray of shape (m, 2), optional
        Probe points, carried with the flow like the landmarks, with the area scaling along their paths
        (``CartogramSnapshot.probe_positions`` and ``probe_area_scaling``). They are passive: they do not
        change the result.

    Returns
    -------
    result : Cartogram
        Complete cartogram result containing:
        - snapshots: History of CartogramSnapshot objects with algorithm state
        - status: MorphStatus enum (CONVERGED, STALLED, COMPLETED or FAILED). FAILED: on the sphere, a ring of a
          polygon degraded so far that it could not be represented; the run ended with a warning, and the result is
          the best iterate before that. Without such an iterate the run raises ``ValueError``
        - niterations: Number of iterations run
        - best_iteration: Iteration of the returned state (the best iterate by
          the combined convergence score; equals ``niterations`` when converged)
        - duration: Computation time in seconds
        - options: MorphOptions used for computation
        - internals: History of internal state (if save_internals=True)
        - grid: Grid used for computation
        - target_density: Target equilibrium density

        Access the result via result.best (the snapshot at ``best_iteration``) and
        the last stored snapshot via result.last. They are the same snapshot when
        the run converged. If it does not, the best iterate is recorded in
        iteration order and the snapshot of the final iterate (iteration
        ``niterations``) remains in ``snapshots`` after it:
        - .geometry: List of morphed geometries
        - .landmarks: Morphed landmarks (if provided)
        - .coords: Displaced coordinates (if coords provided)
        - .errors: MorphErrors with log and percentage error metrics
        - .density: Current density values

    Raises
    ------
    ValueError
        For values that are all zero, a null or empty geometry, or a region collapsed to a point with a value other than
        zero.

    Examples
    --------
    >>> from carto_flow.flow_cartogram import morph_geometries, MorphOptions
    >>> from shapely.geometry import Polygon
    >>>
    >>> # Simple morphing
    >>> polygons = [Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])]
    >>> values = [100]
    >>> options = MorphOptions(n_iter=50)
    >>>
    >>> # Get complete result object
    >>> result = morph_geometries(polygons, values, options=options)
    >>> morphed = result.best.geometry
    >>> print(f"Status: {result.status}")
    Status: converged
    >>> print(f"Converged in {result.niterations} iterations")
    Converged in ... iterations

    >>> # Compute displacement field
    >>> # Create regular grid of coordinates for displacement field
    >>> x = np.linspace(0, 100, 50)
    >>> y = np.linspace(0, 80, 40)
    >>> X, Y = np.meshgrid(x, y)
    >>> coords = np.column_stack([X.ravel(), Y.ravel()])
    >>>
    >>> # Run morphing with displacement field computation (auto-detects format)
    >>> result = morph_geometries(
    ...     polygons, values,
    ...     coords=coords,
    ...     options=options
    ... )
    >>>
    >>> # Access displaced coordinates (same format as input)
    >>> final = result.best
    >>> displaced_coords = final.coords
    >>>
    >>> # Refine with displaced coordinates (format auto-detected)
    >>> refined_result = morph_geometries(
    ...     final.geometry, values,
    ...     coords=final.coords,
    ...     options=options
    ... )
    """

    # --- Start timing ---
    start_time = time.perf_counter()

    # --- Handle options ---
    if options is None:
        options = MorphOptions()

    sphere = options.domain == "sphere"
    if sphere and probes is not None:
        raise ValueError("projection='sphere' does not support probes")

    # 1. Setup and validation
    if len(geometries) != len(values):
        raise ValueError("geometries and values must have same length")
    _check_regions(geometries, values)

    # 2. Compute areas and targets
    # Sphere: the regions as rings that move on the sphere (sphere_rings.py)
    sphere_rings = SphereRings(geometries) if sphere else None
    current_areas = sphere_rings.compute_areas() if sphere_rings is not None else np.array([g.area for g in geometries])

    # 3. Compute algorithm inputs
    values_array = np.asarray(values)
    # Compute target density - algorithm uses unscaled (original CRS units), user sees scaled
    if target_density is None:
        # Initial morph: compute from current areas
        unscaled_target_density = float(np.sum(values_array) / np.sum(current_areas))
        target_density = unscaled_target_density / options.area_scale
    else:
        # Refinement: target_density provided in scaled units, derive unscaled for algorithm
        unscaled_target_density = target_density * options.area_scale
    target_areas = values_array / unscaled_target_density
    error_eps = floor_areas(target_areas, options.error_floor)

    # PRE-SCALING (Feature 1 — remove this block to disable)
    prescaling = None
    sphere_prescaling = None
    prescale = options.component_scaling in ("prescale", "prescale-exact")
    exact = options.component_scaling == "prescale-exact"
    if prescale and sphere_rings is not None:
        from .sphere_prescale import prescale_sphere

        sphere_prescaling = (
            list(geometries),
            prescale_sphere(sphere_rings, geometries, values_array, unscaled_target_density, exact=exact),
        )
        geometries = sphere_rings.geometries()
    elif prescale:
        from ..geo_utils.prescale import _prescale

        scaled, scalings = _prescale(
            geometries, values_array, unscaled_target_density, overlap="raise" if exact else "limit"
        )
        prescaling = (list(geometries), scalings)
        geometries = list(scaled)

    # 4. Initialize algorithm state
    flat_geoms: Any = sphere_rings if sphere_rings is not None else unpack_geometries(geometries)
    # Resolve grid using options
    grid = options.get_grid(options._calculate_bounds_from_geometries(geometries))

    # COMPONENT SCALING (remove this block, component_flow.py and the uses of `scaling` to disable)
    scaling = None
    components = None
    if options.component_scaling == "flow":
        # a run of a workflow that continues another is given the components of the workflow's input
        components = _labels
        if components is None and sphere_rings is not None:
            components = sphere_polygon_components(sphere_rings)
        elif components is None:
            components = compute_polygon_components(geometries)[0]
        build: Any = component_flow if sphere_rings is None else sphere_component_flow
        scaling = build(
            geometries if sphere_rings is None else sphere_rings,
            np.where(target_areas > 0, target_areas, error_eps),  # the floor for a value of 0: a finite size change
            grid,
            strength=options.component_strength,
            width=options.component_blend_width,
            reach=options.component_reach,
            labels=components,
        )

    # Validity method (validity="repair-crossings" or "repair-quadtree"; remove this and the calls of `windows` below to disable)
    windows: ValidityMethod | None = None
    if options.validity == VALIDITY_REPAIR_CROSSINGS:
        windows = ValidatedWindows(options.validity_repair_every, options.validity_memory_mb, len(flat_geoms.coords))
    elif options.validity == VALIDITY_REPAIR_QUADTREE:
        windows = QuadtreeWindows(len(flat_geoms.coords))

    # Warn if input geometries have segments too long for the grid to bend.
    # This algorithm moves vertices, not edges, so a straight segment with no
    # interior vertices cannot bend during the morph. It does not mutate
    # geometries or add a MorphOptions field: animations rely on vertex
    # correspondence between snapshots, so densification must be an explicit
    # pre-processing step (see carto_flow.geo_utils.densify_coverage).
    _cell_size = max(grid.dx, grid.dy)
    _longest_segment = (
        sphere_rings.longest_edge() if sphere_rings is not None else _longest_edge_segment_length(geometries)
    )
    if _longest_segment > 4 * _cell_size:
        warnings.warn(
            f"Input geometries contain a straight segment of length "
            f"{_longest_segment:.1f} (grid units), which exceeds 4 grid cells "
            f"({_cell_size:.1f} each). Segments with no interior vertices "
            f"cannot bend during the morph and may prevent convergence. "
            f"Consider densifying the input with "
            f"carto_flow.geo_utils.densify_coverage before morphing.",
            UserWarning,
            stacklevel=2,
        )

    # Resolve parallel settings
    import multiprocessing as _mp

    if options.parallel_fft is True:
        _nfft = max(_mp.cpu_count() - 1, 1)
    elif options.parallel_fft is False or options.parallel_fft == 1:
        _nfft = 1
    else:  # positive int > 1
        _nfft = min(options.parallel_fft, _mp.cpu_count() - 1)

    if options.parallel_density is True:
        _parallel_density = True
        _ndensity = max(_mp.cpu_count() - 1, 1)
    elif options.parallel_density is False or options.parallel_density == 1:
        _parallel_density = False
        _ndensity = 1
    else:  # positive int > 1
        _parallel_density = True
        _ndensity = min(options.parallel_density, _mp.cpu_count() - 1)

    import time as _time

    from .timings import Benchmark

    _pt: Benchmark | None = Benchmark() if options.benchmark else None

    velocity_computer = (
        SphereVelocityComputer(grid, threads=_nfft)
        if sphere
        else VelocityComputerFFTW(grid, Dx=options.Dx, Dy=options.Dy, threads=_nfft)
    )
    if _pt is not None:
        import os as _os

        _pt.fft_threads = _nfft
        _pt.density_threads = _ndensity if _ndensity is not None else _os.cpu_count() or 1

    # Handle landmarks
    flat_landmarks_geoms: Any = None
    if landmarks is not None:
        flat_landmarks_geoms = SphereLandmarks(landmarks) if sphere else GeometryCoordinates(landmarks)

    # Logarithm of the area scaling of the flow along the path of every landmark vertex, summed during the morph
    # (not on the sphere: the correction for the border effect, uniform=True, is not defined there)
    landmark_log_scaling = (
        np.zeros(len(flat_landmarks_geoms.coords)) if flat_landmarks_geoms is not None and not sphere else None
    )
    landmark_div = None

    # Handle displacement coordinates
    flat_coords = None
    coords_format = None
    coords_sz = None
    if coords is not None:
        # Detect and normalize input format to (N, 2) array
        coords_format, coords_sz = _detect_coordinate_format(coords)
        flat_coords = _normalize_coordinates(coords, coords_format)

    coords_log_scaling = np.zeros(len(flat_coords)) if flat_coords is not None and not sphere else None
    probe_xy: np.ndarray | None = np.array(probes, dtype=float).reshape(-1, 2) if probes is not None else None
    probe_log_scaling = np.zeros(len(probe_xy)) if probe_xy is not None else None

    # The pre-scaling moves the landmarks, the probes, and with prescale_coords the displacement coordinates, with the
    # component that contains them; the area scaling of that move is the start of their area scaling. Displacement
    # coordinates that are not pre-scaled have no area scaling.
    if prescaling is not None:
        from ..geo_utils.prescale import scale_points

        if flat_landmarks_geoms is not None:
            if prescaling[1]:
                _warn_landmarks_outside(landmarks, prescaling[0], sphere=False)
            flat_landmarks_geoms.coords, landmark_log_scaling = scale_points(flat_landmarks_geoms.coords, *prescaling)
        if probe_xy is not None:
            probe_xy, probe_log_scaling = scale_points(probe_xy, *prescaling)
        if flat_coords is not None:
            if options.prescale_coords:
                flat_coords[:], coords_log_scaling = scale_points(flat_coords, *prescaling)
            else:
                coords_log_scaling = None
    if sphere_prescaling is not None and sphere_prescaling[1]:
        # the same moves on the sphere, where the points have no area scaling (no uniform=True)
        from .sphere_prescale import prescale_points

        def move(xy: np.ndarray) -> np.ndarray:
            return prescale_points(xy, *sphere_prescaling)

        if flat_landmarks_geoms is not None:
            _warn_landmarks_outside(landmarks, sphere_prescaling[0], sphere=True)
            flat_landmarks_geoms.prescale(move)
        if flat_coords is not None and options.prescale_coords:
            flat_coords[:] = move(flat_coords)

    if _pt is not None:
        _pt.n_geometries = len(flat_geoms.metadata)
        _pt.n_vertices = len(flat_geoms.coords)
        _pt.n_landmark_vertices = len(flat_landmarks_geoms.coords) if flat_landmarks_geoms is not None else 0
        _pt.n_coord_points = len(flat_coords) if flat_coords is not None else 0

    # 5. Main algorithm loop with snapshotting
    snapshots: History[CartogramSnapshot] = History()
    convergence = ConvergenceHistory(capacity=options.n_iter)
    internals: History[CartogramInternalsSnapshot] | None = History() if options.save_internals else None

    if _pt is not None:
        _pt.setup_s = _time.perf_counter() - start_time

    # Pre-compute log2 thresholds from user-specified percentage tolerances
    # User specifies tolerance as percentage (e.g., 0.02 for 2%)
    # Internally we check if |log2(current/target)| < log2(1 + tolerance)
    log2_mean_tol = np.log2(1.0 + options.mean_tol)
    log2_max_tol = np.log2(1.0 + options.max_tol)
    # Absolute area tolerance (in the units of the geometries); regions within it count as on target
    abs_tol = options.area_tol_cells * grid.dx * grid.dy

    def _convergence_errors(errors, areas):
        """Mean and max log error that the convergence test, the score and the stall rule see."""
        if abs_tol <= 0:
            return errors.mean_log_error, errors.max_log_error
        effective = np.abs(effective_log_errors(errors.log_errors, areas, target_areas, abs_tol))
        return float(effective.mean()), float(effective.max())

    status = MorphStatus.ORIGINAL

    # Best iterate so far, by the same combined score as the convergence test
    # (below 1 means converged). Its state is kept to restore it if the run
    # ends without converging.
    since_recompute = 0  # iterations since the velocity field was recomputed
    vmax_initial: float | None = None  # largest velocity of the first field
    rose = False  # the score rose in the last iteration (see recompute_on_rise)
    prev_score = np.inf
    best_score = np.inf
    best_step = 0
    best_state: tuple | None = None
    # Sphere: the states of the rings and of the landmarks, which cannot be restored from their coordinates alone
    best_sphere: tuple | None = None
    failure: DegradedRingError | None = None
    stall_monitor = StallMonitor(
        options.stall_patience, options.stall_min_efficiency, cycle_length(options.recompute_every)
    )
    typical_size = region_size(target_areas)
    step_moved = 0.0  # distance of the fastest point in the last iteration, relative to the size of the regions
    n_done = 0
    step_controller = StepController(
        cycle_length(options.recompute_every),
        np.inf,
        DEAD_BAND_FRACTION * log2_max_tol,
        enabled=options.adaptive_dt,
    )
    if options.adaptive_dt:
        # Score of the starting geometries, for the first steps of a run that starts near the target.
        _e0 = compute_error_metrics(flat_geoms.compute_areas(use_parallel=False), target_areas, eps=error_eps)
        _mean0, _max0 = _convergence_errors(_e0, flat_geoms.compute_areas(use_parallel=False))
        step_controller.score = max(_mean0 / log2_mean_tol, _max0 / log2_max_tol)

    def _recorded_landmarks(keep_transient):
        """The landmarks of a snapshot; None in place of those of transient sets, unless kept."""
        if flat_landmarks_geoms is None:
            return None
        geometries = flat_landmarks_geoms.reconstruct()
        if keep_transient or _transient_landmarks is None or not _transient_landmarks.any():
            return geometries
        return _without(geometries, _transient_landmarks)

    def _snapshot(iteration, errors, areas, keep_transient=True):
        """Snapshot of the current state of geometries, landmarks and coords."""
        return CartogramSnapshot(
            iteration=iteration,
            geometry=sphere_rings.geometries() if sphere_rings is not None else reconstruct_geometries(flat_geoms),
            landmarks=_recorded_landmarks(keep_transient),
            coords=_convert_coords_to_input_format(flat_coords.copy(), coords_format, coords_sz)
            if flat_coords is not None
            else None,
            errors=errors,
            density=np.divide(values_array, areas * options.area_scale, out=np.zeros(len(areas)), where=areas > 0),
            landmark_area_scaling=np.exp(landmark_log_scaling) if landmark_log_scaling is not None else None,
            coords_area_scaling=np.exp(coords_log_scaling) if coords_log_scaling is not None else None,
            probe_positions=probe_xy.copy() if probe_xy is not None else None,
            probe_area_scaling=np.exp(probe_log_scaling) if probe_log_scaling is not None else None,
        )

    msg = "Morph geometries" if options.progress_message is None else options.progress_message
    pbar = tqdm.trange(
        options.n_iter, desc=msg, disable=not options.show_progress, miniters=20, mininterval=2.0, maxinterval=5.0
    )

    for step in pbar:
        # 1. Compute density field
        if should_recompute(step, since_recompute, rose, options.recompute_every, options.recompute_on_rise):
            since_recompute = 0
            if windows is not None:
                best_state = windows.begin_window(flat_geoms, grid, best_state, step)

            # 1a. Solver input from the current geometries
            rho, geom_mask, current_geoms = _solver_input(
                flat_geoms,
                values,
                grid,
                unscaled_target_density,
                target_density,
                options,
                _parallel_density,
                _ndensity,
                _pt,
                scaling,
            )
            # 1b. Velocity field
            vx, vy, vmax_initial, mesh_density, scaling_field = _velocity_field(
                velocity_computer,
                rho,
                geom_mask,
                grid,
                vmax_initial,
                options,
                _pt,
                scaling,
                sphere_rings if sphere_rings is not None else current_geoms,
                target_density,
            )

            if windows is not None:
                windows.set_density(mesh_density, np.vstack(_point_sets(flat_landmarks_geoms, probe_xy, flat_coords)))
                windows.add_field(vx, vy)

            # 1c. Divergence of the field, for the area scaling of the landmarks
            if landmark_log_scaling is not None or coords_log_scaling is not None or probe_log_scaling is not None:
                landmark_div = field_divergence(vx, vy, grid.dx, grid.dy)

            # 1d. Cache internal state if requested
            if options.save_internals and internals is not None:
                snapshot = CartogramInternalsSnapshot(
                    iteration=step + 1,
                    rho=rho.copy(),
                    vx=vx.copy(),
                    vy=vy.copy(),
                    geometry_mask=geom_mask.copy(),
                )
                if scaling_field is not None:
                    # the solver's density is not the density of the regions: rasterize that one too
                    snapshot.rho_flow = snapshot.rho
                    regions = (
                        sphere_rings.density(values, unscaled_target_density, grid)[0]
                        if sphere_rings is not None
                        else compute_density_field_from_geometries(
                            current_geoms,
                            values,
                            grid,
                            unscaled_target_density,
                            use_parallel=_parallel_density,
                            n_jobs=_ndensity,
                            rasterization=options.density_rasterization,
                        )
                    )
                    snapshot.rho = regions / options.area_scale
                    snapshot.vx_scaling, snapshot.vy_scaling = scaling_field
                internals.add_snapshot(snapshot)

        # 2. Displace geometries
        if _pt is not None:
            _t0 = _time.perf_counter()
        speed = (
            velocity_computer.max_speed if isinstance(velocity_computer, SphereVelocityComputer) else max_abs_velocity
        )
        max_v = max(speed(vx, vy), 1e-8)
        dt_prime = options.dt * step_controller.current(step) * min(grid.dx, grid.dy) / max_v
        step_moved = options.dt * step_controller.current(step) * min(grid.dx, grid.dy) / typical_size
        since_recompute += 1
        if windows is not None:
            windows.record_step(dt_prime)

        # 2a. Displace geometry coordinates using the velocity field (quadtree windows: the map of the advected mesh)
        if sphere_rings is not None:
            trig = cast(SphereVelocityComputer, velocity_computer).trig
            try:
                sphere_rings.displace(vx, vy, trig, dt_prime)
                if flat_landmarks_geoms is not None:
                    flat_landmarks_geoms.displace(vx, vy, trig, dt_prime)
            except DegradedRingError as error:
                # the only error that ends a run with its best iterate, if it has one
                if best_state is None:
                    raise
                failure, status = error, MorphStatus.FAILED
                pbar.close()
                break
        elif windows is not None and windows.displaces_geometry:
            flat_geoms.coords = windows.displace(grid, vx, vy, dt_prime)
        else:
            flat_geoms.coords = displace_coords_numba(
                flat_geoms.coords,
                grid.x_coords,
                grid.y_coords,
                vx,
                vy,
                dt_prime,
                grid.dx,
                grid.dy,
                use_parallel=False,
            )
        flat_geoms.invalidate_cache()

        # 2b. Displace landmarks if provided (using same velocity field; on the sphere with the geometries above)
        if not sphere and landmarks is not None and flat_landmarks_geoms is not None:
            if landmark_log_scaling is not None:
                accumulate_log_area_scaling(
                    flat_landmarks_geoms.coords,
                    grid.x_coords,
                    grid.y_coords,
                    landmark_div,
                    dt_prime,
                    grid.dx,
                    grid.dy,
                    landmark_log_scaling,
                )
            flat_landmarks_geoms.coords = displace_coords_numba(
                flat_landmarks_geoms.coords,
                grid.x_coords,
                grid.y_coords,
                vx,
                vy,
                dt_prime,
                grid.dx,
                grid.dy,
                use_parallel=False,
            )
            # no need to invalidate cache, because we do not compute the areas

        # 2b'. Displace the probes
        if probe_xy is not None:
            if probe_log_scaling is not None:
                accumulate_log_area_scaling(
                    probe_xy,
                    grid.x_coords,
                    grid.y_coords,
                    landmark_div,
                    dt_prime,
                    grid.dx,
                    grid.dy,
                    probe_log_scaling,
                )
            probe_xy = displace_coords_numba(
                probe_xy, grid.x_coords, grid.y_coords, vx, vy, dt_prime, grid.dx, grid.dy, use_parallel=False
            )

        # 2c. Displace displacement field coordinates
        if flat_coords is not None:
            if coords_log_scaling is not None:
                accumulate_log_area_scaling(
                    flat_coords,
                    grid.x_coords,
                    grid.y_coords,
                    landmark_div,
                    dt_prime,
                    grid.dx,
                    grid.dy,
                    coords_log_scaling,
                )
            if sphere:
                flat_coords[:] = move_points(
                    flat_coords, vx, vy, cast(SphereVelocityComputer, velocity_computer).trig, dt_prime
                )
            else:
                flat_coords[:] = displace_coords_numba(
                    flat_coords,
                    grid.x_coords,
                    grid.y_coords,
                    vx,
                    vy,
                    dt_prime,
                    grid.dx,
                    grid.dy,
                    use_parallel=False,
                )

        # 2d. Validity repair by a mesh: the points move with it, as the vertices do, not with the field above
        if windows is not None and windows.displaces_geometry:
            sets = _point_sets(flat_landmarks_geoms, probe_xy, flat_coords)
            if any(len(points) for points in sets):
                moved = windows.displaced_points(np.vstack(sets))
                landmarks_xy, probes_moved, coords_moved = np.split(moved, np.cumsum([len(s) for s in sets])[:2])
                if flat_landmarks_geoms is not None:
                    flat_landmarks_geoms.coords = landmarks_xy
                if probe_xy is not None:
                    probe_xy = probes_moved
                if flat_coords is not None:
                    flat_coords[:] = coords_moved

        if _pt is not None:
            _pt.displacement_s += _time.perf_counter() - _t0

        # 3. Convergence stats
        if _pt is not None:
            _t0 = _time.perf_counter()
        current_areas = flat_geoms.compute_areas(use_parallel=False)
        if _pt is not None:
            _pt.areas_s += _time.perf_counter() - _t0

        # Compute error metrics using the structured MorphErrors object
        if _pt is not None:
            _t0 = _time.perf_counter()
        error_metrics = compute_error_metrics(current_areas, target_areas, eps=error_eps)
        if _pt is not None:
            _pt.errors_s += _time.perf_counter() - _t0

        # Record scalar error metrics for every iteration (lightweight)
        convergence.add(step + 1, error_metrics)

        # Use structured errors for convergence check
        mean_error, max_error = _convergence_errors(error_metrics, current_areas)

        # Check convergence using log2-converted thresholds
        converged = mean_error < log2_mean_tol and max_error < log2_max_tol
        score = max(mean_error / log2_mean_tol, max_error / log2_max_tol)
        rose = score_rose(score, prev_score, options.recompute_on_rise)
        prev_score = score
        step_controller.update(error_metrics.log_errors, score)
        lag = None
        best_key = score
        if options.wait_for_lagging_regions:
            effective = effective_log_errors(error_metrics.log_errors, current_areas, target_areas, abs_tol)
            lag = lagging_error(effective, log2_max_tol, log2_mean_tol)
            best_key = lag
        if best_key < best_score:
            best_score = best_key
            best_step = step
            if windows is not None:
                windows.mark_best()
            best_state = (
                flat_geoms.coords.copy(),
                flat_landmarks_geoms.coords.copy() if flat_landmarks_geoms is not None else None,
                flat_coords.copy() if flat_coords is not None else None,
                current_areas.copy(),
                error_metrics,
                landmark_log_scaling.copy() if landmark_log_scaling is not None else None,
                coords_log_scaling.copy() if coords_log_scaling is not None else None,
                probe_xy.copy() if probe_xy is not None else None,
                probe_log_scaling.copy() if probe_log_scaling is not None else None,
            )
            if sphere_rings is not None:
                landmarks_state = flat_landmarks_geoms.state() if flat_landmarks_geoms is not None else None
                best_sphere = sphere_rings.state(), landmarks_state
        stalled = stall_monitor.update(step, mean_error / log2_mean_tol, max_error / log2_max_tol, step_moved, lag)
        n_done = step + 1

        status = (
            MorphStatus.CONVERGED
            if converged
            else MorphStatus.STALLED
            if stalled
            else MorphStatus.COMPLETED
            if (step + 1) == options.n_iter
            else MorphStatus.RUNNING
        )

        # Validity method: a run that ends here is checked (validated windows: repaired, the best iterate too,
        # whatever the position in the span; the repair changes the areas slightly).
        if windows is not None and (converged or stalled or (step + 1) == options.n_iter):
            best_state = windows.finish(flat_geoms, grid, best_state, step + 1)
            current_areas = flat_geoms.compute_areas(use_parallel=False)
            error_metrics = compute_error_metrics(current_areas, target_areas, eps=error_eps)
            if best_step == step and best_state is not None:
                best_state = (*best_state[:3], current_areas.copy(), error_metrics, *best_state[5:])

        # 4. Create snapshot data at appropriate iterations
        # We save snapshots at the final iteration (when the algorithm has converged, stalled, or reached the maximum number
        # of iterations), or at user-defined intervals.
        if (
            converged
            or stalled
            or (step + 1) == options.n_iter
            or (options.snapshot_every is not None and step % options.snapshot_every == 0)
        ):
            if _pt is not None:
                _t0 = _time.perf_counter()
            last = converged or stalled or (step + 1) == options.n_iter
            snapshots.add_snapshot(_snapshot(step + 1, error_metrics, current_areas, keep_transient=last))
            if _pt is not None:
                _pt.snapshot_s += _time.perf_counter() - _t0

        # 5. Display progress using structured error metrics
        pbar.set_postfix_str(
            f"max={error_metrics.max_error_pct:.1f}%, mean={error_metrics.mean_error_pct:.1f}% - {status.value}"
        )

        if converged or stalled:
            pbar.update()
            pbar.close()
            break

    # A run that ends without converging returns its best iterate: restore its
    # state and record its snapshot in iteration order (the final iterate keeps
    # its own snapshot). `best_iteration` points at the returned snapshot. A
    # failed run restores it in any case: the failing step may have moved points.
    if status != MorphStatus.CONVERGED and best_state is not None and (best_step != n_done - 1 or failure):
        if _pt is not None:
            _t0 = _time.perf_counter()
        (
            b_coords,
            b_landmarks,
            b_flat_coords,
            b_areas,
            b_errors,
            b_log_scaling,
            b_coords_log_scaling,
            b_probe_xy,
            b_probe_log,
        ) = best_state
        if windows is not None:
            windows.restore_best(flat_geoms, b_coords)
        if best_sphere is not None:
            flat_geoms.restore(best_sphere[0])
        else:
            flat_geoms.coords = b_coords
        flat_geoms.invalidate_cache()
        if windows is not None:
            # the vertices inserted after the best iterate changed its areas
            b_areas = flat_geoms.compute_areas(use_parallel=False)
            b_errors = compute_error_metrics(b_areas, target_areas, eps=error_eps)
        if b_landmarks is not None and flat_landmarks_geoms is not None:
            if best_sphere is not None:
                flat_landmarks_geoms.restore(best_sphere[1])
            else:
                flat_landmarks_geoms.coords = b_landmarks
            landmark_log_scaling = b_log_scaling
        if b_flat_coords is not None and flat_coords is not None:
            flat_coords[:] = b_flat_coords
            coords_log_scaling = b_coords_log_scaling
        if b_probe_xy is not None:
            probe_xy = b_probe_xy
            probe_log_scaling = b_probe_log
        snapshots.snapshots = [snap for snap in snapshots.snapshots if snap.iteration != best_step + 1]
        snapshots.add_snapshot(_snapshot(best_step + 1, b_errors, b_areas))
        snapshots.snapshots.sort(key=lambda snap: snap.iteration)
        if _pt is not None:
            _pt.snapshot_s += _time.perf_counter() - _t0

    snapshots.best_iteration = best_step + 1
    # only the returned state keeps the landmarks of transient sets
    if _transient_landmarks is not None and _transient_landmarks.any():
        for snap in snapshots.snapshots:
            if snap.iteration != best_step + 1 and snap.landmarks is not None:
                snap.landmarks = _without(snap.landmarks, _transient_landmarks)
    invalid_regions = _check_output(snapshots.get_snapshot(best_step + 1))
    returned_snapshot = snapshots.get_snapshot(best_step + 1)
    returned = returned_snapshot.errors if returned_snapshot is not None else None
    if failure is not None and returned is not None:
        reason = str(failure).removeprefix("domain='sphere': ")
        advice = (
            "A finer grid, or larger values for very small regions (a target of at least one grid cell), usually "
            "lowers the errors and may avoid the failure."
        )
        patience = options.stall_patience
        if patience is None or patience > MorphOptions().stall_patience:  # type: ignore[operator]
            advice += (
                " The default stall_patience, or a lower n_iter, ends the run earlier, possibly with larger errors."
            )
        warnings.warn(
            f"The morph failed in iteration {n_done + 1}: {reason}. The result is the best iterate before that, "
            f"{best_step + 1} (mean area error {returned.mean_error_pct:.3g} %, max {returned.max_error_pct:.3g} %), "
            f"with status 'failed': check it before using it. {advice}",
            UserWarning,
            stacklevel=2,
        )
    n_unresolved = (
        count_unresolved(
            returned.log_errors, target_areas * 2.0**returned.log_errors, target_areas, abs_tol, log2_max_tol
        )
        if returned is not None
        else 0
    )
    if internals is not None:
        # The field that produced the best iterate is the last one computed at or before it.
        recorded = [snap.iteration for snap in internals.snapshots if snap.iteration <= best_step + 1]
        internals.best_iteration = max(recorded) if recorded else None

    # Return final geometries and snapshot data
    # Finalize convergence history (convert to arrays, free list memory)
    convergence.finalize()

    elapsed = time.perf_counter() - start_time
    if _pt is not None:
        _pt.total_s = elapsed
        _pt.niterations = n_done
        _pt.other_s = max(
            0.0,
            _pt.total_s
            - _pt.setup_s
            - _pt.density_s
            - _pt.velocity_s
            - _pt.displacement_s
            - _pt.areas_s
            - _pt.errors_s
            - _pt.snapshot_s,
        )

    # Create result object
    result = Cartogram(
        snapshots=snapshots,
        convergence=convergence,
        status=status,
        niterations=n_done,
        duration=elapsed,
        options=options,
        grid=grid,
        target_density=target_density,
        internals=internals,
        benchmark=_pt,
        invalid_regions=invalid_regions,
        n_unresolved=n_unresolved,
        vertex_lineage=windows.lineage() if windows is not None else None,
        components=components,
        _resolution=Resolution(True, None, None) if sphere else None,
    )
    if _pt is not None:
        _pt.status = str(status)
        errors = result.get_errors()
        _pt.mean_error_pct = round(errors.mean_error_pct, 4) if errors else None
        _pt.max_error_pct = round(errors.max_error_pct, 4) if errors else None
    return result
