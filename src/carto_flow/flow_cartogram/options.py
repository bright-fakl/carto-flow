"""
Configuration options and status enums for morphing algorithms.

Configuration classes for controlling cartogram generation behavior.

Classes
-------
MorphStatus
    Enum for morphing operation status values.
MorphOptions
    Dataclass with comprehensive validation.
MorphOptionsError
    Base exception for validation errors.

Examples
--------
>>> from carto_flow.flow_cartogram import MorphOptions
>>>
>>> # Use preset configurations
>>> options = MorphOptions.preset_fast()
>>>
>>> # Or customize parameters
>>> options = MorphOptions(grid=256, n_iter=100, mean_tol=0.05)
"""

import warnings
from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, Literal, Optional

from .grid import Grid, GridSpec, LadderSpec

if TYPE_CHECKING:
    from .anisotropy import VelocityModulator
    from .density import DensityModulator

VALIDITY_CHECK = "check"
VALIDITY_REPAIR_CROSSINGS = "repair-crossings"
VALIDITY_REPAIR_QUADTREE = "repair-quadtree"
VALIDITY_VALUES = (VALIDITY_CHECK, VALIDITY_REPAIR_CROSSINGS, VALIDITY_REPAIR_QUADTREE)
"""The values of ``MorphOptions.validity``; mutually exclusive."""

__all__ = [
    "VALIDITY_CHECK",
    "VALIDITY_REPAIR_CROSSINGS",
    "VALIDITY_REPAIR_QUADTREE",
    "VALIDITY_VALUES",
    "MorphOptions",
    "MorphOptionsConsistencyError",
    "MorphOptionsError",
    "MorphOptionsValidationError",
    "MorphStatus",
]


class MorphStatus(str, Enum):
    """Status values for morphing operations.

    Inherits from str for backward compatibility with string comparisons.

    Values
    ------
    ORIGINAL : str
        Original unmorphed state (no morphing performed)
    CONVERGED : str
        Algorithm converged within tolerance thresholds
    STALLED : str
        Algorithm stopped because ``stall_patience`` consecutive cycles
        (windows of ``max(recompute_every, 10)`` iterations) made no progress
    COMPLETED : str
        Algorithm ran all ``n_iter`` iterations without converging or stalling
    RUNNING : str
        Algorithm is still running (intermediate status)
    FAILED : str
        A run on the sphere ended because a ring of a polygon had degraded so far that it could not be represented.
        The result is the best iterate before that
    """

    ORIGINAL = "original"
    CONVERGED = "converged"
    STALLED = "stalled"
    COMPLETED = "completed"
    RUNNING = "running"
    FAILED = "failed"

    def __str__(self) -> str:
        return self.value


# ============================================================================
# Custom Exceptions
# ============================================================================


class MorphOptionsError(ValueError):
    """Base exception for MorphOptions validation errors."""

    pass


class MorphOptionsValidationError(MorphOptionsError):
    """Field validation errors (type, range, format)."""

    pass


class MorphOptionsConsistencyError(MorphOptionsError):
    """Logical consistency errors between related fields."""

    pass


# ============================================================================
# Configuration Data Class
# ============================================================================


@dataclass
class MorphOptions:
    """Configuration options for morphing algorithms with comprehensive validation.

    This class validates all options to ensure numerical stability and logical
    consistency for cartogram generation algorithms. Validation occurs during
    construction, direct attribute assignment, and when creating modified copies.

    Grid specification (``grid``):
        - an int or ``(nx, ny)``: one grid of that many points, built from the bounds of the data
          with a margin of 0.5 and rectangular cells
        - ``GridSpec(size, margin, square)``: one grid with its margin and squareness
        - ``LadderSpec(min_resolution, levels, margin, square)`` or ``"auto"`` (``LadderSpec()``): a ladder of
          resolutions that ``create_flow_cartogram`` and ``CartogramWorkflow.morph`` run from coarse to fine
        - a ``Grid``: a prebuilt grid in data coordinates
        - ``None``: a 100 x 100 grid

    Note
    ----
    ``grid_size`` is a deprecated alias of ``grid``. ``grid_margin`` and ``grid_square`` are deprecated:
    they apply to an int or tuple ``grid`` (defaults 0.5 and False); put them in a ``GridSpec`` or
    ``LadderSpec`` instead.

    Validation
    ----------
    - All numeric parameters are validated for type and range constraints
    - Logical consistency between related parameters is enforced
    - Invalid values raise MorphOptionsValidationError with detailed messages
    - Validation occurs on construction, direct assignment, and copy operations
    """

    # Grid construction parameters
    grid: int | tuple[int | None, int | None] | GridSpec | LadderSpec | Grid | Literal["auto"] | None = 256
    grid_size: int | tuple[int | None, int | None] | GridSpec | LadderSpec | Literal["auto"] | None = None
    grid_margin: float | None = None
    grid_square: bool | None = None

    # Computation options
    dt: float = 0.2
    n_iter: int = 500
    """Maximum number of iterations. For a ladder of resolutions (``LadderSpec`` or ``"auto"`` in ``grid``) it is
    the total over all levels: each level can use what the previous levels left."""
    recompute_every: int | None = 10
    """Maximum number of iterations a computed velocity field is reused; ``recompute_on_rise`` can recompute it earlier
    (None: not recomputed on the clock)."""
    recompute_on_rise: float | None = 0.01
    """Relative rise of the score that triggers an early recompute of the velocity field.

    This adds to ``recompute_every`` and does not replace it. If None, the field is recomputed only every
    ``recompute_every`` iterations. Otherwise (default 0.01) it is also
    recomputed before the next iteration whenever the score ``max(mean_error / mean_tol,
    max_error / max_tol)`` (log2 errors) rose by more than this fraction (0.0 for any rise, 0.01 for
    1%) compared with the previous iteration, provided the field has been used for at least one
    iteration. ``recompute_every`` stays the maximum interval between recomputes. The window used for
    stall detection does not depend on when recomputes happen.
    """
    adaptive_dt: bool = True
    """Shrink the step when the area errors alternate in sign.

    The step moves the fastest point ``dt`` grid cells whatever the error, so close to the target
    each step overshoots: the areas alternate around their targets with an amplitude proportional to
    ``dt``, and a tolerance below that amplitude is met only when the oscillation happens to dip
    below it. With ``adaptive_dt`` a region counts as inverted if the sign of its area error
    (current area against target area) changed in any of the last 3 iterations, between two
    iterations in which its log2 error exceeds 10 % of ``log2(1 + max_tol)`` (a tight tolerance
    sees the sign of smaller errors). Far from the target almost no region inverts. When more than
    30 % of the regions are inverted the step is multiplied by ``1 - 0.6 * share`` (share of
    inverted regions), down to ``dt * 1e-5``; the next 3 iterations cannot shrink it again. The step
    never grows back. Apart from that dead band the rule does not depend on the tolerances, and it
    does not depend on ``recompute_every`` or ``recompute_on_rise``.

    During the first ``max(recompute_every, 10)`` iterations the step is also limited to the score
    of the current state divided by 10 (not below ``dt * 1e-5``), so a run that continues from a
    geometry near the target (a multiresolution level, a refinement, a second phase) does not start
    with a full step that undoes it. A run that starts far from the target (score above 10) is not
    affected.

    False: constant ``dt``.
    """
    snapshot_every: int | None = None
    mean_tol: float = 0.05  # Percentage tolerance, e.g., 0.05 = 5%
    max_tol: float = 0.10  # Percentage tolerance, e.g., 0.10 = 10%

    # Anisotropy options
    Dx: float = 1.0  # Flow amplification in x: higher = stronger horizontal flow
    Dy: float = 1.0  # Flow amplification in y: higher = stronger vertical flow
    anisotropy: Optional["VelocityModulator"] = None
    density_mod: Optional["DensityModulator"] = None

    # Unit scaling options
    domain: str = "plane"
    """Surface the cartogram is computed on. The cartogram functions set it from their ``projection`` argument.

    - ``"plane"``: the coordinates of the computation, as a plane.
    - ``"sphere"`` (``projection="sphere"``): the whole earth. The input (longitude and latitude, or any projection) is
      converted to the cylindrical equal-area plane of the sphere, where the west and east edges are the same meridian,
      and the velocity is solved on the sphere. Areas are those on the earth. ``to_geodataframe``, ``get_geometry``,
      ``get_landmarks`` and ``get_coords`` return the coordinate system of the input. ``grid`` is the number of cells
      around the equator, which must be even, or ``(nx, ny)``, for a longitude-latitude grid of the whole earth.
      Vertices move on the sphere and cross longitude 180 and the poles. Not supported: ladders of grids, a ``Grid``
      object, a grid margin or squareness, ``Dx``/``Dy``, ``anisotropy``, ``density_mod``, ``validity`` repairs,
      ``density_rasterization="center"``, ``landmark_probes`` and ``get_landmarks(uniform=True)`` /
      ``get_coords(uniform=True)``. Landmarks (points, lines, polygons) and displacement coordinates (points, grid or
      mesh) are carried by the flow: every vertex of a point or line moves on the sphere by the velocity at its position,
      across the poles and longitude 180, and a polygon moves like a region. In longitude and latitude, a returned point
      has a longitude in (-180, 180], a line is cut where it crosses longitude 180 and a polygon is split at the
      antimeridian like the regions; the grid and mesh formats keep their shape and their longitudes continue from the
      input, so they can exceed +-180.
    """

    area_scale: float = 1.0  # Multiplier for area values (e.g., 1e6 to convert m² to km²)

    component_scaling: str | None = None
    """Scaling of the separate landmasses of the input toward their target areas.

    - ``"none"``: no scaling.
    - ``"prescale"``: every group of adjacent geometries (connected component) is uniformly scaled toward the area
      implied by the global target density, before the morph starts. This reduces distortion of the outer boundary,
      especially for maps with disconnected regions (archipelagos, separate land masses): the morph then mostly
      redistributes area within each component. A component that shrinks is scaled fully; a component that grows
      stops before it overlaps another one, and the morph carries out what it can of the rest. A ``UserWarning`` is
      issued when components overlap anyway, which shrinking around another component can cause. The landmarks are
      scaled with the component that contains them; the displacement coordinates are only with ``prescale_coords``.
      A landmark outside every geometry (for example in water) is not moved, with a ``UserWarning``; ``"flow"``
      moves it.
    - ``"prescale-exact"``: as ``"prescale"``, but every component is scaled to its target area, and a ``ValueError``
      is raised when that makes components overlap by over 1 % of the area of the smaller geometry.
    - ``"flow"``: the landmasses grow and shrink as whole shapes during the morph, and the flow moves area only between
      the regions within a landmass. Landmarks and displacement coordinates are carried by the combined motion. A
      landmass is a set of polygons that share borders, with the polygons of a region that lie close to each other
      linked; every other separate polygon is a landmass of its own. Input with one landmass is morphed as with
      ``"none"``. See ``component_strength``, ``component_blend_width`` and ``component_reach``. Each iteration that
      recomputes the velocity field costs more than without component scaling. In a ladder of grids every level uses
      it. ``Dx``/``Dy`` and ``anisotropy`` shape the flow between the regions, not the scaling of the landmasses;
      ``density_mod`` modulates the density the flow solver works on.

    With ``projection="sphere"`` every group is scaled about its center in the equal-area projection centered on the
    group, under the same rules. A growing group also stays short of the antipode of its center, and one without a
    center or containing its antipode is left as it is by ``"prescale"``.

    None (default) means unset, which behaves as ``"none"``; ``create_voronoi_cartogram(premorph=...)`` then uses
    ``"prescale"`` when ``VoronoiOptions.prescale_components`` is True. An explicit value is used as given.
    """
    component_strength: float = 1.0
    """With ``component_scaling="flow"``: the fraction, 0 to 1, of a landmass's change of size that is carried out by
    scaling the landmass as a whole. The flow between its regions carries out the rest."""
    component_blend_width: float | None = None
    """With ``component_scaling="flow"``: the distance, in the units of the coordinates of the computation, over which
    the motion of a landmass fades away from its land. None (default): ``0.773 * 0.02 * sqrt(total land area)``. A width
    below 1.5 grid cells, which the grid does not resolve, is raised to 1.5 cells, so the default result depends on the
    grid when the cells are large."""
    component_reach: float | None = None
    """With ``component_scaling="flow"``: the distance, in the units of the coordinates of the computation, over which
    landmasses affect each other's motion. None (default): ``0.163 * sqrt(total land area)``."""
    prescale_coords: bool = False
    """Also scale the displacement coordinates with the component that contains them when ``component_scaling`` is "prescale" or
    "prescale-exact".

    The landmarks follow the geometries they refer to, so they are always scaled with them. Displacement coordinates
    are not tied to the geometries: a grid of points that is carried along to show the deformation of the plane may
    be wanted without the pre-scaling, points that mark positions on the map with it. With False (default) the
    displacement coordinates start where they are given. To mix both kinds, pass the points that follow the
    geometries as ``landmarks`` (point geometries are accepted) and the others as ``displacement_coords``.
    """

    # Output options
    landmark_probes: int = 0
    """Number of probe points per region for ``get_landmarks(uniform=True)`` and ``get_coords(uniform=True)``.

    Points that are uniform in a region before the morph crowd the border of an expanding region, because the flow
    scales the area less near the border. The correction needs the crowding as a function of the distance to the border,
    which probe points, uniform in every region before the morph and carried with the morph by ``create_flow_cartogram``
    and ``CartogramWorkflow``, measure independently of the landmarks. With 0 (default) no probes are carried, and
    ``get_landmarks(uniform=True)`` uses the point landmarks themselves, which works when they were uniform in their
    region and numerous (dot density, about 30 per region). Lines, polygons, other point sets and displacement
    coordinates need probes; 50 per region are enough. Each saved snapshot stores the position and area scaling of the probes.
    """
    save_internals: bool = False
    show_progress: bool = True
    progress_message: str | None = None
    benchmark: bool = False
    """Record per-phase wall-clock time inside the morphing loop.

    When True, a Benchmark object is attached to the returned Cartogram
    as ``cartogram.benchmark``.  Useful for diagnosing which phase
    dominates runtime and whether parallelism overhead outweighs its benefit.
    """

    error_floor: float = 1e-3
    """Smallest area the error metrics resolve, as a fraction of the mean target area.

    Before taking the log2 ratio, both the current and the target area of a region are raised to a
    floor: ``error_floor * mean(target areas)``, and for a region with a positive value at most a
    quarter of its target area. A collapsed or zero-valued region therefore has a finite error, a
    region with value 0 counts as on target while its area stays below the floor, and a region with a
    positive value is measured against its own target. With ``component_scaling="flow"``, the floor
    is also the target area of a region with value 0. The floor does not depend on the grid, so the
    reported errors (``mean_error_pct``, ``max_error_pct``, the convergence history and the snapshot
    errors) are comparable between grid sizes and between the levels of a multiresolution morph.
    ``0`` disables the floor (a zero area then gives an infinite error).
    """

    area_tol_cells: float = 0.0
    """Stops the morph early once small regions are as close to their target as this many cells of area.

    A region whose area differs from its target by at most ``area_tol_cells`` cells (``dx * dy`` of the grid of the
    run) counts as on target, whatever its relative error: the condition for a region is ``relative error < max_tol``
    OR ``area difference <= area_tol_cells`` cells. Use it when a small absolute size is good enough for the small
    regions even if their relative error is large. It does not make the result more accurate: it lets the convergence
    test pass earlier, so the morph ends with ``CONVERGED`` while excused regions may still be far off in relative
    terms. The excused regions count as on target in the convergence test, in the stall rule and in the choice of the
    best iterate; the reported errors (``mean_error_pct``, ``max_error_pct``, the convergence history and the snapshot
    errors) are the true relative errors. ``Cartogram.n_unresolved`` counts the excused regions whose relative error is
    not below ``max_tol``. ``0`` (default) turns the tolerance off. In a multiresolution morph the tolerance is the
    same area at every level, ``area_tol_cells`` cells of the finest grid, so a coarse level is not stopped earlier
    than the finest level could resolve.
    """

    density_rasterization: str = "exact"
    """How the density is rasterized onto the grid.

    - ``"exact"`` (default): each cell takes the area-weighted mean density over the cell, so every
      region takes part in proportion to its area and the integral of the density over the grid
      equals the total value. Costs about as much as ``"center"`` (less from grid 256 up).
      ``parallel_density`` is ignored.
    - ``"center"``: each cell takes the density of the geometry that contains its center. Every
      region is quantized to whole cells, and a region smaller than a cell that contains no cell
      center is invisible to the flow.
    """

    # Parallel computation options
    parallel_fft: bool | int = False
    """Control FFT thread count for the velocity (Poisson solve) phase.

    The count is passed to ``scipy.fft`` as ``workers``. More than one thread
    pays off on large grids (longer side about 1024 and above), and the gain
    applies to the velocity solves only. On small grids it can be slower than
    one thread. Displacement and area phases always run serially.

    - False: 1 FFT thread (serial)
    - True: max(cpu_count()-1, 1) threads
    - N (int > 1): exactly N threads (capped at cpu_count()-1)
    """

    parallel_density: bool | int = False
    """Control thread count for the density rasterisation phase (ThreadPoolExecutor).

    Whether threading helps depends on geometry count and grid size:

    - Few large geometries (e.g. ~50 states, grid ≥ 1024): ~1.4x speedup
    - Many small geometries (e.g. ~430 districts): threading is slower because
      Future-submission overhead exceeds per-geometry work

    - False: serial density loop
    - True: all available cores (os.cpu_count())
    - N (int > 1): exactly N worker threads
    """

    # Stall detection
    stall_patience: int | None = 4
    """Number of consecutive cycles without progress that ends the run as stalled.

    The velocity field is reused between recomputes, so the error follows a sawtooth. Stall
    detection therefore judges windows of ``max(recompute_every, 10)`` iterations ("cycles",
    10 iterations if ``recompute_every`` is below 10 or None), counted from the first iteration
    and independent of when recomputes actually happen (also with ``recompute_on_rise``). For each
    completed window the minimum of the mean-error ratio ``mean_error / mean_tol`` and the minimum
    of the max-error ratio ``max_error / max_tol`` (log2 errors, as in the convergence test) are
    recorded; a ratio below 1 means that component is satisfied. A component counts toward
    progress only while it is still violated (its window minimum is above 1) and its window
    minimum is lower than that component's best over the earlier windows by at least the improvement
    required by ``stall_min_efficiency``. The window is progress if any component counts, so a max error that
    stays fixed while a still violated mean error falls is progress, whereas improvements of a
    satisfied component, or of a component that regressed above 1 without beating its earlier
    best, are not. A window in which neither component is violated does not count either.
    The run stops with status ``STALLED`` after ``stall_patience``
    consecutive windows without progress, so a stall is detected after at least ``stall_patience``
    windows, and an incomplete last window is not judged.

    When the run does not converge, the returned state is the best iterate (see
    ``Cartogram.best_iteration``).

    If None, stall detection is disabled and the algorithm runs until convergence or ``n_iter``.

    A stalled morph can be continued with ``CartogramWorkflow.morph(stall_patience=None, n_iter=N)``: the next pass
    starts from the best iterate, with the previous options and the given overrides.
    """

    wait_for_lagging_regions: bool = True
    """Whether the run keeps going while the regions that are still above the tolerance improve.

    The mean error is dominated by the regions that are already close and the max error is held by one region, so a
    group of lagging regions can improve steadily without either moving enough to count as progress. With True a
    third component of the stall rule judges the lagging error (the total log2 error of the regions in excess of
    ``max_tol``, plus the excess of the mean over ``mean_tol`` times the number of regions) the same way as the mean
    and the max, and the best iterate is the one with the lowest lagging error instead of the lowest of the mean and
    max ratios. A run whose lagging regions have stopped improving still stalls, and ``n_iter`` still bounds the run.
    In a multiresolution morph with one set of options only the finest level follows the lagging regions, so
    that the coarse levels, whose smallest regions cannot be resolved, do not use the iterations of the finest one.
    With False the rule judges the mean and the max only.
    """

    stall_min_efficiency: float = 0.05
    """Improvement of a cycle minimum per unit of distance moved that counts as progress (see ``stall_patience``).

    The expected improvement of an iteration follows from the step: the fastest point moves ``dt`` times the step
    fraction of the adaptive step cells, and a region of linear size ``L`` changes its area, and with it its error, by a
    fraction of order ``distance / L``. A cycle therefore has to lower a violated component's minimum below its best
    earlier minimum by at least ``stall_min_efficiency`` times the distance moved in the cycle divided by ``L``, the
    square root of the area-weighted mean target area. Smaller decreases do not reset the stall count. The required
    improvement thus falls with the cell size (a finer grid moves less per iteration), with a smaller ``dt`` or
    step fraction, and with larger regions, so that a run that makes steady progress is not ended as stalled. At 0.05
    a cycle of 10 iterations at the default ``dt`` of 0.2 on regions of 8 cells has to improve by 1%.
    """

    # Validity of the output polygons
    validity: str = VALIDITY_CHECK
    """What the morph does about output polygons that self-intersect.

    Vertices move individually through the velocity field, so where a region is squeezed into a strip narrower
    than the vertex spacing, the segments of its boundary can cross and the output polygon is invalid. The values
    are mutually exclusive.

    - ``"check"`` (default): the validity is only checked. At the end of the run the returned (best) iterate is
      tested; the invalid regions are listed in ``Cartogram.invalid_regions`` and the run warns. The geometry is not
      changed and no vertex is inserted: the output has the vertices of the input.
    - ``"repair-crossings"``: validated windows. Every ``validity_repair_every`` windows (a window is the span of
      iterations between two recomputes of the velocity field) and at the end of the run, a crossing test finds the
      crossing segments. Each is split at the midpoint of its chord at the start of the span, and the new vertex is
      moved through the recorded steps of the span, so it lies on the path the flow gives it. The new segments are
      tested again, for at most 14 rounds. No input vertex is moved or removed, the output has more vertices than
      the input, and ``Cartogram.vertex_lineage`` maps the vertices of earlier states to those of the output. The
      test covers all regions together, so overlaps between neighbors are repaired too. The returned (best) iterate
      is tested as well. Regions that remain invalid, such as zero-width features of the input, are listed in
      ``Cartogram.invalid_regions``.
    - ``"repair-quadtree"``: quadtree windows, after Miaji et al., arXiv:2511.08121. At every recompute of the velocity field a graded quadtree is built from the
      density (with ``component_scaling="flow"``, from the density of the total motion: the solver input plus the
      divergence of the component scaling's field) and its leaves are triangulated. Vertices are inserted where the region boundaries cross an edge of
      the triangulation, so that every segment lies inside one triangle. During the window only the nodes of the
      mesh are advected through the field, and the vertices move with the piecewise-affine map of the triangles, so
      segments cannot cross as long as no triangle inverts. A leaf whose triangles invert is repaired. The mesh is
      kept for the following windows and rebuilt after a repair or when a triangle has been squeezed to a small
      fraction of its area. At each rebuild, inserted vertices that lie on the chord of their neighbors are removed
      if the chord crosses no other segment. No input vertex is moved or removed. The output has more vertices than
      the input and than with ``"repair-crossings"``, and ``Cartogram.vertex_lineage`` records insertions and
      removals. It takes more time than ``"repair-crossings"``. Prefer it for input whose segments are much longer
      than the grid cells, where the crossing test of ``"repair-crossings"`` cannot catch the crossings.

    With ``"repair-crossings"`` the number of vertices that a run inserts is capped at ``max(5000, n // 100)``, with
    ``n`` the number of input vertices. A crossing that the flow itself creates (a fold) is found again by every
    check and splitting does not remove it, so without the cap the insertions would not end. When a check would
    exceed the cap, it stops before that round, the run warns, and the run continues as with ``"check"``: no
    further fields are stored, no further check or repair runs, and the polygons that are invalid at the end are
    listed in ``Cartogram.invalid_regions``.

    The check of ``"repair-crossings"`` stores the velocity fields of a span (float32, bounded by
    ``validity_memory_mb``) and one copy of the coordinates; ``"repair-quadtree"`` stores no field, only the mesh and
    36 bytes per vertex. The snapshots of ``snapshot_every`` keep the vertices they had when recorded.
    """

    validity_repair_every: int = 10
    """Windows between two crossing tests with ``validity="repair-crossings"``; not used by ``"repair-quadtree"``.

    A longer span costs fewer tests and stores more fields; the memory budget ``validity_memory_mb`` can end a span
    earlier. A test after every window finds crossings that disappear by themselves in the next window and costs
    accuracy and time, so the default of 10 windows is suitable for most inputs. The value is validated but unused
    with ``validity="check"``.
    """

    validity_memory_mb: float = 128.0
    """Memory budget in MB (2**20 bytes) for the velocity fields that ``validity="repair-crossings"`` stores.

    The field of every window of a span is stored as float32, two components of ``nx * ny`` cells: ``2 * 4 * nx *
    ny`` bytes. A grid of 2048 by 2048 cells takes 32 MB per field, and the 2048 by 1408 cells of the finest grid of
    the US county examples 22 MB. When the stored fields have reached this size at the start of a window, the span
    ends early: the crossing test and the repair run then, although ``validity_repair_every`` windows have not passed,
    the stored fields are released and a new span starts. The number of windows between two checks is thus the
    smaller of ``validity_repair_every`` and the number of fields that reach the budget, ``ceil(validity_memory_mb /
    field size)``: shorter than ``validity_repair_every`` on a fine grid or with a small value.

    A window's field is always stored, so the memory of the check is bounded by this value plus one field plus one
    copy of the coordinates, whatever ``recompute_every`` and ``validity_repair_every`` are.

    Short spans cost time, because every check tests all segments. A check after every window or two can also find
    crossings that the next window would remove, which costs accuracy and time. A value that holds only one or two
    fields of the finest grid is therefore not useful: for ``validity_repair_every`` windows between checks choose at
    least ``validity_repair_every`` times the field size (320 MB for 10 fields of 32 MB), or lower
    ``validity_repair_every`` to what the memory holds.

    The value is validated but unused with ``validity="check"`` and ``validity="repair-quadtree"``, which store no
    fields.
    """

    def get_grid(self, bounds: tuple[float, float, float, float]) -> "Grid":
        """Get the Grid object for computation with clear precedence.

        Parameters
        ----------
        bounds : Tuple[float, float, float, float]
            Bounding box as (min_x, min_y, max_x, max_y)

        Returns
        -------
        Grid
            Grid object for spatial discretization
        """
        from .grid import Grid

        if self.domain == "sphere":
            from ._sphere import sphere_grid

            return sphere_grid(self.grid)  # type: ignore[arg-type]
        if isinstance(self.grid, Grid):
            # Grid object provided - use it, ignore other grid params
            return self.grid
        spec = self.grid_spec
        if isinstance(spec, LadderSpec):
            raise ValueError(  # noqa: TRY004
                "grid describes a ladder of resolutions; run it with create_flow_cartogram or CartogramWorkflow.morph"
            )
        if spec is not None:
            return Grid.from_bounds(bounds, spec.size, spec.margin, spec.square)
        # Default grid
        return Grid.from_bounds(bounds, size=100)

    @property
    def grid_spec(self) -> "GridSpec | LadderSpec | None":
        """``grid`` as a ``GridSpec`` or ``LadderSpec`` (None when ``grid`` is None or a ``Grid``)."""
        size = self.grid
        if size is None or isinstance(size, Grid):
            return None
        if isinstance(size, (GridSpec, LadderSpec)):
            return size
        if isinstance(size, str):
            return LadderSpec()
        return GridSpec(
            tuple(size) if isinstance(size, list) else size,
            0.5 if self.grid_margin is None else self.grid_margin,
            False if self.grid_square is None else self.grid_square,
        )

    def copy_with(self, **kwargs) -> "MorphOptions":
        """Create a copy of this MorphOptions instance with specified options overridden.

        Parameters
        ----------
        **kwargs
            Keyword arguments corresponding to MorphOptions fields to override

        Returns
        -------
        MorphOptions
            New MorphOptions instance with the specified options overridden

        Examples
        --------
        Create new options with different iteration count and time step:

        >>> new_opts = opts.copy_with(n_iter=200, dt=0.15)

        Create options with different tolerance values:

        >>> strict_opts = opts.copy_with(mean_tol=0.01, max_tol=0.02)

        Chain multiple modifications:

        >>> final_opts = opts.copy_with(n_iter=150).copy_with(dt=0.1)
        """
        # Validate that all provided kwargs are valid MorphOptions fields
        valid_fields = {field.name for field in self.__dataclass_fields__.values()}
        invalid_fields = set(kwargs.keys()) - valid_fields
        if invalid_fields:
            raise ValueError(f"Invalid field(s): {invalid_fields}. Valid fields are: {valid_fields}")

        # Use dataclasses.replace to create a new instance with overridden fields
        # This will automatically trigger validation via __post_init__
        try:
            new_options = replace(self, **kwargs)
        except Exception as e:
            # Re-raise validation errors with additional context about which fields were being modified
            field_list = ", ".join(kwargs.keys())
            if isinstance(e, MorphOptionsValidationError):
                raise MorphOptionsValidationError(f"Failed to create options with {field_list}: {e!s}") from e
            else:
                # Re-raise other exceptions (like dataclass field errors) as-is
                raise
        else:
            return new_options

    def __post_init__(self):
        """Validate options after dataclass initialization."""
        if self.grid_size is not None:
            self._warn_grid_size()
            self.grid = self.grid_size
            self.grid_size = None
        self._validate()
        for name in ("grid_margin", "grid_square"):
            if getattr(self, name) is not None:
                warnings.warn(
                    f"MorphOptions.{name} is deprecated and will be removed in the next major release; "
                    "pass a GridSpec or LadderSpec as grid instead.",
                    DeprecationWarning,
                    stacklevel=3,
                )
        # Mark that validation has been initialized
        super().__setattr__("_validation_initialized", True)

    @staticmethod
    def _warn_grid_size() -> None:
        warnings.warn(
            "MorphOptions.grid_size is deprecated and will be removed in the next major release; use grid.",
            DeprecationWarning,
            stacklevel=4,
        )

    def __setattr__(self, name: str, value) -> None:
        """Validate individual fields when assigned directly."""
        if name == "prescale_components":  # would otherwise be set and never read
            raise AttributeError('MorphOptions.prescale_components was replaced by component_scaling="prescale"')
        if name == "grid_size" and hasattr(self, "_validation_initialized"):
            # Deprecated alias: assign to grid
            if value is None:
                return
            self._warn_grid_size()
            name = "grid"
        # Only validate after full initialization to avoid recursion during __init__
        # Check if we're fully initialized by looking for a marker attribute
        if (
            hasattr(self, "_validation_initialized") and name != "_validation_initialized" and not name.startswith("_")
        ):  # Skip private attributes
            # Validate the new value before setting it
            self._validate_single_field(name, value)

        # Set the attribute (only if validation passed or during initialization)
        super().__setattr__(name, value)

    def _validate(self) -> None:
        """Comprehensive validation of all fields and their consistency."""
        errors = []

        # Field-level validation
        field_errors = self._validate_all_fields()
        errors.extend(field_errors)

        # Logical consistency validation
        consistency_errors = self._validate_consistency()
        errors.extend(consistency_errors)

        if errors:
            raise MorphOptionsValidationError("; ".join(errors))

    def _validate_all_fields(self) -> list[str]:
        """Validate all individual fields and return list of error messages."""
        errors = []

        # Validate each field using the single validation method
        field_names = [
            "domain",
            "grid",
            "grid_margin",
            "grid_square",
            "dt",
            "n_iter",
            "recompute_every",
            "snapshot_every",
            "mean_tol",
            "max_tol",
            "Dx",
            "Dy",
            "anisotropy",
            "density_mod",
            "area_scale",
            "save_internals",
            "landmark_probes",
            "show_progress",
            "progress_message",
            "benchmark",
            "component_scaling",
            "component_strength",
            "component_blend_width",
            "component_reach",
            "prescale_coords",
            "adaptive_dt",
            "stall_patience",
            "wait_for_lagging_regions",
            "stall_min_efficiency",
            "validity",
            "validity_repair_every",
            "validity_memory_mb",
            "recompute_on_rise",
            "error_floor",
            "area_tol_cells",
            "density_rasterization",
            "parallel_fft",
            "parallel_density",
        ]

        for field_name in field_names:
            field_error = self._validate_field_value(field_name, getattr(self, field_name))
            if field_error:
                errors.append(field_error)

        return errors

    def _validate_field_value(self, field_name: str, value) -> str | None:
        """Single source of truth for field validation logic."""
        if field_name == "domain":
            if value not in ("plane", "sphere"):
                return 'domain must be "plane" or "sphere"'
        # Grid parameters
        elif field_name == "grid":
            if value is not None:
                return self._validate_grid(value)
        elif field_name == "grid_margin":
            if value is not None and (not isinstance(value, (int, float)) or value < 0):
                return "grid_margin must be a non-negative number"
        elif field_name == "grid_square":
            if value is not None and not isinstance(value, bool):
                return "grid_square must be a boolean"
        elif field_name == "density_rasterization":
            if value not in ("center", "exact"):
                return 'density_rasterization must be "center" or "exact"'
        elif field_name in ("parallel_fft", "parallel_density"):
            if not isinstance(value, (bool, int)) or (
                isinstance(value, int) and not isinstance(value, bool) and value <= 0
            ):
                return f"{field_name} must be True, False, or a positive integer"

        # Computation parameters
        elif field_name == "dt":
            if not isinstance(value, (int, float)) or value <= 0 or value > 1.0:
                return "dt must be > 0 and <= 1.0"
        elif field_name == "n_iter":
            if not isinstance(value, int) or value <= 0:
                return "n_iter must be a positive integer"
        elif field_name == "recompute_every":
            if value is not None and (not isinstance(value, int) or value <= 0):
                return "recompute_every must be a positive integer"
        elif field_name == "snapshot_every":
            if value is not None and (not isinstance(value, int) or value <= 0):
                return "snapshot_every must be a positive integer"
        elif field_name == "mean_tol":
            if not isinstance(value, (int, float)) or value <= 0 or value > 1.0:
                return "mean_tol must be > 0 and <= 1.0"
        elif field_name == "max_tol":
            if not isinstance(value, (int, float)) or value <= 0 or value > 1.0:
                return "max_tol must be > 0 and <= 1.0"

        # Anisotropy parameters
        elif field_name == "Dx":
            if not isinstance(value, (int, float)) or value <= 0:
                return "Dx must be a positive number"
        elif field_name == "Dy":
            if not isinstance(value, (int, float)) or value <= 0:
                return "Dy must be a positive number"
        elif field_name == "anisotropy":
            if value is not None:
                from .anisotropy import VelocityModulator

                if not isinstance(value, VelocityModulator):
                    return "anisotropy must be a VelocityModulator instance or None"

        elif field_name == "density_mod":
            if value is not None:
                from .density import DensityModulator

                if not isinstance(value, DensityModulator):
                    return "density_mod must be a DensityModulator instance or None"

        # Unit scaling parameters
        elif field_name == "area_scale":
            if not isinstance(value, (int, float)) or value <= 0:
                return "area_scale must be a positive number"

        # Output parameters
        elif field_name == "landmark_probes":
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                return "landmark_probes must be a non-negative integer"
        elif field_name == "save_internals":
            if not isinstance(value, bool):
                return "save_internals must be a boolean"
        elif field_name == "show_progress":
            if not isinstance(value, bool):
                return "show_progress must be a boolean"
        elif field_name == "progress_message" and value is not None and not isinstance(value, str):
            return "progress_message must be a string or None"
        elif field_name == "benchmark" and not isinstance(value, bool):
            return "benchmark must be a boolean"

        # Stall detection options
        elif field_name == "stall_patience":
            if value is not None:
                if not isinstance(value, int) or isinstance(value, bool):
                    return "stall_patience must be an integer or None"
                elif value < 0:
                    return "stall_patience must be a non-negative integer or None"

        elif field_name == "error_floor":
            if not isinstance(value, int | float) or isinstance(value, bool) or not 0 <= value < 1:
                return "error_floor must be a number in [0, 1)"
        elif field_name == "area_tol_cells":
            if not isinstance(value, int | float) or isinstance(value, bool) or value < 0:
                return "area_tol_cells must be a non-negative number"
        elif field_name == "recompute_on_rise":
            if value is not None and (not isinstance(value, int | float) or isinstance(value, bool) or value < 0):
                return "recompute_on_rise must be a non-negative number or None"
        elif field_name == "wait_for_lagging_regions":
            if not isinstance(value, bool):
                return "wait_for_lagging_regions must be a bool"
        elif field_name == "stall_min_efficiency":
            if not isinstance(value, int | float) or isinstance(value, bool) or value < 0:
                return "stall_min_efficiency must be a non-negative number"

        elif field_name == "validity":
            if value not in VALIDITY_VALUES:
                return "validity must be one of " + ", ".join(f'"{v}"' for v in VALIDITY_VALUES)
        elif field_name == "validity_repair_every":
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                return "validity_repair_every must be a positive integer"
        elif field_name == "validity_memory_mb":
            if not isinstance(value, int | float) or isinstance(value, bool) or not value > 0:
                return "validity_memory_mb must be a positive number"

        # Outer-boundary distortion reduction options
        elif field_name == "adaptive_dt" and not isinstance(value, bool):
            return "adaptive_dt must be a boolean"
        elif field_name == "component_scaling" and value not in (
            None,
            "none",
            "prescale",
            "prescale-exact",
            "flow",
        ):
            return 'component_scaling must be "none", "prescale", "prescale-exact", "flow" or None'
        elif field_name == "component_strength":
            if not isinstance(value, int | float) or isinstance(value, bool) or not 0 <= value <= 1:
                return "component_strength must be a number from 0 to 1"
        elif field_name in ("component_blend_width", "component_reach"):
            if value is not None and (
                not isinstance(value, int | float) or isinstance(value, bool) or not 0 < value < float("inf")
            ):
                return f"{field_name} must be a positive number or None"
        elif field_name == "prescale_coords" and not isinstance(value, bool):
            return "prescale_coords must be a boolean"

        return ""  # No errors

    def _unsupported_on_sphere(self) -> list[str]:
        """Names of the given options that the method on the sphere does not support."""
        from .grid import Grid, LadderSpec

        spec = self.grid if isinstance(self.grid, GridSpec) else None
        size = spec.size if spec is not None else self.grid
        nx = size if isinstance(size, int) else size[0] if isinstance(size, tuple) else None
        unsupported = {
            "grid (a ladder or a Grid object)": isinstance(self.grid, (str, LadderSpec, Grid)),
            "grid margin or squareness": self.grid_margin is not None
            or self.grid_square is not None
            or (spec is not None and (spec.margin != GridSpec.margin or spec.square)),
            "grid (an odd number of cells around the equator)": isinstance(nx, int) and nx % 2 != 0,
            "Dx/Dy": self.Dx != 1.0 or self.Dy != 1.0,
            "anisotropy": self.anisotropy is not None,
            "density_mod": self.density_mod is not None,
            "validity repairs": self.validity != VALIDITY_CHECK,
            "density_rasterization='center'": self.density_rasterization != "exact",
            "landmark_probes": self.landmark_probes > 0,
        }
        return [name for name, present in unsupported.items() if present]

    def _validate_consistency(self) -> list[str]:
        """Validate logical consistency between related fields."""
        errors = []

        # Tolerance ordering
        if self.mean_tol > self.max_tol:
            errors.append(f"mean_tol ({self.mean_tol}) must be <= max_tol ({self.max_tol})")

        # Anisotropy consistency
        if self.anisotropy is not None and (self.Dx != 1.0 or self.Dy != 1.0):
            errors.append("cannot combine anisotropy modulator with Dx/Dy != 1.0")

        if self.domain == "sphere" and (named := self._unsupported_on_sphere()):
            errors.append(f"projection='sphere' does not support: {', '.join(named)}")

        return errors

    def _validate_grid(self, grid) -> str | None:
        """Validate the grid specification."""
        if isinstance(grid, (Grid, GridSpec, LadderSpec)):
            return None
        if isinstance(grid, str):
            return None if grid == "auto" else "grid as a string must be 'auto'"
        if isinstance(grid, int):
            if grid <= 0:
                return "grid as int must be positive"
        elif isinstance(grid, (tuple, list)) and len(grid) == 2:
            for i, size in enumerate(grid):
                if size is not None and (not isinstance(size, int) or size <= 0):
                    return f"grid[{i}] must be a positive integer or None"
        else:
            return "grid must be a positive integer, a tuple of (int, int), a GridSpec, a LadderSpec, 'auto' or a Grid"

        return None

    def _validate_single_field(self, field_name: str, value) -> None:
        """Validate a single field and its consistency with other fields."""
        errors = []

        # Validate the specific field using single source of truth
        field_errors = self._validate_field_value(field_name, value)
        if field_errors:
            errors.append(field_errors)

        # Check logical consistency with current object state
        # Create a temporary copy to check consistency without modifying self
        temp_kwargs = {field_name: value}
        temp_obj = replace(self, **temp_kwargs)
        consistency_errors = temp_obj._validate_consistency()
        if consistency_errors:
            errors.extend(consistency_errors)

        if errors:
            raise MorphOptionsValidationError(f"Invalid {field_name}={value}: {', '.join(errors)}")

    @staticmethod
    def _calculate_bounds_from_geometries(geometries) -> tuple[float, float, float, float]:
        """
        Calculate bounding box from a list of geometries.

        This helper method computes the overall bounds (min_x, min_y, max_x, max_y)
        that encompass all provided geometries. Used internally for automatic grid
        creation when no explicit bounds are provided.

        Parameters
        ----------
        geometries : iterable
            Collection of shapely geometries with bounds attribute

        Returns
        -------
        Tuple[float, float, float, float]
            Bounding box as (min_x, min_y, max_x, max_y)

        Raises
        ------
        AttributeError
            If geometries don't have bounds attribute
        """

        # Calculate bounds from all geometries
        bounds = None
        for geom in geometries:
            if bounds is None:
                bounds = geom.bounds
            else:
                bounds = (
                    min(bounds[0], geom.bounds[0]),
                    min(bounds[1], geom.bounds[1]),
                    max(bounds[2], geom.bounds[2]),
                    max(bounds[3], geom.bounds[3]),
                )
        return bounds  # type: ignore[return-value]

    @classmethod
    def preset_fast(cls) -> "MorphOptions":
        """Create options for a quick preview.

        A coarse grid (128), a larger step (``dt=0.3``) and loose tolerances (15 % mean, 25 % maximum
        area error) for exploring a map. The regions are only approximately on target, and a coarse
        grid does not resolve inputs with many small regions, such as the congressional districts.

        Returns
        -------
        MorphOptions
            Configuration for fast preview morphing

        Examples
        --------
        >>> options = MorphOptions.preset_fast()
        >>> result = create_flow_cartogram(gdf, 'population', options=options)
        """
        return cls(
            grid=128,
            n_iter=150,
            dt=0.3,
            mean_tol=0.15,
            max_tol=0.25,
            show_progress=True,
        )

    @classmethod
    def preset_balanced(cls) -> "MorphOptions":
        """Create options with balanced speed/quality trade-off.

        The same values as ``MorphOptions()``: grid 256, ``dt=0.2`` and tolerances of 5 % mean and 10 %
        maximum area error. This is the setting for most uses, and the one ``premorph`` of
        :func:`~carto_flow.voronoi_cartogram.create_voronoi_cartogram` builds on.

        Returns
        -------
        MorphOptions
            Configuration for balanced morphing

        Examples
        --------
        >>> options = MorphOptions.preset_balanced()
        >>> result = create_flow_cartogram(gdf, 'population', options=options)
        """
        return cls(
            grid=256,
            n_iter=500,
            dt=0.2,
            mean_tol=0.05,
            max_tol=0.1,
            show_progress=True,
        )

    @classmethod
    def preset_high_quality(cls) -> "MorphOptions":
        """Create options for publication-quality results.

        A fine grid (512), a small step (``dt=0.1``) and strict tolerances (1 % mean, 3 % maximum area
        error). The small step needs about twice the iterations of ``dt=0.2``; the maximum error
        at the end is lower and fewer regions end self-intersecting. Inputs with many regions smaller than
        a grid cell, such as the 3,108 counties, do not converge with any preset.

        Returns
        -------
        MorphOptions
            Configuration for high-quality morphing

        Examples
        --------
        >>> options = MorphOptions.preset_high_quality()
        >>> result = create_flow_cartogram(gdf, 'population', options=options)
        """
        return cls(
            grid=512,
            n_iter=1000,
            dt=0.1,
            mean_tol=0.01,
            max_tol=0.03,
            show_progress=True,
        )
