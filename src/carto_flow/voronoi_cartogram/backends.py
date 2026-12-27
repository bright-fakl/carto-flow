"""Backend objects for create_voronoi_cartogram.

Each backend encapsulates algorithm-specific parameters and factory methods.
``api.py`` calls ``build_field()`` and ``relax_step()`` without knowing which
concrete field class is in use.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from .fields import ExactField, RasterField

__all__ = [
    "AdhesiveBoundary",
    "ElasticBoundary",
    "ExactBackend",
    "RasterBackend",
    "RelaxationSchedule",
]


def _warn_internal(owner: str, name: str) -> None:
    """Warn that a tuning setting is internal and will stop being accepted in the next major release."""
    warnings.warn(
        f"{owner}.{name} is an internal tuning setting: a non-default value is deprecated and will no longer be "
        "accepted in the next major release. The default is the tested value.",
        DeprecationWarning,
        stacklevel=4,
    )


# ---------------------------------------------------------------------------
# Relaxation schedule
# ---------------------------------------------------------------------------


@dataclass
class RelaxationSchedule:
    """Decaying successive over-relaxation (SOR) schedule.

    At each iteration *i*, the relaxation factor is:

    .. code-block:: python

        max(minimum, start * decay**i)

    Parameters
    ----------
    start : float
        Initial relaxation factor.  ``1.0`` = standard Lloyd (move straight
        to cell centroid).  Values above 1 overshoot, cutting the number of
        iterations needed by 3-5x.  Values above 2 may diverge.
    decay : float
        Multiplicative factor applied each iteration, in ``[0, 1]``.
        ``1.0`` = constant; values below 1 gradually anneal toward
        ``minimum``.
    minimum : float
        Floor value after decay.  ``1.0`` (default) transitions to standard
        Lloyd in the final iterations.
    """

    start: float = 1.9
    decay: float = 0.98
    minimum: float = 1.0

    def __call__(self, iteration: int) -> float:
        return max(self.minimum, self.start * (self.decay**iteration))

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError(f"RelaxationSchedule.start must be >= 0, got {self.start}")
        if self.minimum < 0:
            raise ValueError(f"RelaxationSchedule.minimum must be >= 0, got {self.minimum}")
        if self.minimum > self.start:
            raise ValueError(f"RelaxationSchedule.minimum ({self.minimum}) must be <= start ({self.start})")
        if not (0.0 <= self.decay <= 1.0):
            raise ValueError(f"RelaxationSchedule.decay must be in [0, 1], got {self.decay}")


_RELAXATION_PRESETS: dict[str, Callable[[int], float]] = {
    "lloyd": lambda _: 1.0,
    "overrelax": RelaxationSchedule(start=1.9, decay=0.98, minimum=1.0),
}


def _resolve_relaxation(
    relaxation: float | str | RelaxationSchedule | Callable[[int], float],
) -> Callable[[int], float]:
    """Normalize any accepted relaxation spec to a ``(iteration) -> float`` callable."""
    if callable(relaxation):
        return relaxation
    if isinstance(relaxation, str):
        if relaxation not in _RELAXATION_PRESETS:
            raise ValueError(f"Unknown relaxation preset {relaxation!r}. Valid presets: {list(_RELAXATION_PRESETS)}")
        return _RELAXATION_PRESETS[relaxation]
    if isinstance(relaxation, (int, float)):
        v = float(relaxation)
        return lambda _: v
    raise TypeError(
        f"relaxation must be a float, str preset, RelaxationSchedule, or callable, got {type(relaxation).__name__!r}"
    )


# ---------------------------------------------------------------------------
# Boundary types
# ---------------------------------------------------------------------------


@dataclass
class AdhesiveBoundary:
    """Snap boundary centroids toward the outer boundary after each Lloyd step.

    Deprecated: dominated by :class:`ElasticBoundary` and ``generator_anchor``; it will be removed in the
    next major release.

    Parameters
    ----------
    strength : float
        Adhesion strength in ``[0, 1]``.  ``1.0`` = full snap to boundary;
        ``0.3-0.5`` = partial pull.  Only affects centroids whose original
        geometry intersects the outer boundary.
    """

    strength: float = 0.3

    def __post_init__(self) -> None:
        if not (0.0 <= self.strength <= 1.0):
            raise ValueError(f"AdhesiveBoundary.strength must be in [0, 1], got {self.strength}")
        warnings.warn(
            "AdhesiveBoundary is deprecated and will be removed in the next major release; use ElasticBoundary "
            "(or generator_anchor with premorph) instead.",
            DeprecationWarning,
            stacklevel=3,
        )


@dataclass
class ElasticBoundary:
    """FFT-driven elastic boundary deformation (RasterBackend only).

    The outer boundary is deformed by a velocity field driven by the density
    of the input regions, carried along by the flow: the weight per region
    area, with weight 1 per region without ``weights``.  The boundary moves
    outward next to regions whose weight share exceeds their area share and
    inward next to the others.  Without weights it therefore deforms toward
    regions of equal area, the common target of the cells.

    The *mismatch* is the share of the map area that belongs to the wrong
    region: half the sum over the carried regions of the absolute difference
    between area share and weight share.  The boundary stops once the flow has
    removed ``0.85 * strength`` of the mismatch of the input.

    Parameters
    ----------
    strength : float
        How far the boundary goes, in ``[0, 1]``: the removed share of the
        mismatch is ``0.85 * strength``.  ``0`` = rigid hard-clip.  The
        boundary takes one step per iteration and needs more iterations the
        larger ``strength`` is; with too few (``VoronoiOptions.n_iter``, or a
        convergence tolerance that ends the run) it removes less.  It also
        stops when the mismatch stops falling.
    step_scale : float
        Internal tuning setting (a non-default value is deprecated). Boundary advection speed as a
        fraction of the centroid advection speed, in ``(0, 1]``.  ``1.0`` = boundary and centroids
        co-advect at the same rate.
    density_smooth : float or None
        Internal tuning setting (a non-default value is deprecated). Gaussian smoothing sigma applied
        to the density field before solving the FFT velocity field.  ``None`` = no smoothing.
    min_boundary_points : int or None
        Internal tuning setting (a non-default value is deprecated).
        Minimum number of vertices to distribute along the boundary for elastic
        deformation tracking.  Simple shapes such as ``"bbox"`` or
        ``"convex_hull"`` have only a handful of corners after internal
        simplification — set this to roughly ``backend.resolution`` for smooth
        deformation.  ``None`` (default) uses whatever vertices remain after
        simplification, which preserves the original behavior for complex union
        boundaries.
    adhesion_strength : float
        Deprecated (a non-zero value warns; it will be removed in the next major release). Snap strength
        for boundary-touching centroids in ``[0, 1]``.
        ``0`` (default) = no snapping.  When ``> 0``, centroids whose original
        geometry touches the outer boundary are pulled toward the *current*
        deformed boundary after each elastic step — combining the elastic shape
        change with centroid adhesion in one pass.  Equivalent to using
        :class:`AdhesiveBoundary` together with elastic deformation, but with
        the snap target tracking the evolving boundary shape.
    """

    strength: float = 1.0
    step_scale: float = 1.0
    density_smooth: float | None = None
    min_boundary_points: int | None = None
    adhesion_strength: float = 0.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.strength <= 1.0):
            raise ValueError(f"ElasticBoundary.strength must be in [0, 1], got {self.strength}")
        if not (0.0 < self.step_scale <= 1.0):
            raise ValueError(f"ElasticBoundary.step_scale must be in (0, 1], got {self.step_scale}")
        if self.min_boundary_points is not None and self.min_boundary_points < 4:
            raise ValueError(f"ElasticBoundary.min_boundary_points must be >= 4, got {self.min_boundary_points}")
        if not (0.0 <= self.adhesion_strength <= 1.0):
            raise ValueError(f"ElasticBoundary.adhesion_strength must be in [0, 1], got {self.adhesion_strength}")
        if self.step_scale != 1.0:
            _warn_internal("ElasticBoundary", "step_scale")
        if self.density_smooth is not None:
            _warn_internal("ElasticBoundary", "density_smooth")
        if self.min_boundary_points is not None:
            _warn_internal("ElasticBoundary", "min_boundary_points")
        if self.adhesion_strength != 0.0:
            warnings.warn(
                "ElasticBoundary.adhesion_strength is deprecated and will be removed in the next major release.",
                DeprecationWarning,
                stacklevel=3,
            )


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------


@dataclass
class ExactBackend:
    """Exact scipy Voronoi + shapely clipping backend (Lloyd relaxation).

    Parameters
    ----------
    relaxation : float, str, RelaxationSchedule, or callable
        Internal tuning setting (a non-default value is deprecated).  Relaxation factor schedule.
        Accepted forms:

        * **float** — constant factor at every iteration.  ``1.0`` = standard
          Lloyd; values above 1 overshoot (faster convergence).
        * ``"lloyd"`` — constant 1.0 (standard Lloyd).
        * ``"overrelax"`` *(default)* — :class:`RelaxationSchedule` decaying
          from 1.9 → 1.0 over the run.
        * :class:`RelaxationSchedule` — explicit ``(start, decay, minimum)``.
        * **callable** ``(iteration: int) -> float`` — fully custom schedule.
    adjacency_spring : float
        Strength of the spring force pulling input-adjacent centroids together,
        blended into each Lloyd step.  ``0`` = pure Lloyd.  Values of 0.1-0.3
        gently prevent neighboring centroids from drifting apart.
    boundary : AdhesiveBoundary or None
        Deprecated (:class:`AdhesiveBoundary` will be removed in the next major release).
        ``None`` = off.

    Notes
    -----
    ``weights`` are not supported: they are ignored with a warning, the cells
    are plain Voronoi cells, and the run is reported as not converged when
    the mean area error against the weight-proportional targets exceeds
    ``VoronoiOptions.area_error_tol``.  Use :class:`RasterBackend` for
    weighted cells.

    Examples
    --------
    >>> from carto_flow.voronoi_cartogram import create_voronoi_cartogram, ExactBackend, VoronoiOptions
    >>> result = create_voronoi_cartogram(
    ...     gdf,
    ...     backend=ExactBackend(),
    ...     options=VoronoiOptions(n_iter=100),
    ... )
    """

    relaxation: float | str | RelaxationSchedule | Callable[[int], float] = "overrelax"
    adjacency_spring: float = 0.0
    intra_group_spring: float | None = None
    boundary: AdhesiveBoundary | None = None

    def __post_init__(self) -> None:
        _resolve_relaxation(self.relaxation)  # validate early
        if not (isinstance(self.relaxation, str) and self.relaxation == "overrelax"):
            _warn_internal("ExactBackend", "relaxation")
        if self.adjacency_spring < 0:
            raise ValueError(f"adjacency_spring must be >= 0, got {self.adjacency_spring}")
        if self.intra_group_spring is not None and self.intra_group_spring < 0:
            raise ValueError(f"intra_group_spring must be >= 0, got {self.intra_group_spring}")
        if self.boundary is not None and not isinstance(self.boundary, AdhesiveBoundary):
            raise TypeError(
                "ExactBackend.boundary must be AdhesiveBoundary or None; "
                "ElasticBoundary is only supported by RasterBackend"
            )

    def build_field(
        self,
        positions: np.ndarray,
        outer,
        *,
        weights: np.ndarray | None,
        adj_pairs: list[tuple[int, int]] | None,
        intra_adj_pairs: list[tuple[int, int]] | None = None,
        boundary_mask: np.ndarray | None,
        adhesion_boundary=None,
    ) -> ExactField:
        from .fields import ExactField

        adhesion_strength = self.boundary.strength if self.boundary is not None else 0.0
        return ExactField(
            positions,
            outer,
            adj_pairs=adj_pairs,
            intra_adj_pairs=intra_adj_pairs,
            boundary_mask=boundary_mask,
            adhesion_boundary=adhesion_boundary,
            adhesion_strength=adhesion_strength,
            weights=weights,
        )

    def relax_step(self, field: ExactField, factor: float, iteration: int = 0) -> None:
        field.relax(
            relaxation_factor=factor,
            topology_weight=self.adjacency_spring,
            intra_topology_weight=self.intra_group_spring or 0.0,
        )


@dataclass
class RasterBackend:
    """Lloyd relaxation backend with weights, geodesic distances and an elastic boundary (the default).

    With ``distance_mode="euclidean"`` the areas and centroids of the cells are measured exactly on the cell polygons;
    ``"geodesic"`` labels a grid of land pixels.

    With ``weights`` (and ``distance_mode="euclidean"``), the cells are power
    cells: a point belongs to the generator that minimizes
    ``|x - p_i|^2 - λᵢ``.  The per-generator offsets ``λᵢ`` are adapted
    during relaxation so that cell areas follow the weights, and the final
    cells are exact power-diagram polygons (convex before clipping to the
    boundary, with straight shared edges) whose offsets are solved on the
    exact cell areas until every cell is within
    ``VoronoiOptions.area_error_tol`` of its weight-proportional share of the
    (possibly deformed) boundary area.

    Parameters
    ----------
    resolution : int
        Grid resolution applied to the longest bounding-box dimension; the
        shorter dimension is scaled proportionally.  200-400 is a good
        starting point.  Used with ``distance_mode="geodesic"`` and with an
        elastic boundary.
    relaxation : float, str, RelaxationSchedule, or callable
        Internal tuning setting (a non-default value is deprecated).  Relaxation factor schedule (see
        :class:`ExactBackend`).  Default ``"lloyd"``: each step moves a generator to the centroid of its cell.
    adjacency_spring : float
        Spring force strength for input-adjacent centroids (see
        :class:`ExactBackend`).  With ``premorph`` the starting layout already keeps adjacent regions
        together and the spring has little effect.
    intra_group_spring : float or None
        Spring force strength applied to centroids that belong to the **same
        group** (as specified via ``group_by`` in
        :func:`~carto_flow.voronoi_cartogram.create_voronoi_cartogram`).
        When set, ``adjacency_spring`` applies only to *cross-group* adjacent
        pairs and ``intra_group_spring`` applies only to *same-group* adjacent
        pairs.  Use a higher value than ``adjacency_spring`` (e.g.
        ``adjacency_spring=0.1, intra_group_spring=0.5``) to keep districts
        within the same state/region spatially cohesive.  ``None`` (default)
        disables the intra-group spring; ``adjacency_spring`` then applies to
        all adjacent pairs regardless of group membership.
    boundary : ElasticBoundary or None
        Boundary behavior.  ``None`` = rigid hard-clip (default).

        * :class:`ElasticBoundary` — deform the outer boundary each iteration
          via an FFT velocity field.
        * :class:`AdhesiveBoundary` (deprecated) — snap boundary centroids toward the outer
          boundary after each step.
    distance_mode : {"euclidean", "geodesic"}
        Pixel-to-centroid distance algorithm.

        ``"euclidean"``
            Straight-line distance, with exact cells (default).  Compatible with
            ``area_equalizer_rate > 0``.
        ``"geodesic"``
            Multi-source BFS; wavefront cannot cross inactive (water) pixels,
            eliminating cross-bay assignments.  ``area_equalizer_rate`` is
            ignored in this mode.  Weights are not supported in
            geodesic mode: they are ignored with a warning, cell areas do
            not follow them, and the run is reported as not converged when
            the mean area error exceeds ``VoronoiOptions.area_error_tol``.
    area_equalizer_rate : float
        Internal tuning setting (a non-default value is deprecated).  Learning rate for the power-diagram offsets ``λᵢ``
        (``distance_mode="euclidean"`` only).  Each iteration the offsets
        are moved in proportion to each cell's area deficit.  Without
        ``weights`` the update is leaky and drives the cells toward equal
        area.  With ``weights`` it drives them toward weight-proportional
        areas: the offsets accumulate the deficit and leak only while the
        generators are still far from their cell centroids, so the areas
        converge once the generators settle.  With weights, rates above
        about ``0.25`` can make the offsets oscillate.  ``0`` disables the
        update (with weights, the final exact solve then starts from zero
        offsets).  Default ``0.1``.  Ignored when
        ``distance_mode="geodesic"``.
    weight_ramp_iters : int
        Internal tuning setting (a non-default value is deprecated).  Number of iterations over which the target areas used during
        relaxation are ramped linearly from equal to weight-proportional.
        Avoids starving small cells early on when weight ratios are large
        (e.g. US state populations).  The final cells always use the full
        weights.  ``0`` = no ramp.  Default ``10``.
    output_resolution : int or None
        Internal tuning setting (a non-default value is deprecated).  Upsampled grid resolution used only for final cell extraction when
        ``distance_mode="geodesic"``; euclidean cells are exact polygons.  ``None`` = 4x
        ``resolution``.
    cell_smoothing_px : float
        Internal tuning setting (a non-default value is deprecated).  Tolerance for smoothing pixel staircases on extracted cells, in
        final-grid pixels (the extraction grid is ``output_resolution`` or
        4x ``resolution``). Used with ``distance_mode="geodesic"``. For
        cartographic generalisation in map units, apply
        :func:`carto_flow.geo_utils.simplify_coverage` to the result
        instead. ``0`` disables smoothing. Default ``3.0``.
    generator_anchor : float or None
        Pull of each generator toward its starting position, in ``[0, 1]``.
        Each relaxation step moves a generator toward
        ``(1 - a) * cell_centroid + a * start``, so the generators settle
        between the centroids of their cells and where they started (with an
        elastic boundary, the starting positions move with the boundary
        flow).  ``0`` is plain Lloyd relaxation, which makes cells compact
        but can move regions far from their starting arrangement: a large
        cell whose region is concave or reaches into a narrow part of the
        outline (Texas on a population cartogram) cannot cover it with a
        convex cell, and a neighbor whose generator slides into that part
        takes it over.  Values above ``0`` keep regions near their starting
        locations at the cost of less compact cells; cell areas are
        unaffected.  Useful when the starting positions are already a good
        layout, as with ``premorph`` in
        :func:`~carto_flow.voronoi_cartogram.create_voronoi_cartogram`; on a
        fixed original outline, where cells have to move to reach their
        areas, it does not keep regions closer to their original locations.
        ``None`` (default): ``0.25`` with ``premorph``, else ``0``.

    Examples
    --------
    >>> from carto_flow.voronoi_cartogram import create_voronoi_cartogram, RasterBackend
    >>> result = create_voronoi_cartogram(gdf, backend=RasterBackend(resolution=300))
    >>> result = create_voronoi_cartogram(
    ...     gdf, backend=RasterBackend(resolution=300, distance_mode="geodesic")
    ... )
    >>> result = create_voronoi_cartogram(
    ...     gdf, backend=RasterBackend(resolution=300, boundary=ElasticBoundary())
    ... )

    Pure FFT-flow mode (no Lloyd relaxation):

    >>> result = create_voronoi_cartogram(
    ...     gdf,
    ...     backend=RasterBackend(
    ...         resolution=300,
    ...         boundary=ElasticBoundary(strength=0.5),
    ...         distance_mode="geodesic",
    ...     ),
    ... )
    """

    resolution: int = 300
    relaxation: float | str | RelaxationSchedule | Callable[[int], float] = "lloyd"
    adjacency_spring: float = 0.0
    intra_group_spring: float | None = None
    boundary: AdhesiveBoundary | ElasticBoundary | None = None
    distance_mode: Literal["euclidean", "geodesic"] = "euclidean"
    area_equalizer_rate: float = 0.1
    weight_ramp_iters: int = 10
    output_resolution: int | None = None
    cell_smoothing_px: float = 3.0
    generator_anchor: float | None = None

    def __post_init__(self) -> None:
        if self.resolution < 10:
            raise ValueError(f"resolution must be >= 10, got {self.resolution}")
        if self.output_resolution is not None and self.output_resolution < 10:
            raise ValueError(f"output_resolution must be >= 10, got {self.output_resolution}")
        if self.cell_smoothing_px < 0:
            raise ValueError(f"cell_smoothing_px must be >= 0, got {self.cell_smoothing_px}")
        _resolve_relaxation(self.relaxation)  # validate early
        if self.adjacency_spring < 0:
            raise ValueError(f"adjacency_spring must be >= 0, got {self.adjacency_spring}")
        if self.intra_group_spring is not None and self.intra_group_spring < 0:
            raise ValueError(f"intra_group_spring must be >= 0, got {self.intra_group_spring}")
        if self.boundary is not None and not isinstance(self.boundary, (AdhesiveBoundary, ElasticBoundary)):
            raise TypeError("RasterBackend.boundary must be AdhesiveBoundary, ElasticBoundary, or None")
        if self.distance_mode not in ("euclidean", "geodesic"):
            raise ValueError(f"distance_mode must be 'euclidean' or 'geodesic', got {self.distance_mode!r}")

        if self.area_equalizer_rate < 0:
            raise ValueError(f"area_equalizer_rate must be >= 0, got {self.area_equalizer_rate}")
        if self.generator_anchor is not None and not (0.0 <= self.generator_anchor <= 1.0):
            raise ValueError(f"generator_anchor must be in [0, 1], got {self.generator_anchor}")
        if not (isinstance(self.relaxation, str) and self.relaxation == "lloyd"):
            _warn_internal("RasterBackend", "relaxation")
        if self.area_equalizer_rate != 0.1:
            _warn_internal("RasterBackend", "area_equalizer_rate")
        if self.weight_ramp_iters != 10:
            _warn_internal("RasterBackend", "weight_ramp_iters")
        if self.output_resolution is not None:
            _warn_internal("RasterBackend", "output_resolution")
        if self.cell_smoothing_px != 3.0:
            _warn_internal("RasterBackend", "cell_smoothing_px")

    def build_field(
        self,
        positions: np.ndarray,
        outer,
        *,
        weights: np.ndarray | None,
        adj_pairs: list[tuple[int, int]] | None,
        intra_adj_pairs: list[tuple[int, int]] | None = None,
        boundary_mask: np.ndarray | None,
        adhesion_boundary=None,
        debug: bool = False,
        area_tol: float = 0.01,
        geometries=None,
        generator_anchor: float | None = None,
    ) -> RasterField:
        from .fields import RasterField

        adhesion_strength = (
            self.boundary.strength
            if isinstance(self.boundary, AdhesiveBoundary)
            else (self.boundary.adhesion_strength if isinstance(self.boundary, ElasticBoundary) else 0.0)
        )
        elasticity = self.boundary.strength if isinstance(self.boundary, ElasticBoundary) else 0.0
        step_scale = self.boundary.step_scale if isinstance(self.boundary, ElasticBoundary) else 1.0
        density_smooth = self.boundary.density_smooth if isinstance(self.boundary, ElasticBoundary) else None
        min_boundary_points = self.boundary.min_boundary_points if isinstance(self.boundary, ElasticBoundary) else None

        return RasterField(
            positions,
            outer,
            resolution=self.resolution,
            final_resolution=self.output_resolution,
            boundary_elasticity=elasticity,
            boundary_step_scale=step_scale,
            density_smooth=density_smooth,
            min_boundary_points=min_boundary_points,
            labeling=self.distance_mode,
            area_eq_weight=self.area_equalizer_rate,
            weight_ramp_iters=self.weight_ramp_iters,
            debug_geodesic=debug,
            cell_smoothing_px=self.cell_smoothing_px,
            adj_pairs=adj_pairs,
            intra_adj_pairs=intra_adj_pairs,
            boundary_mask=boundary_mask,
            adhesion_boundary=adhesion_boundary,
            adhesion_strength=adhesion_strength,
            weights=weights,
            area_tol=area_tol,
            geometries=geometries,
            generator_anchor=generator_anchor if generator_anchor is not None else (self.generator_anchor or 0.0),
        )

    def relax_step(self, field: RasterField, factor: float, iteration: int = 0) -> None:
        field.relax(
            relaxation_factor=factor,
            topology_weight=self.adjacency_spring,
            intra_topology_weight=self.intra_group_spring or 0.0,
            area_eq_weight=self.area_equalizer_rate,
            iteration=iteration,
        )
