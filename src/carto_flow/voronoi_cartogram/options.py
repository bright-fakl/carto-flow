"""Run-control options for Voronoi cartogram generation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

__all__ = ["TopologyRepair", "VoronoiOptions"]


@dataclass
class TopologyRepair:
    """Settings for the periodic topology permutation pipeline.

    The pipeline permutes which geometry each generator represents (without
    moving generators); the next Lloyd step absorbs each swap.  Three stages
    can be enabled independently:

    1. **group_contiguity** — ensure each group's generators occupy adjacent
       Voronoi cells (requires ``group_by`` in
       :func:`~carto_flow.voronoi_cartogram.api.create_voronoi_cartogram`).
    2. **adjacency** — permute slots so that input-adjacent geometry pairs have
       adjacent Voronoi cells.
    3. **orientation** — among already-adjacent pairs, align the relative
       direction between cell centroids with the direction between input
       centroids.

    Parameters
    ----------
    every : int
        Run the pipeline every *N* iterations.
    max_passes : int
        Maximum repair passes per active stage per call.  Kept small (default
        3) to avoid slowing down each iteration; the loop over all iterations
        compensates.
    group_contiguity : bool
        Enable stage 1.  Default ``True``.
    adjacency : bool
        Enable stage 2.  Default ``True``.
    orientation : bool
        Enable stage 3.  Default ``True``.
    """

    every: int = 5
    max_passes: int = 3
    group_contiguity: bool = True
    adjacency: bool = True
    orientation: bool = True

    def __post_init__(self) -> None:
        if self.every < 1:
            raise ValueError(f"TopologyRepair.every must be >= 1, got {self.every}")
        if self.max_passes < 1:
            raise ValueError(f"TopologyRepair.max_passes must be >= 1, got {self.max_passes}")


@dataclass
class VoronoiOptions:
    """Run-control options for Voronoi cartogram generation.

    What the cartogram shows (cell areas, outline, coordinates) is set by the arguments of
    :func:`~carto_flow.voronoi_cartogram.create_voronoi_cartogram`. These options control iteration count, stopping
    criteria, area accuracy, output recording, topology repair, the pulls on the generators and the grid of an elastic
    outline.

    Parameters
    ----------
    n_iter : int or None
        Maximum number of Lloyd iterations.  ``None`` (default) = 2000 on
        flat maps, 30 on the sphere.  ``metrics["stop_reason"]`` is
        ``"step_limit"`` for a run that reaches the limit; on flat maps that
        run is not converged and warns.  On the sphere it is converged unless
        ``tol`` was given or the areas are missed.
        ``0`` moves no points.
    tol : float or None
        ``None`` (default): on flat maps the run stops by itself.  It has
        *settled* when the largest step of an iteration stays below 1 % of
        the square root of the mean cell area for 10 iterations
        (``stop_reason="settled"``, converged), and has *stalled* when the
        steps have stopped getting smaller for 300 iterations
        (``stop_reason="stalled"``, not converged, with a warning).
        A number replaces both rules: the run stops as soon as the largest
        step of one iteration, in CRS units, falls below it
        (``stop_reason="tol"``).  ``0`` runs ``n_iter`` iterations.
    simplify_tol : float or None
        Simplification tolerance for the outer boundary polygon before
        clipping.  Reduces per-iteration cost for complex coastlines.
        ``None`` = no simplification.
    record_history : bool or int
        ``False`` — no history (default).  ``True`` — record a snapshot at
        every iteration.  ``int N`` — record a snapshot every *N* iterations.
        Snapshots are accessible via ``VoronoiCartogram.history``.
    record_cells : bool
        Include clipped Voronoi cell polygons in each snapshot.  Polygon
        construction is expensive; disable when only centroid positions are
        needed.  Ignored when ``record_history=False``.
    show_progress : bool
        Print the largest step of each iteration.
    debug : bool
        Print the details of each topology repair.
    prescale_components : bool
        If ``True``, detect connected-component groups (sets of geometries that
        touch or share a boundary) and uniformly scale each group to its target
        total area before running relaxation; a group that grows stops before it
        overlaps another one.  Important when disconnected
        components (e.g. Alaska, Hawaii) start at very different sizes relative
        to their weights.  With ``premorph``, the flow-cartogram morph pre-scales its
        components too, unless the ``MorphOptions`` given as ``premorph`` sets
        ``component_scaling`` itself. After a ``premorph`` with ``component_scaling="flow"`` the components already have
        their sizes and are not scaled again.
    fix_topology : int, TopologyRepair, or None
        Periodic topology permutation pipeline.  With ``weights`` it makes the run much slower and can
        move generators away from their weighted positions, so it suits unweighted runs.

        * ``None`` *(default)* — disabled.
        * **int** *N* — enable all three stages, run every *N* iterations with
          ``max_passes=3``.
        * :class:`TopologyRepair` — full control over cadence, passes, and
          which stages are active.
    area_error_tol : float
        Area accuracy of the cells, as a relative error (``0.01`` = 1 %).
        With ``area_control=True`` the offsets of the power cells are solved
        until every cell area is within this relative error of its target:
        equal areas, or shares of the ``weights``.  The result reports
        ``metrics["converged"] = False`` and a ``RuntimeWarning`` states the
        mean and maximum errors when the mean absolute relative area error of
        the output cells exceeds this value.  Default ``0.01``.
    generator_anchor : float or None
        Pull of each generator toward its starting position, in ``[0, 1]``.
        Each relaxation step moves a generator toward
        ``(1 - a) * cell_centroid + a * start``, so the generators settle
        between the centroids of their cells and where they started (with an
        elastic outline, the starting positions move with the outline
        flow).  ``0`` is plain Lloyd relaxation, which makes cells compact
        but can move regions far from their starting arrangement: a large
        cell whose region is concave or reaches into a narrow part of the
        outline (Texas on a population cartogram) cannot cover it with a
        convex cell, and a neighbor whose generator slides into that part
        takes it over.  Values above ``0`` keep regions near their starting
        locations at the cost of less compact cells; cell areas are
        unaffected.  Useful when the starting positions are already a good
        layout, as with ``premorph``; on a fixed original outline, where cells
        have to move to reach their areas, it does not keep regions closer to
        their original locations.  ``None`` (default): ``0.25`` with
        ``premorph`` and ``area_control=True``, else ``0``.  Plain cells
        (``area_control=False``) are spaced evenly by the relaxation alone,
        which an anchor stops short, leaving cells of uneven sizes.
    adjacency_spring : float
        Strength of a spring that pulls the generators of input-adjacent regions together in each step.  ``0``
        (default) = none.  Values of 0.1-0.3 gently keep neighbors from drifting apart; with ``premorph`` the starting
        layout already keeps them together and the spring has little effect.  Not supported on the sphere.
    intra_group_spring : float or None
        Spring strength for adjacent regions of the **same group** (``group_by`` of
        :func:`~carto_flow.voronoi_cartogram.create_voronoi_cartogram`).  When set, ``adjacency_spring`` applies
        only to adjacent pairs of different groups and ``intra_group_spring`` only to pairs within a group, for
        example ``adjacency_spring=0.1, intra_group_spring=0.5`` to keep the districts of a state together.  ``None``
        (default): ``adjacency_spring`` applies to all adjacent pairs.  Not supported on the sphere.
    grid_resolution : int
        Cells along the longer side of the grid on which the velocity field of an elastic outline is computed
        (``elasticity > 0``); no effect on a rigid outline.  200-400 is a good range.  Default ``300``.

    Examples
    --------
    >>> from carto_flow.voronoi_cartogram import create_voronoi_cartogram, VoronoiOptions
    >>> result = create_voronoi_cartogram(gdf, options=VoronoiOptions(n_iter=50))
    >>> # Record history every 5 iterations
    >>> result = create_voronoi_cartogram(
    ...     gdf,
    ...     options=VoronoiOptions(record_history=5),
    ... )
    >>> # Topology repair every 10 iterations, adjacency stage only
    >>> from carto_flow.voronoi_cartogram import TopologyRepair
    >>> result = create_voronoi_cartogram(
    ...     gdf,
    ...     options=VoronoiOptions(
    ...         fix_topology=TopologyRepair(every=10, group_contiguity=False, orientation=False)
    ...     ),
    ... )
    """

    n_iter: int | None = None
    tol: float | None = None
    simplify_tol: float | None = None
    record_history: bool | int = False
    record_cells: bool = False
    show_progress: bool = False
    debug: bool = False
    prescale_components: bool = False
    fix_topology: int | TopologyRepair | None = None
    area_error_tol: float = 0.01
    generator_anchor: float | None = None
    adjacency_spring: float = 0.0
    intra_group_spring: float | None = None
    grid_resolution: int = 300

    def __new__(cls, *args: Any, **kwargs: Any) -> VoronoiOptions:
        if "adj_min_shared_length" in kwargs:
            raise TypeError(
                "VoronoiOptions no longer takes adj_min_shared_length (removed in carto-flow 3.0.0); remove the "
                "argument. analyze_topology() and repair_topology() take it for their own reports."
            )
        return super().__new__(cls)

    def __post_init__(self) -> None:
        if self.n_iter is not None and self.n_iter < 0:
            raise ValueError(f"n_iter must be >= 0, got {self.n_iter}")
        if not self.area_error_tol > 0:
            raise ValueError(f"area_error_tol must be > 0, got {self.area_error_tol}")
        if (
            isinstance(self.record_history, int)
            and not isinstance(self.record_history, bool)
            and self.record_history < 1
        ):
            raise ValueError(f"record_history as int must be >= 1, got {self.record_history}")
        if isinstance(self.fix_topology, int) and not isinstance(self.fix_topology, bool) and self.fix_topology < 1:
            raise ValueError(f"fix_topology as int must be >= 1, got {self.fix_topology}")
        if self.generator_anchor is not None and not 0.0 <= self.generator_anchor <= 1.0:
            raise ValueError(f"generator_anchor must be in [0, 1], got {self.generator_anchor}")
        if self.adjacency_spring < 0:
            raise ValueError(f"adjacency_spring must be >= 0, got {self.adjacency_spring}")
        if self.intra_group_spring is not None and self.intra_group_spring < 0:
            raise ValueError(f"intra_group_spring must be >= 0, got {self.intra_group_spring}")
        if self.grid_resolution < 10:
            raise ValueError(f"grid_resolution must be >= 10, got {self.grid_resolution}")

    def _topology_repair(self) -> TopologyRepair | None:
        """Return a resolved TopologyRepair, or None if disabled."""
        if self.fix_topology is None or self.fix_topology is False:
            return None
        if isinstance(self.fix_topology, TopologyRepair):
            return self.fix_topology
        return TopologyRepair(every=int(self.fix_topology))

    def copy_with(self, **kwargs: Any) -> VoronoiOptions:
        """Return a new VoronoiOptions with specified fields overridden."""
        valid = set(self.__dataclass_fields__)
        invalid = set(kwargs) - valid
        if invalid:
            raise ValueError(f"Invalid field(s): {invalid}. Valid: {valid}")
        return replace(self, **kwargs)
