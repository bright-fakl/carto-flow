"""Run-control options for Voronoi cartogram generation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

__all__ = ["TopologyRepair", "VoronoiOptions"]


@dataclass(kw_only=True)
class TopologyRepair:
    """Settings of the topology repair, which runs once, after the points have settled.

    The repair exchanges cells between regions; the cells themselves stay as they are, so it does not apply to
    weighted cartograms.  Four stages run in this order:

    1. **group_contiguity** — each group (``group_by`` of
       :func:`~carto_flow.voronoi_cartogram.api.create_voronoi_cartogram`) is joined into one connected region, or
       into no more pieces than its input geometries have, where the stage finds a way to.
    2. **compactness** — the region of each group gets a more compact shape.
    3. **adjacency** — input-adjacent regions get adjacent cells.
    4. **orientation** — among adjacent cells, the direction from one to the other follows the direction between the
       input centroids.

    Stages 2 to 4 exchange cells only where no group ends up in more pieces, or with more cells outside its largest
    piece.

    Parameters
    ----------
    max_passes : int
        Maximum passes of stages 2 to 4.  Default ``20``.
    group_contiguity : bool
        Enable stage 1.  Default ``True``.
    compactness : bool or None
        Enable stage 2.  ``None`` (default): only with ``group_by``.
    adjacency : bool or None
        Enable stage 3.  ``None`` (default): only without ``group_by``.
    orientation : bool
        Enable stage 4.  Default ``True``.
    """

    max_passes: int = 20
    group_contiguity: bool = True
    compactness: bool | None = None
    adjacency: bool | None = None
    orientation: bool = True

    def __new__(cls, *args: Any, **kwargs: Any) -> TopologyRepair:
        if args or "every" in kwargs:
            raise TypeError(
                "TopologyRepair no longer takes every (removed in carto-flow 3.0.0): the repair runs once, after the "
                "points have settled. Pass the other settings by name."
            )
        return super().__new__(cls)

    def __post_init__(self) -> None:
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
        Print what the topology repair did.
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
    fix_topology : bool, TopologyRepair or None
        Topology repair after the points have settled: cells are exchanged between regions.

        * ``None`` *(default)* — on with ``group_by`` and without ``weights``, else off.
        * ``True`` — on.  With ``group_by`` it keeps each group in one region, then aligns the directions between
          neighbors; without it, it restores input neighbors and aligns directions.
        * ``False`` — off.
        * :class:`TopologyRepair` — on, with the stages given.

        The repair does not take the sizes of the cells into account, so ``True`` and :class:`TopologyRepair` raise a
        ``ValueError`` with ``weights``.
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
        only to adjacent pairs of different groups and ``intra_group_spring`` only to pairs within a group.  ``None``
        (default): ``0.5`` with ``group_by`` and ``weights``, which makes split groups less likely; otherwise
        ``adjacency_spring`` applies to all adjacent pairs.  ``0`` = no pull within a group.  Not supported on the
        sphere.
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
    >>> # Topology repair, input neighbors only
    >>> from carto_flow.voronoi_cartogram import TopologyRepair
    >>> result = create_voronoi_cartogram(
    ...     gdf,
    ...     options=VoronoiOptions(fix_topology=TopologyRepair(adjacency=True, orientation=False)),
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
    fix_topology: bool | TopologyRepair | None = None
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
        if not (self.fix_topology is None or isinstance(self.fix_topology, (bool, np.bool_, TopologyRepair))):
            raise TypeError(
                "fix_topology must be True, False, None or a TopologyRepair, got "
                f"{self.fix_topology!r}. It takes no number of iterations any more (removed in carto-flow 3.0.0): the "
                "repair runs once, after the points have settled."
            )
        if self.generator_anchor is not None and not 0.0 <= self.generator_anchor <= 1.0:
            raise ValueError(f"generator_anchor must be in [0, 1], got {self.generator_anchor}")
        if self.adjacency_spring < 0:
            raise ValueError(f"adjacency_spring must be >= 0, got {self.adjacency_spring}")
        if self.intra_group_spring is not None and self.intra_group_spring < 0:
            raise ValueError(f"intra_group_spring must be >= 0, got {self.intra_group_spring}")
        if self.grid_resolution < 10:
            raise ValueError(f"grid_resolution must be >= 10, got {self.grid_resolution}")

    def copy_with(self, **kwargs: Any) -> VoronoiOptions:
        """Return a new VoronoiOptions with specified fields overridden."""
        valid = set(self.__dataclass_fields__)
        invalid = set(kwargs) - valid
        if invalid:
            raise ValueError(f"Invalid field(s): {invalid}. Valid: {valid}")
        return replace(self, **kwargs)
