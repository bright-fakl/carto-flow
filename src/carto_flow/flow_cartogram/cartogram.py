"""
Cartogram result class with rich interface.

A cartogram is the result of morphing geometries to make their areas
proportional to data values. This module provides the Cartogram class
which contains morphed geometries, convergence metrics, and methods
for visualization, export, and serialization.

Classes
-------
Cartogram
    A cartogram with morphed geometries, metadata, and convenience methods.

Examples
--------
>>> from carto_flow import create_flow_cartogram
>>>
>>> cartogram = create_flow_cartogram(gdf, 'population')
>>> print(f"Status: {cartogram.status}")
Status: converged
>>> print(f"Mean error: {cartogram.get_errors().mean_error_pct:.1f}%")
Mean error: ...%
>>> _ = cartogram.plot()
>>> gdf_result = cartogram.to_geodataframe()
"""

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional, cast

import numpy as np
import shapely

from .._plot_params import deprecated_params
from ..geo_utils.landmark_sets import is_transient, set_slices
from ..geo_utils.plane import RADIUS, from_plane, lonlat_to_plane, to_plane
from ..geo_utils.reprojection import to_input
from ..geo_utils.validity import invalid_indices, repair_polygons

if TYPE_CHECKING:
    from pathlib import Path

    import geopandas as gpd
    import pyproj

    from ..geo_utils.projection import Resolution
    from .errors import MorphErrors
    from .grid import Grid
    from .history import CartogramInternalsSnapshot, CartogramSnapshot, ConvergenceHistory, ErrorRecord, History
    from .options import MorphOptions, MorphStatus
    from .plot_results import CartogramPlotResult
    from .timings import Benchmark
    from .validity import VertexLineage

__all__ = ["Cartogram"]

# Distance in meters of a drawn edge from the shortest path on the sphere that it stands for, in plots and animations.
DRAWING_TOLERANCE = 5000.0
# Share of its area by which an exported region may differ from the computed one without a warning.
_AREA_WARNING = 0.01


def _repaired(geometry: Any) -> Any:
    """The geometries with the invalid ones made valid."""
    if geometry is None:
        return None
    invalid = invalid_indices(geometry)
    return repair_polygons(geometry, invalid) if len(invalid) else geometry


def _exported_areas(geometries: np.ndarray) -> np.ndarray:
    """Area in steradians of polygons in longitude and latitude, with straight edges in these coordinates."""
    dense = shapely.segmentize(geometries, 0.5)
    plane = shapely.transform(dense, lonlat_to_plane)
    invalid = ~shapely.is_valid(plane)
    plane[invalid] = shapely.make_valid(plane[invalid])
    return shapely.area(plane) / RADIUS**2


def _ring_counts(geometries: np.ndarray) -> np.ndarray:
    """Number of rings (exteriors and holes of all parts) of every geometry."""
    _, index = shapely.get_rings(geometries, return_index=True)
    return np.bincount(index, minlength=len(geometries))


@dataclass
class Cartogram:
    """
    A cartogram with morphed geometries and metadata.

    This class represents the result of a cartogram morphing operation,
    containing the morphed geometries, convergence status, error metrics,
    and methods for visualization, export, and serialization.

    Attributes
    ----------
    snapshots : History
        Collection of CartogramSnapshot objects capturing algorithm state
        at saved iterations. ``best`` is the snapshot of the returned state and ``last`` the last stored one.
    status : MorphStatus
        Computation status (ORIGINAL, CONVERGED, STALLED, COMPLETED, FAILED).
    niterations : int
        Number of iterations run (the final iterate).
    duration : float
        Computation time in seconds.
    options : MorphOptions, optional
        Options used for this computation.
    grid : Grid, optional
        Grid used for computation.
    target_density : float, optional
        Target equilibrium density.
    internals : History, optional
        Internal computation data (if save_internals=True).
    invalid_regions : tuple of int
        Indices of the regions whose returned geometry is not a valid polygon (a self-intersecting
        boundary). ``get_geometry`` and ``to_geodataframe`` return the computed geometries, which keep
        the vertices of the input (with ``validity="repair-crossings"`` or ``"repair-quadtree"``: the vertices of the input and the
        inserted ones), unless ``repair=True``.
    n_unresolved : int
        Number of regions that ``MorphOptions.area_tol_cells`` excuses although their relative error is not below
        ``max_tol``; 0 when the tolerance is off.
    vertex_lineage : VertexLineage or None
        With ``validity="repair-crossings"`` or ``"repair-quadtree"``, the vertices that the morph inserted into the segments of the
        geometries, and with ``"repair-quadtree"`` the inserted vertices it removed again (``None`` otherwise).
        :meth:`lift_coordinates` lifts the coordinates of an earlier state to the vertices of the returned geometries,
        :meth:`lift_geometries` does the same for geometries. Landmarks, probes and ``coords`` are separate point sets
        and are not affected.
    components : np.ndarray or None
        With ``component_scaling="flow"``, the landmass of every polygon of the input, numbered from 0, in the order of
        ``shapely.get_parts`` of the input geometries (None otherwise). The polygons of the returned geometries are in
        the same order. The region of each polygon is the second array of
        ``shapely.get_parts(geometries, return_index=True)``. On the sphere the returned geometries can split a
        polygon or drop a collapsed one.
    landmark_area_scaling : np.ndarray or None
        Property. With landmarks, the area scaling of the flow along the path of every landmark vertex (the
        exponential of the integral of the divergence of the velocity field along the path) for the returned
        state: a value above 1 means the neighborhood of the landmark was expanded, below 1 compressed. For point
        landmarks there is one value per landmark. Every snapshot has its own (``CartogramSnapshot.landmark_area_scaling``);
        ``get_landmarks(uniform=True)`` uses them.

    Examples
    --------
    >>> cartogram = create_flow_cartogram(gdf, 'population')
    >>> print(f"Status: {cartogram.status}")
    Status: converged
    >>> print(f"Mean error: {cartogram.get_errors().mean_error_pct:.1f}%")
    Mean error: ...%
    >>> _ = cartogram.plot()
    >>> gdf_result = cartogram.to_geodataframe()
    """

    # Core results
    snapshots: "History[CartogramSnapshot]"
    convergence: Optional["ConvergenceHistory"] = None
    status: "MorphStatus" = None  # type: ignore[assignment]
    # Computation metadata
    niterations: int = 0
    duration: float = 0.0
    options: Optional["MorphOptions"] = None
    grid: Optional["Grid"] = None
    target_density: float | None = None
    internals: Optional["History[CartogramInternalsSnapshot]"] = None
    benchmark: Optional["Benchmark"] = None
    invalid_regions: tuple[int, ...] = ()
    n_unresolved: int = 0
    vertex_lineage: Optional["VertexLineage"] = None
    components: np.ndarray | None = None
    _resolution: "Resolution | None" = field(default=None, repr=False)

    # Source references for GeoDataFrame reconstruction (not shown in repr)
    _source_gdf: Any | None = field(default=None, repr=False)
    _source_landmarks: Any | None = field(default=None, repr=False)  # dict of named GeoDataFrames
    _value_column: str | None = field(default=None, repr=False)
    # Cached for get_landmarks(uniform=True): the region of every landmark, and the distance distributions of the regions
    _source_coords: Any | None = field(default=None, repr=False)
    _probe_region: Any | None = field(default=None, repr=False)
    _owners: dict = field(default_factory=dict, repr=False)
    _distance_distributions: Any | None = field(default=None, repr=False)
    # the state at the start of the run (see :mod:`._state`), and the drawing points of exports by tolerance
    _start: Any | None = field(default=None, repr=False)
    _pieces: dict = field(default_factory=dict, repr=False)

    # ========================================================================
    # Convenience Access
    # ========================================================================

    @property
    def landmark_area_scaling(self) -> Any:
        """Area scaling of the flow along the path of every landmark vertex, per set, for the returned state.

        None without landmarks and with ``projection="sphere"``. One array for a cartogram of ``morph_geometries``.
        """
        snapshot = self.best
        if snapshot is None or snapshot.landmark_area_scaling is None:
            return None
        if self._source_landmarks is None:
            return snapshot.landmark_area_scaling
        return {name: snapshot.landmark_area_scaling[rows] for name, rows in self._vertex_slices().items()}

    def _vertex_slices(self) -> dict[str, slice]:
        """The vertices of every landmark set in the arrays that have one value per landmark vertex."""
        import shapely

        slices, start = {}, 0
        for name, frame in self._source_landmarks.items():  # type: ignore[union-attr]
            stop = start + int(shapely.get_num_coordinates(np.asarray(frame.geometry.values, dtype=object)).sum())
            slices[name], start = slice(start, stop), stop
        return slices

    @property
    def best(self) -> Optional["CartogramSnapshot"]:
        """Snapshot of the returned state, or None if no snapshots exist.

        This is the iterate with the lowest convergence score
        ``max(mean_error / mean_tol, max_error / max_tol)``, at ``best_iteration``.
        It is the same snapshot as :attr:`last` when the run converged.
        """
        return self.snapshots.best() if self.snapshots else None

    @property
    def last(self) -> Optional["CartogramSnapshot"]:
        """Last stored snapshot (the final iterate), or None if no snapshots exist."""
        return self.snapshots.last() if self.snapshots else None

    @property
    def best_iteration(self) -> int | None:
        """Iteration of :attr:`best`, or None if no snapshots exist."""
        best = self.best
        return best.iteration if best is not None else None

    def lift_coordinates(self, coords: Any, state: int | None = None) -> np.ndarray:
        """Lift the vertex coordinates of an earlier state to the vertices of the returned geometries.

        With ``validity="repair-crossings"`` or ``"repair-quadtree"`` the morph inserts vertices into segments, so the returned
        geometries have more vertices than the input, and a snapshot recorded in the middle of a run
        (``snapshot_every``) keeps the vertices it had when it was recorded. This method gives the coordinates of such
        a state at the vertices of the returned geometries: every vertex that was inserted later lies between the two
        older vertices of the same ring that it split, so the lifted shape is the same polyline as the original. With
        ``"repair-quadtree"`` the vertices that were removed later are dropped from the lifted state. The returned best
        iterate is the end of the lineage: a snapshot recorded after it is not a state of the lineage and cannot be
        lifted.

        Parameters
        ----------
        coords : array-like of shape (n, 2)
            Coordinates in the order of ``shapely.get_coordinates`` of the geometries of the input of this morph or
            of one of its snapshots. The number of rows must be that of such a state.
        state : int, optional
            Number of insertion and removal rounds that the state has seen (0 for the input). Only needed when the
            number of rows is shared by two states of the run, which removals can cause.

        Returns
        -------
        np.ndarray
            Coordinates of shape (n_final, 2), n_final being the number of vertices of the returned geometries
            (``len(shapely.get_coordinates(self.best.geometry))`` for geometries without a repair).

        Raises
        ------
        ValueError
            If the number of rows is not that of a state of the run, or is that of several states and ``state`` is not
            given.

        Notes
        -----
        Without ``validity="repair-crossings"`` or ``"repair-quadtree"`` no vertex is inserted and the coordinates are returned
        unchanged. A cartogram
        of a ladder level starts from the output of the level before: lift through the levels in turn.
        """
        coords = np.asarray(coords, dtype=float)
        if self.vertex_lineage is None:
            return coords
        found = self._sphere_state_of(coords)
        if found is not None:
            return shapely.get_coordinates(np.asarray(self._lifted(*found, state).geometries(), dtype=object))
        return self.vertex_lineage.lift(coords, state)

    def _sphere_state_of(self, coords: np.ndarray) -> tuple[Any, int] | None:
        """The state of a run on the sphere whose polygons in the computed coordinates have the vertices *coords*, with
        its iteration; None on the plane or without such a state.

        The polygons of a state on the sphere have vertices that close rings along a pole, which the vertex lineage
        does not count.
        """
        best = self.best
        if coords.ndim != 2 or best is None or best._state is None or not best._state.on_sphere:
            return None
        candidates = [(s._state, s.iteration) for s in self.snapshots.snapshots if s._state is not None]
        if self._start is not None:
            candidates.insert(0, (self._start, 0))
        for candidate, iteration in candidates:
            own = shapely.get_coordinates(np.asarray(candidate.geometries(), dtype=object))
            # to a millimeter: the input of the run went through its points once
            if own.shape == coords.shape and np.allclose(own, coords, rtol=0.0, atol=1e-3):
                return candidate, iteration
        return None

    def _lifted(self, source: Any, iteration: int, state: int | None = None) -> Any:
        """A state of the run with the vertex set of the returned state."""
        lineage = self.vertex_lineage
        assert lineage is not None  # noqa: S101
        coords = source.coords
        if state is None:
            state = lineage.state_at(len(coords), iteration)
        layout = self.best._state.layout  # type: ignore[union-attr]
        return source.on_layout(layout, lineage.lift(coords, state))

    def lift_geometries(self, geometries: Any, state: int | None = None) -> np.ndarray:
        """Lift geometries of an earlier state to the vertex set and ring structure of the returned geometries.

        The geometries are those of the input of this morph or of one of its snapshots, and have the number of
        geometries, parts and rings of the returned geometries. Their coordinates are lifted with
        :meth:`lift_coordinates` and put on a copy of the returned geometries, so the result has the vertices of the
        returned geometries and the shape of the given state (the same polylines, with the vertices that were inserted
        later on their segments). Lifted states of one cartogram have equal vertex sets and can be interpolated
        linearly.

        Parameters
        ----------
        geometries : array-like of shapely geometries
            The geometries of the input or of a snapshot (``snapshot.geometry``). The number of vertices must be that
            of a state of the run, as for :meth:`lift_coordinates`.
        state : int, optional
            Number of insertion and removal rounds that the state has seen (0 for the input), as for
            :meth:`lift_coordinates`. Only needed when the number of vertices is shared by two states of the run.

        Returns
        -------
        np.ndarray
            Object array of geometries with the vertices of the returned geometries (``get_geometry()`` without a
            repair).

        Raises
        ------
        ValueError
            If the number of geometries or of rings differs from the returned geometries, or the number of vertices is
            not that of a state of the run (or is that of several states and ``state`` is not given).

        Notes
        -----
        Without a vertex lineage the geometries are returned unchanged. With ``validity="repair-quadtree"`` the vertices that
        the morph removed later are dropped, and a snapshot recorded after the returned best iterate cannot be lifted
        (the lineage ends at the best iterate).
        """
        geometries = np.asarray(geometries, dtype=object)
        if self.vertex_lineage is None:
            return geometries.copy()
        found = self._sphere_state_of(shapely.get_coordinates(geometries))
        if found is not None and len(geometries) == found[0].n_regions:
            return np.asarray(self._lifted(*found, state).geometries(), dtype=object)
        final = self._computed_geometry()
        if final is None:
            raise ValueError("The cartogram has no geometry to lift to")
        final = np.asarray(final, dtype=object)
        if len(geometries) != len(final):
            raise ValueError(f"{len(geometries)} geometries given; the cartogram has {len(final)}")
        if not np.array_equal(_ring_counts(geometries), _ring_counts(final)):
            raise ValueError("The geometries do not have the parts and rings of the returned geometries")
        lifted = self.lift_coordinates(shapely.get_coordinates(geometries), state)
        return np.asarray(shapely.set_coordinates(final.copy(), lifted), dtype=object)

    def get_errors(self, iteration: int | None = None) -> Optional["MorphErrors"]:
        """Get error metrics for a specific iteration.

        Parameters
        ----------
        iteration : int, optional
            Iteration number. If None, returns latest.

        Returns
        -------
        MorphErrors or None
            Error metrics, or None if not available.
        """
        snapshot = self.best if iteration is None else self.snapshots.get_snapshot(iteration)
        return snapshot.errors if snapshot else None

    def get_convergence_errors(self, iteration: int | None = None) -> Optional["ErrorRecord"]:
        """Get scalar error metrics from convergence history.

        Unlike get_errors() which returns full MorphErrors from snapshots
        (only available at snapshot intervals), this method accesses the
        lightweight convergence history that records scalar metrics for
        every iteration.

        Parameters
        ----------
        iteration : int, optional
            Iteration number. If None, returns the last recorded iteration.

        Returns
        -------
        ErrorRecord or None
            Scalar error metrics, or None if convergence history not available.
        """
        if self.convergence is None or len(self.convergence) == 0:
            return None
        if iteration is None:
            return self.convergence[-1]
        return self.convergence.get_by_iteration(iteration)

    @property
    def projection(self) -> Any:
        """What the cartogram was computed in: ``"sphere"``, a CRS, or None for data without a coordinate system."""
        return None if self._resolution is None else self._resolution.used

    def _converted(self) -> bool:
        """Whether results are converted from the coordinates of the computation to those of the input."""
        resolution = self._resolution
        if resolution is None or resolution.input_crs is None:
            return False
        return resolution.sphere or resolution.reprojected

    def _to_input(self, geometries: Any) -> Any:
        """Geometries in the coordinates of the computation, as an array in the coordinate system of the input."""
        import geopandas as gpd

        resolution = self._resolution
        if geometries is None or resolution is None or not self._converted():
            return geometries
        if resolution.sphere:
            series = gpd.GeoSeries(from_plane(geometries, shortest=True), crs="EPSG:4326")
        else:
            series = gpd.GeoSeries(geometries, crs=resolution.crs)
        return np.asarray(resolution.backward(series).values, dtype=object)

    def _computed_frame(self, frame: Any) -> Any:
        """A GeoDataFrame or GeoSeries in the coordinates of the computation; other input is returned unchanged."""
        resolution = self._resolution
        if not hasattr(frame, "to_crs") or resolution is None or not self._converted():
            return frame
        if resolution.sphere:
            return to_plane(frame if hasattr(frame, "columns") else frame.to_frame("geometry"))
        return resolution.forward(frame)

    def _points_to_input(self, xy: np.ndarray) -> np.ndarray:
        """Coordinates (N, 2) in the coordinate system of the input."""
        import shapely

        points = self._to_input(shapely.points(xy)) if len(xy) else xy
        return shapely.get_coordinates(points) if len(xy) else xy

    def _view(self, projection: Any) -> Any:
        """The coordinate system of a plot of this cartogram; None to draw the computed coordinates."""
        from carto_flow.geo_utils.view import view_crs

        resolution = self._resolution
        if resolution is None or resolution.input_crs is None:
            return None
        return view_crs(projection, resolution.used, resolution.input_crs)

    def _view_coordinates(self, projection: Any) -> tuple[Any, Any]:
        """The coordinates of the computation (a CRS, or the plane of the sphere) and those of a plot of it.

        The second is None to draw the computed coordinates.
        """
        from carto_flow.geo_utils.view import PLANE

        view = self._view(projection)
        if view is None:
            return None, None
        resolution = self._resolution
        return (PLANE if resolution.sphere else resolution.crs), view  # type: ignore[union-attr]

    def _view_geometries(self, geometries: Any, projection: Any) -> Any:
        """Geometries in the coordinates of the computation, in the coordinates of a plot."""
        from carto_flow.geo_utils.view import view_geometries

        source, view = self._view_coordinates(projection)
        if view is None or geometries is None:
            return geometries
        return view_geometries(geometries, source, view)

    def _view_frame(self, frame: Any, projection: Any) -> Any:
        """A frame in the coordinates of the computation, in the coordinates of a plot."""
        view = self._view(projection)
        if view is None:
            return frame
        out = frame.copy()
        geometries = self._view_geometries(frame.geometry.values, projection)
        out[frame.geometry.name] = type(frame.geometry)(geometries, index=frame.index, crs=view)
        return out.set_crs(view, allow_override=True)

    def get_geometry(
        self, iteration: int | None = None, repair: bool = False, line_tolerance: float | None = None
    ) -> Any:
        """Get geometry sequence for a specific iteration.

        Parameters
        ----------
        iteration : int, optional
            Iteration number. If None, returns latest.
        repair : bool, default=False
            Make invalid (self-intersecting) regions valid (:func:`shapely.make_valid`, zero-area
            parts dropped). The repair adds vertices, so the repaired regions no longer correspond
            vertex by vertex to the input and to other cartograms of the same input, and a region
            can become a MultiPolygon. Do not repair geometries that are animated between cartograms.
        line_tolerance : float, optional
            Only for a result computed on the sphere, where an edge is the shortest path between its points and an
            edge of the returned polygons is a straight line in longitude and latitude. Adds points to the returned
            polygons where the two are more than this distance in meters apart. The points are chosen once for all
            states of the result, so that these keep equal numbers of them. None (the default) adds none: the polygons
            have the points of the computation, those of the cuts at longitude 180 and at the poles, and points along
            the shortest paths where straight edges would cross although the paths do not; the last can differ in
            number between states. A region whose outlines cross on the sphere covers the area inside them. A
            ``UserWarning`` is raised if the area of a returned region differs from the computed one by more than 1 %,
            from its edges or because its outline crosses itself.

        Returns
        -------
        array-like
            Sequence of geometries, in the coordinate system of the input.

        Raises
        ------
        ValueError
            If ``line_tolerance`` is given for a result that was not computed on the sphere, or is not positive.
        """
        snapshot = self.best if iteration is None else self.snapshots.get_snapshot(iteration)
        if line_tolerance is not None and not line_tolerance > 0:
            raise ValueError(f"line_tolerance must be positive, got {line_tolerance!r}")
        exported = (
            snapshot is not None and snapshot._state is not None and snapshot._state.on_sphere and self._converted()
        )
        if not exported:
            if line_tolerance is not None:
                raise ValueError(
                    "line_tolerance is only for a result with longitudes and latitudes computed on the sphere"
                )
            return self._to_input(self._computed_geometry(iteration, repair))
        return self._exported(snapshot, repair, line_tolerance)

    def _exported(self, snapshot: Any, repair: bool, line_tolerance: float | None) -> np.ndarray:
        """The polygons of a state on the sphere, in the coordinate system of the input."""
        import geopandas as gpd

        state = snapshot._state
        if line_tolerance is not None:
            state = self._with_drawing_points(snapshot, line_tolerance)
        geometries = state.lonlat_polygons()
        self._warn_exported_areas(state, geometries, line_tolerance)
        resolution = cast("Resolution", self._resolution)
        series = resolution.backward(gpd.GeoSeries(geometries, crs="EPSG:4326"))
        out = np.asarray(series.values, dtype=object)
        return _repaired(out) if repair else out

    def _with_drawing_points(self, snapshot: Any, tolerance: float) -> Any:
        """The state of *snapshot* with the drawing points of all states of the result.

        With a validity method, the states are first given the vertex set of the returned state.
        """
        from ._state import curve, drawing_pieces, same_vertices

        def aligned(source: Any) -> Any:
            if self.vertex_lineage is None:
                return source._state
            try:
                return self._lifted(source._state, source.iteration)
            except ValueError:  # a state recorded after the end of the lineage
                return source._state

        state = aligned(snapshot)
        key = (tolerance, len(self.snapshots.snapshots), state.layout.ring_offsets.tobytes())
        if key not in self._pieces:
            states = [aligned(s) for s in self.snapshots.snapshots if s._state is not None]
            self._pieces[key] = drawing_pieces([s for s in states if same_vertices(s, state)], tolerance)
        return curve(state, self._pieces[key])

    def _warn_exported_areas(self, state: Any, geometries: np.ndarray, line_tolerance: float | None) -> None:
        region = state.layout.polygon_region[state.layout.ring_polygon]
        computed = np.bincount(region, state.ring_areas, minlength=state.n_regions)
        computed[np.diff(state.layout.region_offsets) == 0] = 4.0 * np.pi
        measured = computed > 1e-12  # a region collapsed to a point has no area to compare
        off = np.abs(_exported_areas(geometries[measured]) - computed[measured]) / computed[measured]
        if not (off > _AREA_WARNING).any():
            return
        advice = "line_tolerance=1000" if line_tolerance is None else "a smaller line_tolerance"
        warnings.warn(
            f"{int((off > _AREA_WARNING).sum())} of {state.n_regions} exported regions differ from their computed area "
            f"by more than 1 % (up to {100 * off.max():.1f} %): an edge of the cartogram is the shortest path on the "
            f"sphere, an edge of the exported polygons a straight line in longitude and latitude. {advice} (meters) "
            "adds points where the two differ; it does not change a region whose outline crosses itself "
            "(invalid_regions), which is exported as the area inside it. Errors and plots refer to the computed "
            "cartogram.",
            UserWarning,
            stacklevel=4,
        )

    def _drawn_geodataframe(self, iteration: int | None = None, **kwargs: Any) -> "gpd.GeoDataFrame":
        """:meth:`_computed_geodataframe` with the polygons that plots draw: on the sphere, with points along the
        shortest paths of the edges.
        """
        from ._state import curve, drawing_pieces

        output = self._computed_geodataframe(iteration=iteration, **kwargs)
        snapshot = self.best if iteration is None else self.snapshots.get_snapshot(iteration)
        state = None if snapshot is None else snapshot._state
        if state is not None and state.on_sphere:
            output.geometry = curve(state, drawing_pieces([state], DRAWING_TOLERANCE)).geometries()
        return output

    def _computed_geometry(self, iteration: int | None = None, repair: bool = False) -> Any:
        """:meth:`get_geometry` in the coordinates of the computation."""
        snapshot = self.best if iteration is None else self.snapshots.get_snapshot(iteration)
        if snapshot is None:
            return None
        return _repaired(snapshot.geometry) if repair else snapshot.geometry

    def get_density(self, iteration: int | None = None) -> np.ndarray | None:
        """Get density values for a specific iteration.

        Parameters
        ----------
        iteration : int, optional
            Iteration number. If None, returns latest.

        Returns
        -------
        np.ndarray or None
            Density values per geometry.
        """
        snapshot = self.best if iteration is None else self.snapshots.get_snapshot(iteration)
        return snapshot.density if snapshot else None

    @property
    def landmarks(self) -> Any:
        """The landmarks after the last iteration, as :meth:`get_landmarks`; None without landmarks."""
        return self.get_landmarks()

    def get_landmarks(self, iteration: int | None = None, uniform: bool = False) -> Any:
        """Get the landmarks of a specific iteration.

        Parameters
        ----------
        iteration : int, optional
            Iteration number. If None, returns the returned state.
        uniform : bool, default=False
            Correct the landmarks that were uniform in their region before the morph for the border effect of the
            flow, so that they are uniform in the morphed region again (see
            :mod:`carto_flow.flow_cartogram.landmarks`). Every set is corrected by itself. Works for every saved
            iteration, with the area scaling stored in its snapshot, and changes smoothly from one iteration to the
            next, so it can be used for the frames of an animation. For a cartogram created with
            ``create_flow_cartogram`` or ``CartogramWorkflow``. Point landmarks are corrected with probe points
            (``MorphOptions.landmark_probes``) or, without them, with themselves; lines and polygons
            (every vertex is moved) need probes. The moves are small, a few percent of the width of the region.
            Not supported with ``projection="sphere"``.

        Returns
        -------
        dict of str to GeoDataFrame or None
            The sets under the names they were given in, with their index and columns, in the coordinate system of
            the input; None without landmarks. A set whose name starts with an underscore is only part of the
            returned state and of the input state. A cartogram of ``morph_geometries``, which takes a list of
            geometries, returns that list moved.
        """
        return self._landmarks_to_input(self._computed_landmarks(iteration, uniform))

    def _computed_landmarks(self, iteration: int | None = None, uniform: bool = False) -> Any:
        """:meth:`get_landmarks` in the coordinates of the computation: a geometry array per set."""
        snapshot = self.best if iteration is None else self.snapshots.get_snapshot(iteration)
        if self._on_sphere() and uniform:
            raise ValueError("projection='sphere' does not support get_landmarks(uniform=True)")
        if snapshot is None or snapshot.landmarks is None:
            return None
        if self._source_landmarks is None:  # morph_geometries: one array of geometries, as given
            if uniform:
                raise ValueError(
                    "uniform=True needs the source data of a cartogram created with create_flow_cartogram or "
                    "CartogramWorkflow"
                )
            return snapshot.landmarks
        import shapely

        values = np.asarray(snapshot.landmarks, dtype=object)
        sets = {}
        for name, rows in set_slices(self._source_landmarks).items():
            final = values[rows]
            if is_transient(name) and len(final) and all(g is None for g in final):
                continue  # not recorded in this state
            if uniform:
                source = self._source_landmarks[name]
                original = np.asarray(source.geometry.values, dtype=object)
                points = bool(np.all(shapely.get_type_id(final) == 0))
                scaling = snapshot.landmark_area_scaling
                xy = self._uniform_xy(
                    snapshot,
                    shapely.get_coordinates(final),
                    shapely.get_coordinates(original),
                    None if scaling is None else scaling[self._vertex_slices()[name]],
                    name,
                    points,
                )
                final = shapely.points(xy) if points else shapely.set_coordinates(final.copy(), xy)
            sets[name] = final
        return sets

    def _uniform_xy(
        self,
        snapshot: Any,
        xy_final: np.ndarray,
        xy_original: np.ndarray,
        scaling: Any,
        owner_key: str | None,
        self_profile: bool,
    ) -> np.ndarray:
        """Positions of the points ``xy_final`` of a snapshot after the correction of the border effect of the flow."""
        import shapely

        from .landmarks import distance_distributions, region_of_points, uniform_landmarks

        if scaling is None or self._source_gdf is None:
            raise ValueError(
                "uniform=True needs the area scaling of the points (not defined for displacement coordinates with "
                "component_scaling='prescale' unless prescale_coords is set) and the source data of a cartogram created with "
                "create_flow_cartogram or CartogramWorkflow"
            )
        source_regions = np.asarray(self._source_gdf.geometry.values, dtype=object)
        if owner_key not in self._owners:
            self._owners[owner_key] = region_of_points(source_regions, xy_original)
        owner = self._owners[owner_key]
        if self._distance_distributions is None:
            self._distance_distributions = distance_distributions(self.best.geometry)  # type: ignore[union-attr]
        if (
            snapshot.probe_positions is not None
            and snapshot.probe_area_scaling is not None
            and self._probe_region is not None
        ):
            profile = (snapshot.probe_positions, np.asarray(snapshot.probe_area_scaling), self._probe_region)
        elif self_profile:
            profile = (xy_final, np.asarray(scaling), owner)
        else:
            raise ValueError(
                "uniform=True needs probe points for this kind of points: set MorphOptions(landmark_probes=50)"
            )
        regions = np.asarray(snapshot.geometry, dtype=object)
        return uniform_landmarks(
            regions,
            xy_final,
            owner,
            shapely.area(regions) / shapely.area(source_regions),
            self._distance_distributions,
            *profile,
        )

    def get_coords(self, iteration: int | None = None, uniform: bool = False) -> Any:
        """Get displaced coordinates for a specific iteration.

        Parameters
        ----------
        iteration : int, optional
            Iteration number. If None, returns latest.
        uniform : bool, default=False
            Correct the coordinates for the border effect of the flow (see :meth:`get_landmarks`). Needs probe
            points (``MorphOptions(landmark_probes=50)``). With ``projection="sphere"`` it raises an error. The
            coordinates are in the coordinate system of the input, in the format they were given in.

        Returns
        -------
        array-like or None
            Displaced coordinates, or None if not available.
        """
        return self._coords_to_input(self._computed_coords(iteration, uniform))

    def _on_sphere(self) -> bool:
        return self._resolution is not None and self._resolution.sphere

    def _landmarks_to_input(self, sets: Any) -> Any:
        """The GeoDataFrames of the geometry arrays of :meth:`_computed_landmarks`, in the input coordinates."""
        if sets is None or self._source_landmarks is None:
            return sets
        import geopandas as gpd

        convert = self._on_sphere() or self._converted()
        out = {}
        for name, geometries in sets.items():
            source = self._source_landmarks[name]
            series = gpd.GeoSeries(geometries, crs=source.crs)
            if convert:
                resolution = cast("Resolution", self._resolution)
                input_crs = resolution.input_crs
                if resolution.sphere:
                    from .sphere_landmarks import landmarks_from_plane

                    # points are wrapped and lines are cut at longitude 180, unlike the polygons of the regions
                    series = gpd.GeoSeries(landmarks_from_plane(geometries), crs="EPSG:4326")
                    if input_crs is not None and not input_crs.is_geographic:
                        series = to_input(series, input_crs)
                    series = series.set_crs(input_crs, allow_override=True)
                else:
                    series = resolution.backward(gpd.GeoSeries(geometries, crs=resolution.crs))
            frame = source.copy()
            column = source.geometry.name
            frame[column] = gpd.GeoSeries(np.asarray(series.values, dtype=object), index=frame.index, crs=series.crs)
            out[name] = frame.set_geometry(column)
        return out

    def _coords_to_input(self, coords: Any) -> Any:
        if coords is None or not (self._on_sphere() or self._converted()):
            return coords
        from .algorithm import _convert_coords_to_input_format, _detect_coordinate_format, _normalize_coordinates

        resolution = cast("Resolution", self._resolution)
        if resolution.sphere:
            from .sphere_landmarks import coords_from_plane

            coords = coords_from_plane(coords)
            if resolution.input_crs is None or resolution.input_crs.is_geographic:
                return coords
        fmt, size = _detect_coordinate_format(coords)
        xy = np.asarray(_normalize_coordinates(coords, fmt), dtype=float)
        if resolution.sphere:
            import pyproj

            input_crs = cast("pyproj.CRS", resolution.input_crs)  # None returned above
            transformer = pyproj.Transformer.from_crs(input_crs.geodetic_crs, input_crs, always_xy=True)
            xy = np.column_stack(transformer.transform(xy[:, 0], xy[:, 1]))
        else:
            xy = self._points_to_input(xy)
        return _convert_coords_to_input_format(xy, fmt, size)

    def _computed_coords(self, iteration: int | None = None, uniform: bool = False) -> Any:
        """:meth:`get_coords` in the coordinates of the computation."""
        snapshot = self.best if iteration is None else self.snapshots.get_snapshot(iteration)
        if self._on_sphere() and uniform:
            raise ValueError("projection='sphere' does not support get_coords(uniform=True)")
        if not uniform or snapshot is None or snapshot.coords is None:
            return snapshot.coords if snapshot else None
        from .algorithm import _convert_coords_to_input_format, _detect_coordinate_format, _normalize_coordinates

        if self._source_coords is None:
            raise ValueError(
                "uniform=True needs the source data of a cartogram created with create_flow_cartogram or CartogramWorkflow"
            )
        fmt, sz = _detect_coordinate_format(snapshot.coords)
        xy = self._uniform_xy(
            snapshot,
            _normalize_coordinates(snapshot.coords, fmt),
            _normalize_coordinates(self._source_coords, fmt),
            snapshot.coords_area_scaling,
            None,
            False,
        )
        return _convert_coords_to_input_format(xy, fmt, sz)

    # ========================================================================
    # GeoDataFrame Export
    # ========================================================================

    def to_geodataframe(
        self,
        iteration: int | None = None,
        include_errors: bool = True,
        include_density: bool = True,
        repair: bool = False,
        line_tolerance: float | None = None,
    ) -> "gpd.GeoDataFrame":
        """Export cartogram as GeoDataFrame.

        Creates a GeoDataFrame with the morphed geometries and optionally
        includes error and density columns.

        Parameters
        ----------
        iteration : int, optional
            Which iteration snapshot to export (default: latest).
        include_errors : bool, default=True
            Add '_morph_error_pct' column with percentage errors.
        include_density : bool, default=True
            Add '_morph_density' column with density values.
        repair : bool, default=False
            Make invalid (self-intersecting) regions valid (:func:`shapely.make_valid`, zero-area
            parts dropped). The repair adds vertices, so the repaired regions no longer correspond
            vertex by vertex to the input and to other cartograms of the same input, and a region
            can become a MultiPolygon. Do not repair geometries that are animated between cartograms.
        line_tolerance : float, optional
            For a result computed on the sphere, add points where the straight lines of the table are more than this
            distance in meters from the shortest paths of the cartogram (see :meth:`get_geometry`).

        Returns
        -------
        GeoDataFrame
            Copy of source GeoDataFrame with morphed geometry and metrics, in the coordinate system of the input.

        Raises
        ------
        ValueError
            If no source GeoDataFrame is available or iteration not found.

        Examples
        --------
        >>> cartogram = create_flow_cartogram(gdf, 'population')
        >>> result_gdf = cartogram.to_geodataframe()
        >>> _ = result_gdf.plot(column='_morph_error_pct', cmap='RdYlGn_r')
        """
        output = self._computed_geodataframe(iteration, include_errors, include_density)
        if self._resolution is not None and (self._converted() or repair or line_tolerance is not None):
            output[output.geometry.name] = type(output.geometry)(
                self.get_geometry(iteration, repair, line_tolerance), index=output.index, crs=output.crs
            )
            if self._resolution.input_crs is not None:
                output = output.set_crs(self._resolution.input_crs, allow_override=True)
        elif repair or line_tolerance is not None:
            output.geometry = self.get_geometry(iteration, repair, line_tolerance)
        return output

    def _computed_geodataframe(
        self,
        iteration: int | None = None,
        include_errors: bool = True,
        include_density: bool = True,
        repair: bool = False,
    ) -> "gpd.GeoDataFrame":
        """:meth:`to_geodataframe` in the coordinates the morph ran in, which plots draw."""
        if self._source_gdf is None:
            raise ValueError(
                "No source GeoDataFrame available. Use CartogramWorkflow.to_geodataframe() or set _source_gdf."
            )

        snapshot = self.best if iteration is None else self.snapshots.get_snapshot(iteration)

        if snapshot is None:
            raise ValueError(f"No snapshot found for iteration {iteration}")

        output = self._source_gdf.copy()
        output.geometry = _repaired(snapshot.geometry) if repair else snapshot.geometry

        if include_errors and snapshot.errors is not None:
            output["_morph_error_pct"] = snapshot.errors.errors_pct
        if include_density and snapshot.density is not None:
            output["_morph_density"] = snapshot.density

        return output

    def to_geojson(
        self,
        path: "str | Path | None" = None,
        to_wgs84: bool = False,
        iteration: int | None = None,
        include_errors: bool = True,
        include_density: bool = True,
        repair: bool = False,
        line_tolerance: float | None = None,
    ) -> "str | None":
        """Export the cartogram as GeoJSON.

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
        iteration, include_errors, include_density, repair, line_tolerance
            As in :meth:`to_geodataframe`.

        Returns
        -------
        str or None
            The GeoJSON text if ``path`` is None, otherwise None.
        """
        from .._geojson import geodataframe_to_geojson

        return geodataframe_to_geojson(
            self.to_geodataframe(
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
    # Visualization
    # ========================================================================

    @deprecated_params(facecolor="column", legend_kwargs="legend_kwds")
    def plot(
        self,
        facecolor: Any = None,
        iteration: int | None = None,
        cmap: Any = None,
        legend: bool = True,
        ax: Any | None = None,
        legend_kwargs: dict | None = None,
        legend_label: str | None = None,
        norm: Any = None,
        center: float | None = None,
        categorical: bool | None = None,
        style: Any = None,
        projection: Any = "auto",
        **kwargs,
    ) -> "CartogramPlotResult":
        """Plot the cartogram.

        Parameters
        ----------
        facecolor : str or array-like, optional
            Fill of the geometries: a column of the source GeoDataFrame, the built-in quantity
            ``"errors_pct"`` (percentage errors, the default if available) or ``"density"``,
            a numeric array with one value per geometry, or a color. See
            :func:`carto_flow.flow_cartogram.visualization.plot_cartogram`.
        iteration : int, optional
            Which iteration to plot (default: latest).
        cmap : str or Colormap, optional
            Colormap of continuous data. Defaults to the palette of the style for the data role, else
            ``'RdYlGn_r'``.
        legend : bool, default=True
            Show colorbar legend.
        legend_kwargs : dict, optional
            Keyword arguments of the legend of the fill.
        legend_label : str, optional
            Label of the colorbar. Defaults to the name of the data.
        norm : Normalize, {"linear", "sqrt", "log", "auto"}, optional
            Normalization of continuous data: an instance, or the scale of the style's normalization. A ``vmin`` or
            ``vmax`` fixes a linear normalization unless a scale is named.
        center : float, optional
            Treat the data as diverging around this value.
        categorical : bool, optional
            Force (True) or prevent (False) the categorical treatment of the data.
        style : PlotStyle or str, optional
            Style of the plot (default: the style of the block or session, else ``"default"``).
        ax : matplotlib.axes.Axes, optional
            Axes to plot on. If None, creates new figure.
        projection : "auto", None or CRS, optional
                Coordinates of the axes. ``"auto"`` (default) is an equal-area projection: the one the result was computed
                in, or Equal Earth for a result computed on the sphere. None is the coordinate system of the input. Areas
                are proportional on screen only in an equal-area system.
        **kwargs
            Additional arguments passed to GeoDataFrame.plot().

        Returns
        -------
        CartogramPlotResult
            Result with the axes and named artist references.

        Examples
        --------
        >>> _ = cartogram.plot()
        >>> _ = cartogram.plot(facecolor='population', cmap='Blues')
        """
        from .visualization import plot_cartogram

        return plot_cartogram(
            self,
            ax=ax,
            facecolor=facecolor,
            iteration=iteration,
            cmap=cmap,
            legend=legend,
            legend_kwargs=legend_kwargs,
            legend_label=legend_label,
            norm=norm,
            center=center,
            categorical=categorical,
            style=style,
            projection=projection,
            **kwargs,
        )

    # ========================================================================
    # Serialization
    # ========================================================================

    def save(self, path: "str | Path") -> None:
        """Save cartogram to file.

        Parameters
        ----------
        path : str
            Output file path. Supported formats:
            - '.json': JSON format (metadata + GeoJSON geometries)
            - '.gpkg', '.shp', etc.: GeoDataFrame export via to_geodataframe()

        Examples
        --------
        >>> cartogram.save('output/cartogram.json')
        >>> cartogram.save('output/cartogram.gpkg')
        """
        from pathlib import Path

        path = Path(path)

        if path.suffix == ".json":
            from .serialization import save_cartogram

            save_cartogram(self, path)
        else:
            # Export as GeoDataFrame to spatial format
            gdf = self.to_geodataframe()
            gdf.to_file(path)

    @classmethod
    def load(cls, path: "str | Path") -> "Cartogram":
        """Load cartogram from file.

        Parameters
        ----------
        path : str
            Input file path (JSON format).

        Returns
        -------
        Cartogram
            Loaded cartogram.

        Examples
        --------
        >>> cartogram = Cartogram.load('output/cartogram.json')
        """
        from .serialization import load_cartogram

        return load_cartogram(path)

    # ========================================================================
    # Representation
    # ========================================================================

    def __repr__(self) -> str:
        """Concise string representation."""
        snapshot_count = len(self.snapshots.snapshots) if self.snapshots else 0
        convergence_count = len(self.convergence) if self.convergence else 0

        # Geometry count
        geom_count = 0
        if self.best:
            count = self.best._n_geometries()
            geom_count = 0 if count is None else count

        # Status and metrics
        status_str = self.status.value if hasattr(self.status, "value") else str(self.status)
        parts = [f"status={status_str}"]

        if self.niterations > 0:
            best = self.best_iteration
            suffix = f" (best {best})" if best is not None and best != self.niterations else ""
            parts.append(f"iter={self.niterations}{suffix}")

        if self.duration > 0:
            parts.append(f"duration={self.duration:.2f}s")

        errors = self.get_errors()
        if errors:
            parts.append(f"mean_error={errors.mean_error_pct:.1f}%")

        # Include convergence count if different from snapshots
        if convergence_count > snapshot_count:
            return f"Cartogram(geoms={geom_count}, snapshots={snapshot_count}, convergence={convergence_count}, {', '.join(parts)})"
        return f"Cartogram(geoms={geom_count}, snapshots={snapshot_count}, {', '.join(parts)})"
