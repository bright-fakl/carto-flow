"""Convenience wrapper: create_voronoi_cartogram."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from functools import partial
from typing import Any, NoReturn

import geopandas as gpd
import numpy as np
from shapely.geometry import Point
from shapely.ops import unary_union

from carto_flow._history import History
from carto_flow._result_input import read_input, state_polygons, uncrossed
from carto_flow.geo_utils.interior import central_points
from carto_flow.geo_utils.landmark_sets import check_sets
from carto_flow.geo_utils.projection import resolve_projection, warn_off_the_map
from carto_flow.geo_utils.sphere import to_lonlat
from carto_flow.geo_utils.validity import (
    check_input,
    check_landmarks,
    collapsed_indices,
    collections_to_polygons,
    point_polygon,
)

from .convergence import DEFAULT_MAX_ITERATIONS, ConvergenceMonitor
from .fields._field import CellField
from .fields._geometry import _keep_polygonal
from .history import VoronoiSnapshot
from .options import VoronoiOptions
from .result import VoronoiCartogram
from .sphere import _sphere_voronoi

# Generator anchor used with ``premorph`` and area control when ``VoronoiOptions.generator_anchor`` is None.
PREMORPH_GENERATOR_ANCHOR = 0.25


def _make_outer_boundary(geometries, spec, *, _union=None):
    """Compute the outer boundary polygon from a boundary specification.

    Parameters
    ----------
    geometries : list of shapely.Geometry
        Input polygons (after any pre-scaling).
    spec : str or shapely.Geometry
        ``"union"`` / ``None`` — union of input geometries (default).
        ``"bbox"`` — axis-aligned bounding box of the union.
        ``"convex_hull"`` — convex hull of the union.
        ``"circle"`` — circle centered at the mean of the convex hull vertices, with the radius that encloses
        the union (discretised with 64 segments).
        shapely Geometry — used directly.
    _union : shapely.Geometry or None
        Pre-computed union, to avoid recomputing when the caller already has it.
    """
    union = _union if _union is not None else unary_union(geometries)
    if spec is None or spec == "union":
        return union
    if spec == "bbox":
        from shapely.geometry import box

        return box(*union.bounds)
    if spec == "convex_hull":
        return union.convex_hull
    if spec == "circle":
        coords = np.array(union.convex_hull.exterior.coords)
        cx, cy = coords.mean(axis=0)
        r = float(np.linalg.norm(coords - [cx, cy], axis=1).max())
        from shapely.geometry import Point

        return Point(cx, cy).buffer(r, quad_segs=64)
    if hasattr(spec, "geom_type"):
        return spec
    raise ValueError(f"boundary must be 'union', 'bbox', 'convex_hull', 'circle', or a shapely Geometry; got {spec!r}")


def _premorph(
    gdf: gpd.GeoDataFrame,
    weights: str | np.ndarray | None,
    premorph: Any,
    prescale: bool = False,
    *,
    sphere: bool = False,
    state: Any = None,
):
    """Flow-cartogram morph of *gdf* by *weights*; returns the morph result and repaired geometries.

    A weights column is morphed directly; weights given as an array, or no
    weights (every region gets the same value, an equal-area morph), are
    morphed from a copy of *gdf* with the values in a ``_premorph_weight``
    column.  Invalid morphed rings are repaired with ``make_valid``, keeping
    only the polygonal parts.  With *prescale* (``VoronoiOptions.prescale_components``) the morph pre-scales the connected
    components of the regions, unless ``premorph`` is a ``MorphOptions`` that sets ``component_scaling`` itself.
    With ``component_scaling="flow"`` the morph sizes the components, and Voronoi's own pre-scaling is skipped.
    With *state*, the map of a result whose polygons *gdf* has, the morph continues from that map.
    Without *sphere* the morph runs on the coordinates of *gdf* and the geometries are in those. With *sphere* it runs
    on the sphere and the geometries are in longitude and latitude, split at longitude 180, with points along the
    shortest paths of their edges.
    """
    import shapely

    from carto_flow.flow_cartogram import MorphOptions, MorphStatus, create_flow_cartogram

    if premorph is True:
        morph_options = MorphOptions.preset_balanced().copy_with(
            n_iter=400, show_progress=False, component_scaling="prescale" if prescale else None
        )
    elif isinstance(premorph, MorphOptions):
        morph_options = premorph
        if prescale and premorph.component_scaling is None:
            morph_options = premorph.copy_with(component_scaling="prescale")
    else:
        raise TypeError(f"premorph must be None, False, True or a MorphOptions; got {type(premorph).__name__!r}")
    # A region collapsed to a point has no area to size: the morph only moves it, so it goes in with the value 0.
    point = np.zeros(len(gdf), dtype=bool)
    point[collapsed_indices(gdf.geometry.values)] = True
    if isinstance(weights, str) and not point.any():
        source, column = gdf, weights
    else:
        column = weights if isinstance(weights, str) else "_premorph_weight"
        source = gdf.copy()
        if not isinstance(weights, str):
            values = np.ones(len(gdf)) if weights is None else np.asarray(weights, dtype=float)
        else:
            values = gdf[weights].to_numpy(dtype=float)
        source[column] = np.where(point, 0.0, values)
    morph = create_flow_cartogram(
        source,
        column,
        options=morph_options,
        validate=False,
        projection="sphere" if sphere else None,
        _state=state,
    )
    if morph.status != MorphStatus.CONVERGED:
        warnings.warn(
            f"The premorph flow cartogram did not converge (status {str(morph.status.value)!r} after "
            f"{morph.niterations} of {morph_options.n_iter} iterations), so the Voronoi run starts from regions whose areas "
            "differ from their weights. Pass premorph=MorphOptions.preset_balanced().copy_with(n_iter=1500, "
            "show_progress=False) for more iterations; for regions on separate landmasses also try "
            "component_scaling='prescale' or 'flow'. result.premorph.get_errors() shows the remaining errors.",
            RuntimeWarning,
            stacklevel=3,
        )
    if sphere:
        geoms = state_polygons(morph.best._state)  # type: ignore[union-attr]
    else:
        computed = morph._computed_geodataframe(include_errors=False, include_density=False)
        geoms = np.asarray(computed.geometry.values, dtype=object)
    invalid = ~shapely.is_valid(geoms)
    invalid[collapsed_indices(geoms)] = False  # still points, not rings to repair
    if invalid.any():
        geoms[invalid] = [_keep_polygonal(g) for g in shapely.make_valid(geoms[invalid])]
    return morph, list(geoms)


def _not_on_sphere(options, group_by, premorph, boundary, area_control, elasticity) -> list[str]:
    """Names of the given arguments and options that the method on the sphere does not support.

    ``options.prescale_components`` is supported through the pre-morph, which then scales the components; the sphere
    method has no scaling of its own.
    """
    from carto_flow.flow_cartogram import MorphOptions

    morph_options = premorph if isinstance(premorph, MorphOptions) else None
    scaled_by_morph = premorph is True or (morph_options is not None and morph_options.component_scaling != "none")
    names = [
        name
        for name, given in (
            ("group_by", group_by is not None),
            ("area_control=False", not area_control),
            (f"elasticity={elasticity}", elasticity != 0),
            (f"boundary={boundary!r}", isinstance(boundary, str) and boundary not in ("union", "bbox")),
        )
        if given
    ]
    if morph_options is not None:
        names += [f"the premorph option {name}" for name in morph_options._unsupported_on_sphere()]
    if options is not None:
        unsupported = [
            "record_history",
            "record_cells",
            "fix_topology",
            "simplify_tol",
            "adjacency_spring",
            "intra_group_spring",
        ]
        if not scaled_by_morph:
            unsupported.append("prescale_components")
        names += [f"the option {name}" for name in unsupported if getattr(options, name) not in (None, False, 0)]
    return names


def _check_settings(weights, area_control, elasticity, premorph, options) -> None:
    """Reject values and combinations of settings that the run cannot honor."""
    if not isinstance(area_control, (bool, np.bool_)):
        raise TypeError(f"area_control must be True or False, got {area_control!r}")
    if not 0.0 <= elasticity <= 1.0:
        raise ValueError(f"elasticity must be in [0, 1], got {elasticity}")
    prescaled = options is not None and options.prescale_components
    if weights is not None and not area_control and premorph in (None, False) and not prescaled:
        raise ValueError(
            "weights have no effect with area_control=False: plain Voronoi cells do not follow them. Leave out "
            "weights, set area_control=True, or size the regions first with premorph or "
            "VoronoiOptions(prescale_components=True)."
        )


def _result_landmarks(landmarks: Mapping[str, gpd.GeoDataFrame] | None) -> dict[str, gpd.GeoDataFrame] | None:
    """The landmarks of a result that the Voronoi cartogram can place; None without any.

    Sets with other geometries than points and polygons are left out with a ``UserWarning``.
    """
    if not isinstance(landmarks, Mapping):
        return None
    usable = {
        name: frame
        for name, frame in landmarks.items()
        if frame.geom_type.isin(["Point", "Polygon", "MultiPolygon"]).all()
    }
    if len(usable) < len(landmarks):
        left_out = ", ".join(repr(name) for name in landmarks if name not in usable)
        warnings.warn(
            f"the landmarks {left_out} of the result are not points or polygons, which the Voronoi cartogram cannot "
            "place; they are left out",
            UserWarning,
            stacklevel=3,
        )
    return usable or None


def _warn_not_settled(stop_reason: str, iterations: int, mean_error: float, max_error: float) -> None:
    """Warn that the run ended before its points settled, and what can change that."""
    state = f"(mean area error {mean_error:.2g} %, max {max_error:.3g} %)"
    if stop_reason == "stalled":
        message = (
            f"The Voronoi relaxation stalled after {iterations} iterations {state}: its points keep moving "
            "without settling, and a small difference of the input can change their arrangement."
        )
    else:
        message = (
            f"The Voronoi relaxation reached its limit of {iterations} iterations before its points settled {state}. "
            "Cells can have irregular shapes and lie away from their points. The default "
            "VoronoiOptions(n_iter=None) runs until the points settle."
        )
    warnings.warn(message, UserWarning, stacklevel=3)


def _reject_arguments(arguments: dict[str, Any]) -> None:
    """Raise the ``TypeError`` for keyword arguments that :func:`create_voronoi_cartogram` does not take."""
    if "backend" in arguments:
        raise TypeError(
            "create_voronoi_cartogram() takes no backend argument: the backends were removed in carto-flow 3.0.0. "
            "Cells have equal or weighted areas by default. Use area_control=False for plain cells (ExactBackend), "
            "projection='sphere' for the sphere (SphereBackend), elasticity for an elastic outline (ElasticBoundary), "
            "and VoronoiOptions for grid_resolution, generator_anchor, adjacency_spring and intra_group_spring. "
            "See the 3.0 migration guide."
        )
    raise TypeError(f"create_voronoi_cartogram() got an unexpected keyword argument {next(iter(arguments))!r}")


def create_voronoi_cartogram(
    gdf: gpd.GeoDataFrame | Any,
    *,
    weights: str | np.ndarray | None = None,
    area_control: bool = True,
    boundary: str | Any = "union",
    elasticity: float = 0.0,
    options: VoronoiOptions | None = None,
    group_by: str | None = None,
    premorph: bool | Any = None,
    landmarks: dict[str, gpd.GeoDataFrame] | None = None,
    validate: bool = True,
    projection: Any = "auto",
    **removed: NoReturn,
) -> VoronoiCartogram:
    """Voronoi cartogram: Lloyd relaxation from the region centroids.

    Distributes the centroid of each geometry in *gdf* so that every point
    claims an equal-area (or proportionally weighted) Voronoi cell within the
    outer union boundary (CVT — Centroidal Voronoi Tessellation).

    Parameters
    ----------
    gdf : GeoDataFrame or cartogram result
        Input polygons.  One point is placed at each geometry's centroid.

        A cartogram result (an object with ``to_geodataframe``, such as the result of
        :func:`~carto_flow.flow_cartogram.create_flow_cartogram` or of this function, or a ``CartogramWorkflow``)
        stands for its ``to_geodataframe()``. With ``projection="auto"``, a result that records the coordinates it
        was computed in (``result.projection``) is continued in those coordinates, from the computed regions
        rather than from the converted polygons: on the sphere, the edges of a flow cartogram are the shortest paths
        between its points. ``projection="sphere"`` continues a result computed on the sphere in the same way.
        A result computed on the sphere is not continued there with arguments that the sphere
        does not support; ``"auto"`` then chooses from its polygons. Without *landmarks*, the landmarks of the result
        are used, where the result left them. A region of a result whose outline crosses itself is taken as the area
        inside the outline, with a warning.
    weights : str, array-like of float, or None
        Per-geometry values that the cell areas follow.  Pass a column name (str) to look up values from *gdf*, or a
        numeric array-like of length ``len(gdf)``.  Cell areas are proportional to the weights within
        ``options.area_error_tol``.  ``None`` = equal areas.  A region with weight zero gets no area: its cell is a
        polygon collapsed to a point, where its generator ends.  With ``area_control=False`` weights raise a
        ``ValueError`` unless ``premorph`` or ``options.prescale_components`` uses them.
    area_control : bool, default True
        ``True``: the cells have equal areas, or areas in proportion to *weights*.  They are power-diagram polygons
        with straight edges.  ``False``: plain Voronoi cells (every place belongs to the nearest generator), of
        unequal areas.  Plain cells are not supported on the sphere.
    boundary : str or shapely Geometry
        Outline of the map, inside which the cells lie.  Accepted forms:

        * ``"union"`` *(default)* — union of all input geometries.
        * ``"bbox"`` — axis-aligned bounding box of the union.
        * ``"convex_hull"`` — convex hull of the union.
        * ``"circle"`` — circle centered at the mean of the convex hull vertices
          of the union, with the radius that encloses it (64-segment
          approximation).
        * shapely Geometry — used directly as the outer boundary.

    elasticity : float, default 0.0
        How far the outline changes its shape, in ``[0, 1]``.  ``0`` = rigid.  Above ``0`` the outline is deformed
        by a velocity field driven by the density of the input regions (the weight per region area, weight 1 per
        region without *weights*), carried along by the flow.  It moves outward next to regions whose weight share
        exceeds their area share and inward next to the others, so without weights it deforms toward regions of equal
        area.  The *mismatch* is the share of the map area that belongs to the wrong region: half the sum over the
        regions of the absolute difference between area share and weight share.  The outline stops once the flow has
        removed ``0.85 * elasticity`` of the mismatch of the input, or when the mismatch stops falling.  It takes one
        step per iteration and needs more iterations the larger *elasticity* is; with too few
        (``options.n_iter``, or a convergence tolerance that ends the run) it removes less.  The velocity field is
        computed on a grid of ``options.grid_resolution``.  Not supported on the sphere.
    options : VoronoiOptions or None
        Run-control settings (iteration count, stopping criteria, history
        recording, springs, anchor).  Defaults to :class:`VoronoiOptions` with all defaults.
    group_by : str or None
        Column in *gdf* identifying a grouping of rows (e.g. state for
        congressional districts).  Topology repair (``options.fix_topology``) uses it for stage 1 (group
        contiguity), and ``options.intra_group_spring`` for its pairs.  On its own it has no effect on the cells.
        ``None`` = no grouping.
    premorph : bool, MorphOptions, or None
        Morph the regions with the flow cartogram
        (:func:`carto_flow.flow_cartogram.create_flow_cartogram`) by the same weights
        before the Voronoi run, and run it on the morphed regions: the
        generators start at the morphed centroids and *boundary* is built
        from the morphed regions (``"union"``: their union, which stays rigid
        with ``elasticity=0``).  Without weights
        the morph equalizes the region areas.  Cells take the area and approximate
        position of the morphed regions, not their outlines.  Invalid morphed rings are
        repaired with ``make_valid``, keeping only polygonal parts.  ``True``
        uses ``MorphOptions.preset_balanced()`` with ``n_iter=400`` and no
        progress output; a ``MorphOptions`` is used as given.  With
        ``options.prescale_components`` the morph also pre-scales the connected
        components, unless the ``MorphOptions`` sets ``component_scaling``
        itself (``"none"`` or ``"prescale"``).  With
        ``options.generator_anchor=None`` and ``area_control=True`` the generators are anchored to their morphed
        starting positions with strength ``0.25``, which keeps each region near its morphed location; plain cells have
        no anchor unless one is set.  The flow-cartogram result is
        stored in ``result.premorph``; its ``to_geodataframe()`` has the
        columns of *gdf*.  A ``RuntimeWarning`` names the status and the remedies when the morph does not converge.
        On the sphere the morph runs on the sphere too, *boundary* ``"bbox"`` or a polygon is not
        changed by the morph, and a ``MorphOptions`` may not use an option that
        the flow cartogram does not support there. The morph grid covers the
        whole earth (256 cells around the equator by default), so data that
        covers a small part of it needs a ``MorphOptions`` with a finer
        ``grid``.  ``None`` or ``False``
        (default): no morph.
    landmarks : dict of str to GeoDataFrame, optional
        Named sets of points or polygons, for example cities or the subdivisions of the regions, to place in the
        cells; in the CRS of *gdf*. With a cartogram result as *gdf*, None takes the landmarks of that result, as it
        moved them, and ``{}`` takes none. ``result.landmarks`` has the same names. A landmark of a region ends in the cell of that region,
        at an approximately similar position: toward the north of the region stays toward the north of the cell. The
        shapes of region and cell differ, so distances and directions change, the more the less alike the two are.
        A polygon belongs to the region that contains its representative point. A landmark outside all regions stays
        where it is. On the sphere every region and its cell are mapped in equal-area projections centered on them,
        with directions carried along the great circle between them; the landmarks of a region that covers more than
        half of the earth stay where they are, with a warning.
    validate : bool, default True
        Check the input first (:func:`carto_flow.geo_utils.validate_geometries`): invalid, empty or null geometries and weights that are not finite or are
        negative raise a ValueError that names the rows; overlapping polygons and geographic coordinates give a warning.


    projection : "auto", None, "sphere" or CRS, default "auto"
        The coordinates the cartogram is computed in. ``"auto"`` keeps data without a coordinate system or in an
        equal-area one as it is. Other data that fits in a cap of radius 80 degrees is computed in an equal-area
        projection centered on it, and larger data on the sphere. An equal-area CRS computes in that system, and None
        on the coordinates as given.

        On the sphere (``"sphere"``) the input needs a coordinate system, the cells come out in longitude and latitude
        and reach across longitude 180 and the poles, and ``options.tol`` is a distance in meters.
        ``boundary="union"`` clips the cells to the union of the regions, ``"bbox"`` covers the whole earth, and a
        polygon in longitude and latitude clips to that polygon.  Longitudes may be given from -180 to 180 or from 0
        to 360.  Edges longer than 1 degree of longitude and latitude input, and of such a boundary polygon, are the
        shortest paths between their end points; edges of projected input are straight lines of its projection.  A
        boundary edge that spans more than 180 degrees of longitude raises a ``ValueError``; add points along it, for
        example with ``shapely.segmentize``.  A generator starts at the area centroid of its region on the sphere, or,
        where that lies outside the region, at a point inside its largest part.  The area error of a cell is that of
        the exact cell, bounded by great-circle arcs, clipped to the land, on the authalic sphere (the sphere with the
        area of the ellipsoid); the polygons follow the arcs at points 0.1 degrees apart, so the area of a polygon
        measured on its own differs from the reported one by about 1e-5 of the area of the cell, and more for cells of
        a few thousandths of a percent of the earth near a pole.  A cell lies within one hemisphere and cannot hold
        more than the share of the area of the boundary that a hemisphere holds; with ``boundary="bbox"`` that is half
        of the earth, and a weight that asks for more raises a ``ValueError``.  A place more than 90 degrees from
        every generator but one goes to that generator, so land that only one region's generator reaches cannot be
        taken from it; a region that has to shrink far below that land misses its area, and the run warns and names
        the rows.  ``premorph`` places the generators at regions already resized by a flow cartogram and avoids this.

        The sphere does not support ``group_by``, ``area_control=False``, ``elasticity``, a boundary other than
        ``"union"``, ``"bbox"`` or a polygon, or the options ``record_history``, ``record_cells``, ``fix_topology``,
        ``simplify_tol``, ``adjacency_spring`` and ``intra_group_spring``; it supports ``prescale_components`` only
        with a ``premorph`` whose ``component_scaling`` is not ``"none"``: with ``"auto"`` and with ``"sphere"`` such a
        call raises an error. ``"auto"`` chooses from the data alone and warns about its choice where that is not the
        coordinates as given.

        :meth:`~VoronoiCartogram.to_geodataframe`, ``to_geojson`` and ``landmarks`` are in the coordinate system of the
        input. ``cells``, ``positions`` and the distances in *options* are in the coordinates of the computation
        (``result.projection``), which are longitude and latitude on the sphere.

    Returns
    -------
    VoronoiCartogram
        Result object with:

        - ``positions`` — final centroid coordinates, shape ``(G, 2)``
        - ``cells`` — clipped Voronoi cell polygons, shape ``(G,)``
        - ``metrics`` — convergence summary
        - ``convergence_history`` — largest step of each iteration, in CRS units
        - ``history`` — per-iteration snapshots when
          ``options.record_history`` is set, else ``None``
        - ``to_geodataframe()`` — source GDF with Voronoi cells as geometry
        - ``plot()`` — choropleth of the cells

    Examples
    --------
    >>> from carto_flow.voronoi_cartogram import create_voronoi_cartogram, VoronoiOptions

    Equal areas, and areas by a value:

    >>> result = create_voronoi_cartogram(gdf)
    >>> result = create_voronoi_cartogram(gdf, weights="population")

    Plain Voronoi cells:

    >>> result = create_voronoi_cartogram(gdf, area_control=False)

    Elastic outline:

    >>> result = create_voronoi_cartogram(gdf, elasticity=0.5, options=VoronoiOptions(grid_resolution=300))
    """
    from carto_flow.geo_utils.adjacency import contact_tolerance, find_bordering_pairs

    if removed:
        _reject_arguments(removed)
    computed, continued = None, None
    state = None  # the map of a result of the sphere
    from_result = not isinstance(gdf, gpd.GeoDataFrame) and hasattr(gdf, "to_geodataframe")
    if from_result:
        source = read_input(gdf, projection)
        if landmarks is None:
            landmarks = _result_landmarks(source.landmarks)
        gdf, computed, continued, state = source.frame, source.computed, source.resolution, source.state
        gdf, computed = uncrossed("the Voronoi cartogram", gdf, computed)
    gdf = collections_to_polygons(gdf)
    unsupported = _not_on_sphere(options, group_by, premorph, boundary, area_control, elasticity)
    if continued is not None and not (continued.sphere and unsupported):
        resolution = continued
    else:
        computed = state = None
        resolution = resolve_projection(gdf, projection, unsupported=unsupported, method="the Voronoi cartogram")
    if computed is not None:
        computed = collections_to_polygons(computed)
    landmarks = check_sets(landmarks)
    for frame in (landmarks or {}).values():
        check_landmarks(frame, gdf, polygons=True)
    _check_settings(weights, area_control, elasticity, premorph, options)

    if resolution.sphere:
        if not isinstance(boundary, str) and resolution.input_crs is not None and resolution.input_crs.is_projected:
            boundary = to_lonlat(boundary, resolution.input_crs)
        options = options or VoronoiOptions()
        if computed is not None:
            gdf = computed
        morph = None
        if premorph is not None and premorph is not False:
            morph = partial(_premorph, gdf, weights, premorph, options.prescale_components, sphere=True, state=state)
        result = _sphere_voronoi(
            gdf,
            weights,
            options,
            boundary,
            validate,
            morph,
            PREMORPH_GENERATOR_ANCHOR,
            from_result,
        )
        result._resolution = resolution
        if landmarks is not None:
            result._source_landmarks = landmarks
            result._place_landmarks()
        return result

    # the computation runs in the coordinates of the resolution
    source_landmarks = landmarks
    if resolution.reprojected:
        if not isinstance(boundary, str):
            boundary = resolution.forward(gpd.GeoSeries([boundary], crs=resolution.input_crs)).iloc[0]
        gdf = resolution.forward(gdf) if computed is None else computed
        if source_landmarks is not None:
            landmarks = {name: resolution.forward(frame) for name, frame in source_landmarks.items()}

    if validate:
        check_input(gdf, weights, coverage=True, zero="ok")

    if options is None:
        options = VoronoiOptions()

    if group_by is not None and group_by not in gdf.columns:
        raise ValueError(f"group_by column {group_by!r} not found in GeoDataFrame")
    if options.intra_group_spring is not None and group_by is None:
        warnings.warn(
            "intra_group_spring is set but group_by is None — intra_group_spring will be ignored",
            UserWarning,
            stacklevel=2,
        )

    weights_arr: np.ndarray | None
    if isinstance(weights, str):
        if weights not in gdf.columns:
            raise ValueError(f"weights column {weights!r} not found in GeoDataFrame")
        weights_arr = gdf[weights].to_numpy(dtype=float)
    else:
        weights_arr = weights

    morph_result = None
    if premorph is not None and premorph is not False:
        morph_result, geometries = _premorph(gdf, weights, premorph, options.prescale_components)
    else:
        geometries = list(gdf.geometry)
    areas = np.array([g.area for g in geometries], dtype=np.float64)

    # after a "flow" pre-morph the components already have their sizes
    sized = morph_result is not None and morph_result.options.component_scaling == "flow"
    if options.prescale_components and not sized:
        from carto_flow.geo_utils.prescale import prescale_connected_components

        w_for_prescale = weights_arr if weights_arr is not None else np.ones(len(geometries), dtype=np.float64)
        total_area = float(areas.sum())
        target_density = float(np.sum(w_for_prescale)) / total_area if total_area > 0 else 1.0
        geometries = prescale_connected_components(geometries, w_for_prescale, target_density, overlap="limit")

    outer_full = _make_outer_boundary(geometries, boundary)
    if options.simplify_tol is not None:
        outer = outer_full.simplify(options.simplify_tol, preserve_topology=True)
    else:
        outer = outer_full

    positions: np.ndarray = central_points(geometries)

    topo = options._topology_repair()
    if topo is not None and area_control and weights is not None:
        warnings.warn(
            "fix_topology with weights makes the run much slower and can move generators away from their "
            "weighted positions; it suits unweighted runs.",
            UserWarning,
            stacklevel=2,
        )
    # With area control, districts of weight zero end without a cell.
    zero = np.zeros(len(geometries), dtype=bool)
    if weights_arr is not None and area_control:
        zero = np.asarray(weights_arr, dtype=float) == 0

    adj_pairs: list[tuple[int, int]] | None = None
    intra_adj_pairs: list[tuple[int, int]] | None = None
    need_adj = options.adjacency_spring > 0 or options.intra_group_spring is not None or topo is not None
    if need_adj:
        tolerance = contact_tolerance(geometries)
        adj_pairs = [
            (i, j)
            for i, j, _ in find_bordering_pairs(geometries, buffer=tolerance, min_length=tolerance)
            if not (zero[i] or zero[j])
        ]
    # Split adj_pairs into cross-group and intra-group when intra_group_spring is active.
    # adjacency_spring then applies only to cross-group pairs; intra_group_spring to same-group.
    if group_by is not None and options.intra_group_spring is not None and adj_pairs:
        _grp = list(gdf[group_by])
        intra_adj_pairs = [(i, j) for i, j in adj_pairs if _grp[i] == _grp[j]]
        adj_pairs = [(i, j) for i, j in adj_pairs if _grp[i] != _grp[j]]

    anchor = options.generator_anchor
    if anchor is None:
        # plain cells only get evenly spaced by the relaxation, which an anchor stops short
        anchor = PREMORPH_GENERATOR_ANCHOR if morph_result is not None and area_control else 0.0
    field = CellField(
        positions,
        outer,
        weights=weights_arr,
        area_control=bool(area_control),
        area_tol=options.area_error_tol,
        adj_pairs=adj_pairs,
        intra_adj_pairs=intra_adj_pairs,
        adjacency_spring=options.adjacency_spring,
        intra_group_spring=options.intra_group_spring or 0.0,
        generator_anchor=anchor,
        elasticity=float(elasticity),
        geometries=geometries,
        grid_resolution=options.grid_resolution,
    )

    steps: list[float] = []
    history_obj: History | None = History() if options.record_history is not False else None
    converged = False
    # Without ``tol`` the run stops by itself once the points have settled or stopped settling.
    monitor = ConvergenceMonitor(float(np.sqrt(outer.area / len(positions)))) if options.tol is None else None
    stop_reason = "step_limit"
    max_iter = DEFAULT_MAX_ITERATIONS if options.n_iter is None else options.n_iter

    _groups_array = list(gdf[group_by]) if group_by is not None else None
    _gdf_labels = gdf.index.tolist()

    for i in range(max_iter):
        x_prev = field.get_points()
        field.relax()

        if topo is not None and (i + 1) % topo.every == 0:
            from .contiguity import _compose_permutation_without

            _cells_list = list(field.get_cells())
            _slot_of, _ = _compose_permutation_without(
                zero,
                _cells_list,
                _groups_array,
                adj_pairs,
                group_contiguity=topo.group_contiguity,
                adjacency=topo.adjacency,
                orientation=topo.orientation,
                max_passes=topo.max_passes,
                geom_positions=positions,
            )
            # Rebuild _cells_list in permuted order for intersection-midpoint relocation.
            _cells_list = [_cells_list[s] for s in _slot_of]

            # Apply the composed permutation. For each cycle, relocate each district
            # via intersection-midpoint mirroring to reduce overshoot on large↔small swaps.
            changed = np.where(_slot_of != np.arange(len(_slot_of)))[0]
            if len(changed) > 0:
                import shapely as sh
                from shapely.geometry import LineString

                orig_pts = field.points.copy()
                new_pts = field.points[_slot_of].copy()  # default: simple swap

                _debug_cycles: list[list[int]] = []
                relocated: set[int] = set()

                visited = np.zeros(len(_slot_of), dtype=bool)
                for start in changed:
                    if visited[start]:
                        continue
                    cycle: list[int] = []
                    cur = int(start)
                    while not visited[cur]:
                        visited[cur] = True
                        cycle.append(cur)
                        cur = int(_slot_of[cur])
                    if options.debug:
                        _debug_cycles.append(cycle)
                    k = len(cycle)
                    for ci, d in enumerate(cycle):
                        prev_d = cycle[(ci - 1) % k]
                        next_d = cycle[(ci + 1) % k]
                        cell_d_old = _cells_list[prev_d]  # d's current cell
                        cell_next_old = _cells_list[d]  # next_d's current cell
                        pd = orig_pts[d]
                        pnext = orig_pts[next_d]
                        diff = pd - pnext
                        dist = float(np.linalg.norm(diff))
                        if dist < 1e-12:
                            continue  # degenerate; keep simple swap
                        dir_u = diff / dist
                        scale = (
                            max(
                                cell_d_old.bounds[2] - cell_d_old.bounds[0],
                                cell_d_old.bounds[3] - cell_d_old.bounds[1],
                                cell_next_old.bounds[2] - cell_next_old.bounds[0],
                                cell_next_old.bounds[3] - cell_next_old.bounds[1],
                            )
                            + dist
                        )
                        ray_d = LineString([
                            (pd[0], pd[1]),
                            (pd[0] + dir_u[0] * scale, pd[1] + dir_u[1] * scale),
                        ])
                        ray_n = LineString([
                            (pnext[0], pnext[1]),
                            (pnext[0] - dir_u[0] * scale, pnext[1] - dir_u[1] * scale),
                        ])
                        inter_d = sh.intersection(cell_d_old.boundary, ray_d)
                        inter_n = sh.intersection(cell_next_old.boundary, ray_n)
                        if sh.is_empty(inter_d) or sh.is_empty(inter_n):
                            continue  # generator outside cell; keep simple swap
                        pts_d = sh.get_coordinates(inter_d)
                        pts_n = sh.get_coordinates(inter_n)
                        fa = pts_d[np.argmax(pts_d @ dir_u - pnext @ dir_u)]
                        fb = pts_n[np.argmax(pts_n @ -dir_u - pd @ -dir_u)]
                        pivot = (fa + fb) / 2.0
                        new_pts[d] = 2.0 * pivot - pd
                        if options.debug:
                            relocated.add(d)

                field.points[:] = new_pts

                if options.debug and _debug_cycles:
                    print(f"[topology repair] iter {i + 1}: {len(changed)} districts in {len(_debug_cycles)} cycles")
                    for cycle in _debug_cycles:
                        k = len(cycle)
                        lbls = [str(_gdf_labels[d]) for d in cycle]
                        if k == 2:
                            print(f"  2-cycle  [{lbls[0]} ↔ {lbls[1]}]")
                        else:
                            print(f"  {k}-chain  [{' → '.join(lbls)} → ...]")
                        for d in cycle:
                            ox, oy = orig_pts[d]
                            nx, ny = new_pts[d]
                            method = "intersection-midpoint" if d in relocated else "simple-swap (degenerate)"
                            print(
                                f"    {_gdf_labels[d]!s:<20s}  "
                                f"({ox:+.4f}, {oy:+.4f}) → ({nx:+.4f}, {ny:+.4f})"
                                f"  [{method}]"
                            )

        curr = field.get_points()
        max_disp = float(np.linalg.norm(curr - x_prev, axis=1).max())
        steps.append(max_disp)

        if history_obj is not None:
            record = options.record_history
            should_snap = record is True or (
                isinstance(record, int) and not isinstance(record, bool) and i % record == 0
            )
            if should_snap:
                snap_cells = field.get_cells() if options.record_cells else None
                history_obj.add_snapshot(
                    VoronoiSnapshot(
                        iteration=i,
                        positions=field.get_points(),
                        max_step=max_disp,
                        cells=snap_cells,
                    )
                )

        if options.show_progress:
            print(f"  iter {i:3d}  max_disp={max_disp:.4g}")

        if options.tol is not None and max_disp < options.tol:
            if options.show_progress:
                print(f"  converged at iter {i} (displacement tol)")
            converged, stop_reason = True, "tol"
            break

        # The steps say nothing while the outline moves.
        if monitor is not None and not field.in_transition():
            reason = monitor.update(max_disp)
            if reason is not None:
                if options.show_progress:
                    print(f"  {reason} at iter {i}")
                converged, stop_reason = reason == "settled", reason
                break

    cells = field.get_cells()
    # A cell without area is returned as a point at its generator.
    for k in np.flatnonzero(zero):
        if cells[k].area == 0:
            cells[k] = point_polygon(Point(field.points[k]))

    # Per-geometry signed area errors (% deviation from target).  The targets
    # are shares of the final boundary, which an elastic boundary may have
    # changed.
    boundary_area = field.boundary.area
    _n = len(cells)
    _w = weights_arr
    _total_w = float(_w.sum()) if _w is not None else float(_n)
    target_areas = (
        _w / _total_w * boundary_area if _w is not None else np.full(_n, boundary_area / _n, dtype=np.float64)
    )
    actual_areas = np.array([c.area for c in cells], dtype=np.float64)
    # Signed %, shape (G,). A target of zero is met by no area; a cell with area misses it entirely.
    area_errors = np.where(actual_areas > 0, np.inf, 0.0)
    sized = target_areas > 0
    area_errors[sized] = (actual_areas[sized] / target_areas[sized] - 1.0) * 100.0

    mean_error = float(np.mean(np.abs(area_errors)))
    max_error = float(np.max(np.abs(area_errors)))
    if not converged and steps and stop_reason in ("stalled", "step_limit"):
        _warn_not_settled(stop_reason, len(steps), mean_error, max_error)
    # Plain cells have no target areas to miss.
    if area_control and mean_error > 100.0 * options.area_error_tol:
        converged = False
        cause = "the power-diagram offset solve did not reach the tolerance"
        if anchor > 0.0:
            cause += f"; generator_anchor={anchor:g} holds the generators near their starting positions"
        warnings.warn(
            f"Voronoi cell areas deviate from their targets: mean error "
            f"{mean_error:.2f} %, max error {max_error:.1f} % (area_error_tol="
            f"{options.area_error_tol:g}; {cause}), so the result is reported as not converged.",
            RuntimeWarning,
            stacklevel=2,
        )

    metrics = {
        "n_iterations": len(steps),
        "converged": converged,
        "stop_reason": stop_reason,
        "mean_area_error_pct": mean_error,
        "max_area_error_pct": max_error,
    }

    result = VoronoiCartogram(
        positions=field.get_points(),
        cells=cells,
        metrics=metrics,
        options=options,
        _source_gdf=gdf,
        convergence_history=steps,
        history=history_obj,
        _field=field,
        area_errors=area_errors,
        _weighted=weights is not None,
        premorph=morph_result,
        _resolution=resolution,
    )
    if morph_result is not None:
        morph_result._resolution = resolution
    warn_off_the_map(result.cells, resolution.crs)
    if landmarks is not None:
        result._source_landmarks = landmarks
        result._place_landmarks()

    degenerate = result.degenerate_cells
    if degenerate:
        shown = ", ".join(repr(label) for label in degenerate[:5])
        more = f" (+{len(degenerate) - 5} more)" if len(degenerate) > 5 else ""
        warnings.warn(
            f"{len(degenerate)} Voronoi cell(s) collapsed to a point / zero area: "
            f"{shown}{more}. They count as -100% area error and are omitted from "
            f"plots. Such a cell holds no land "
            f"(see VoronoiCartogram.degenerate_cells).",
            RuntimeWarning,
            stacklevel=2,
        )

    return result
