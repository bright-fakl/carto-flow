"""Tests for compact_coverage."""

import dataclasses
import warnings
from collections import defaultdict
from itertools import pairwise

import geopandas as gpd
import numpy as np
import pytest
import shapely
import shapely.affinity
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box

from carto_flow import compact_coverage
from carto_flow._map import read_polygons
from carto_flow.compaction import _kernels, api, islands, solver
from carto_flow.compaction import problem as problem_module
from carto_flow.compaction.engine import _outline_segments, compact
from carto_flow.compaction.mesh import (
    _crossing_segments,
    _edge_counts,
    _turned_over,
    build_mesh,
    coast_share,
    joined_rings,
    mesh_from_rings,
    resample_arcs,
)
from carto_flow.compaction.problem import Problem
from carto_flow.compaction.solver import percentile95
from carto_flow.data import load_us_census
from carto_flow.flow_cartogram import CartogramWorkflow, MorphOptions, create_flow_cartogram
from carto_flow.geo_utils import repair_polygons

S = 1000.0


def frame(geometries, **columns):
    return gpd.GeoDataFrame(columns, geometry=list(geometries), crs="EPSG:3857")


def compactness(geometries):
    g = np.asarray(geometries, dtype=object)
    return 4 * np.pi * shapely.area(g) / shapely.length(g) ** 2


def check_coverage(result, areas):
    """Valid polygons without overlaps, with the wanted areas."""
    g = np.asarray(result.geometry.values, dtype=object)
    assert shapely.is_valid(g).all()
    np.testing.assert_allclose(shapely.area(g), areas, rtol=1e-4)
    assert shapely.area(g).sum() - shapely.union_all(g).area <= 1e-6 * shapely.area(g).sum()


def irregular_coverage():
    """Four square regions with wavy shared borders."""
    t = np.linspace(0, 2 * S, 81)
    wave = 80 * np.sin(2 * np.pi * t / S)  # zero where the two borders cross
    vertical = LineString(np.column_stack([S + wave, t]))
    horizontal = LineString(np.column_stack([t, S + wave]))
    lines = shapely.union_all([vertical, horizontal, box(0, 0, 2 * S, 2 * S).boundary])
    return list(shapely.get_parts(shapely.polygonize(shapely.get_parts(lines))))


def noded(polygons):
    """The polygons with a vertex wherever a neighbor has one on their boundary, so that they form a coverage."""
    lines = shapely.union_all([p.boundary for p in polygons])
    pieces = list(shapely.get_parts(shapely.polygonize(shapely.get_parts(lines))))
    return [next(q for q in pieces if q.equals(p)) for p in polygons]


def brick_wall():
    """Three rows of rectangles, the middle row offset: every inner junction is a T of three regions."""
    rows = [[0, 1, 2, 3], [0, 1.5, 3], [0, 1, 2, 3]]
    return noded([box(a * S, j * S, b * S, (j + 1) * S) for j, xs in enumerate(rows) for a, b in pairwise(xs)])


def shifted_squares(d):
    """Two rows of two squares, the upper row shifted by d: a border of length d between regions 1 and 2."""
    return noded([box(0, 0, S, S), box(S, 0, 2 * S, S), box(0, S, S + d, 2 * S), box(S + d, S, 2 * S, 2 * S)])


def sawtooth_coast(teeth=5, depth=1.0):
    """Two rows of three squares; the bottom middle one (the last region) has a sawtooth coast of 2 * teeth edges."""
    saw = [(S * (2 - k / (2 * teeth)), -depth * S * (k % 2)) for k in range(2 * teeth + 1)]
    squares = [box(i * S, j * S, (i + 1) * S, (j + 1) * S) for j in (0, 1) for i in range(3) if (i, j) != (1, 0)]
    return noded([*squares, Polygon([(S, S), (2 * S, S), *saw])])


def coast_length(geometries):
    g = np.asarray(geometries, dtype=object)
    return coast_share(read_polygons(g)) * shapely.length(g)


def border_length(result):
    g = np.asarray(result.geometry.values, dtype=object)
    return (shapely.length(g).sum() - shapely.union_all(g).length) / 2


def neighbor_pairs(result, minimum=1.0):
    g = list(result.geometry)
    return {(j, i) for i in range(len(g)) for j in range(i) if g[i].intersection(g[j]).length > minimum}


def inner_junction_angles(geometries, reach=0.04 * S):
    """The three angles at every point where three regions meet away from the coast, in degrees."""
    g = list(geometries)
    coast = shapely.union_all(g).boundary
    directions = defaultdict(list)
    for i in range(len(g)):
        for j in range(i):
            for line in shapely.get_parts(shapely.line_merge(g[i].boundary.intersection(g[j].boundary))):
                if line.geom_type != "LineString" or line.length < 2 * reach:
                    continue
                c = np.asarray(line.coords)
                for end, at in ((c[0], reach), (c[-1], line.length - reach)):
                    directions[tuple(end)].append(np.asarray(line.interpolate(at).coords[0]) - end)
    angles = []
    for end, vectors in directions.items():
        if len(vectors) != 3 or coast.distance(shapely.Point(end)) < 1e-6 * S:
            continue
        a = np.sort([np.arctan2(v[1], v[0]) for v in vectors])
        angles.append(np.degrees(np.diff(np.append(a, a[0] + 2 * np.pi))))
    return np.asarray(angles)


def test_square_becomes_round():
    gdf = frame([box(0, 0, S, S)])
    result = compact_coverage(gdf, strength=1.0, coast_pull=0.0).geometries
    check_coverage(result, [S * S])
    assert compactness(result.geometry)[0] > 0.99


def test_areas_held_and_regions_more_compact():
    geoms = irregular_coverage()
    assert len(geoms) == 4
    gdf = frame(geoms)
    result = compact_coverage(gdf).geometries
    check_coverage(result, gdf.area.values)
    assert compactness(result.geometry).mean() > compactness(gdf.geometry).mean() + 0.05


def test_output_keeps_index_columns_and_crs():
    gdf = frame([box(0, 0, S, S), box(S, 0, 2 * S, S)], value=[1, 2])
    gdf.index = ["west", "east"]
    original = gdf.geometry.copy()
    result = compact_coverage(gdf).geometries
    assert list(result.index) == ["west", "east"]
    assert list(result.columns) == list(gdf.columns)
    assert result.crs == gdf.crs
    assert gdf.geometry.equals(original)  # the input is not changed


def test_neighbors_still_share_their_border():
    gdf = frame([box(0, 0, S, S), box(S, 0, 2 * S, S)])
    result = compact_coverage(gdf).geometries
    a, b = result.geometry
    assert a.intersection(b).length > 0.5 * S


def test_is_deterministic():
    gdf = frame(irregular_coverage())
    first, second = compact_coverage(gdf).geometries, compact_coverage(gdf).geometries
    assert shapely.equals_exact(first.geometry.values, second.geometry.values).all()


def test_strength_controls_compaction():
    gdf = frame([box(0, 0, 3 * S, S)])
    values = [
        compactness(compact_coverage(gdf, strength=s, coast_pull=0.0).geometries.geometry)[0] for s in (0.05, 0.3, 0.95)
    ]
    assert values[0] < values[1] < values[2]


def test_coast_pull_keeps_outline():
    gdf = frame([box(0, 0, 3 * S, S)])

    def moved(pull):
        result = compact_coverage(gdf, coast_pull=pull).geometries
        return result.geometry[0].symmetric_difference(gdf.geometry[0]).area

    assert moved(0.95) < moved(0.6) < moved(0.0)


@pytest.mark.parametrize("pull", [0.3, 0.6, 0.85])
def test_coast_pull_is_about_the_share_of_a_broad_bulge_that_survives(pull):
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    radius = S * (1 + 0.05 * np.cos(4 * t))
    gdf = frame([Polygon(np.column_stack([radius * np.cos(t), radius * np.sin(t)]))])
    ring = shapely.get_coordinates(compact_coverage(gdf, strength=1.0, coast_pull=pull).geometries.geometry[0])[:-1]
    # the amplitude of the four waves around the center, from the boundary
    xy = shapely.get_coordinates(shapely.segmentize(shapely.LinearRing(ring), S / 100))[:-1]
    xy = xy - np.array(shapely.Polygon(ring).centroid.coords[0])
    angle = np.arctan2(xy[:, 1], xy[:, 0])
    design = np.column_stack([np.ones(len(xy)), np.cos(4 * angle), np.sin(4 * angle)])
    weights = np.abs(np.angle(np.exp(1j * (np.roll(angle, -1) - np.roll(angle, 1))))) / 2
    fit = np.linalg.lstsq(design * weights[:, None] ** 0.5, np.hypot(*xy.T) * weights**0.5, rcond=None)[0]
    assert np.hypot(*fit[1:]) / (0.05 * S) == pytest.approx(pull, abs=0.07)


def test_coast_weight_is_not_accepted():
    with pytest.raises(TypeError, match="coast_weight"):
        compact_coverage(frame([box(0, 0, S, S)]), coast_weight=30.0)
    with pytest.raises(TypeError, match="positional"):
        compact_coverage(frame([box(0, 0, S, S)]), 0.3, 30.0)


@pytest.fixture(scope="module")
def stopped_flow():
    """A workflow whose flow cartogram stops long before it reaches its areas."""
    gdf = frame([box(i * S, 0, (i + 1) * S, S) for i in range(3)], v=[1.0, 1.4, 1.0])
    workflow = CartogramWorkflow(gdf, "v", options=MorphOptions(n_iter=3, show_progress=False))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        workflow.morph()
    return workflow


def test_a_flow_result_is_compacted_to_the_areas_it_aims_at(stopped_flow):
    flow = stopped_flow.last
    reached = flow.to_geodataframe().area.values
    aimed = flow.to_geodataframe().v.values / 3.4 * reached.sum()
    assert np.abs(reached / aimed - 1).max() > 0.02
    for given in (flow, stopped_flow):
        np.testing.assert_allclose(compact_coverage(given).target_areas, aimed)
    np.testing.assert_allclose(compact_coverage(flow).geometries.area, aimed, rtol=1e-4)
    # given values replace them, and the table of the result keeps the areas that were reached
    np.testing.assert_allclose(compact_coverage(flow, target_areas=[1, 1, 1]).target_areas, reached.sum() / 3)
    np.testing.assert_allclose(compact_coverage(flow.to_geodataframe()).target_areas, reached)


def test_a_flow_result_without_values_keeps_its_areas(stopped_flow):
    unmorphed = stopped_flow[0]
    np.testing.assert_allclose(compact_coverage(unmorphed).target_areas, unmorphed.to_geodataframe().area)
    flow = stopped_flow.last
    for column in (None, "gone"):
        bare = dataclasses.replace(flow, _value_column=column)
        np.testing.assert_allclose(compact_coverage(bare).target_areas, flow.to_geodataframe().area)


def test_a_flow_result_with_a_zero_value(stopped_flow):
    source = stopped_flow.last._source_gdf.assign(v=[1.0, 0.0, 1.0])
    bare = dataclasses.replace(stopped_flow.last, _source_gdf=source)
    result = compact_coverage(bare)
    assert result.target_areas[1] == 0
    assert result.target_areas[0] == pytest.approx(result.target_areas[2])


def test_a_flow_result_far_from_its_targets_warns_about_the_flow_run(stopped_flow):
    source = stopped_flow.last._source_gdf.assign(v=[1.0, 5.0, 1.0])
    bare = dataclasses.replace(stopped_flow.last, _source_gdf=source)
    with pytest.warns(UserWarning, match="flow cartogram left 3 of 3 regions") as caught:
        compact_coverage(bare)
    assert not any("target_areas" in str(w.message) for w in caught)
    # values that are passed are named as such, also for a result
    with pytest.warns(UserWarning, match="target_areas changes the area"):
        compact_coverage(bare, target_areas=[1.0, 5.0, 1.0])


def test_a_diverging_area_projection_is_refused():
    mesh = build_mesh(read_polygons([box(0, 0, S, S)]))
    areas = np.asarray([S * S])
    problem = Problem(mesh, areas, mesh.X, mesh.outline, _outline_segments(mesh, areas), 0.3, 30.0, 1.0)
    none = np.zeros(0, np.int64)
    prepared = problem.prepare(mesh.X, np.full(len(mesh.X), np.inf), (none, none, none, np.zeros(0)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        near = problem.project(mesh.X, 1.01 * areas, prepared)
        # the first correction overshoots to a larger error than at the start
        far = problem.project(mesh.X, 100 * areas, prepared)
        # later corrections that fail are dropped, so the result is never further from the target than the start
        for factor in (1e-6, 2.0, 4.0, 10.0, 1e4):
            result = problem.project(mesh.X, factor * areas, prepared)
            assert np.isnan(result).all() or abs(problem.part_area(result)[0] / (factor * S * S) - 1) < abs(
                1 / factor - 1
            )
    np.testing.assert_allclose(problem.part_area(near), 1.01 * areas, rtol=1e-6)
    assert np.isnan(far).all()


def test_soap_bubbles_meet_at_120_degrees():
    # without the pulls toward the input, three walls meet at 120 degrees as in a cluster of soap bubbles
    gdf = frame(brick_wall())
    result = compact_coverage(gdf, strength=1.0, coast_pull=0.0).geometries
    check_coverage(result, gdf.area.values)
    angles = inner_junction_angles(result.geometry)
    assert len(angles) == 6
    assert np.abs(angles - 120).max() < 5


def test_adhesion_lengthens_shared_borders():
    gdf = frame(brick_wall())
    lengths = [
        border_length(compact_coverage(gdf, strength=1.0, coast_pull=0.0, adhesion=a).geometries)
        for a in (-1, -0.5, 0, 0.5, 1)
    ]
    assert all(a < b for a, b in pairwise(lengths))


def test_border_cost(monkeypatch):
    # a shared border counts 1 - 0.8 * adhesion times, a coast once
    costs = []
    real = api.compact

    def spy(*args, **kwargs):
        costs.append(args[4])
        return real(*args, **kwargs)

    monkeypatch.setattr(api, "compact", spy)
    gdf = frame([box(0, 0, S, S), box(S, 0, 2 * S, S)])
    for a in (-1.0, -0.5, 0.0, 0.5, 1.0):
        compact_coverage(gdf, adhesion=a)
    np.testing.assert_allclose(costs, [1.8, 1.4, 1.0, 0.6, 0.2])
    assert costs[2] == 1.0  # the default is exactly the cost of a coast
    # the problem of a step weighs each of the two ring edges of a shared border by half the cost
    mesh = build_mesh(read_polygons(gdf.geometry))
    targets = gdf.area.values
    for cost in (1.8, 1.0, 0.2):
        problem = Problem(mesh, targets, mesh.X, mesh.outline, _outline_segments(mesh, targets), 0.3, 30.0, cost)
        assert set(problem.tension[problem.shared]) == {cost / 2}
        assert set(problem.tension[~problem.shared]) == {1.0}


def test_coast_floor_keeps_coast():
    # tension shortens the sawtooth coast of the last region; the floor q * f * 2 * sqrt(pi * area) pulls it back
    gdf = frame(sawtooth_coast())
    areas = gdf.area.values
    disk = 2 * np.sqrt(np.pi * areas)
    share = coast_share(read_polygons(gdf.geometry))
    results = {
        q: compact_coverage(gdf, strength=1.0, coast_pull=0.0, coast_floor=q).geometries for q in (0.0, 0.25, 0.5, 1.0)
    }
    coast = {q: coast_length(r.geometry) for q, r in results.items()}
    assert coast[0.0][-1] < 0.5 * share[-1] * disk[-1]  # without the floor, the coast ends below the floor of q = 0.5
    for q in (0.25, 0.5):
        assert (coast[q] >= 0.9 * q * share * disk).all()
    assert coast[1.0][-1] > 1.2 * coast[0.0][-1]
    shares = [coast_share(read_polygons(r.geometry))[-1] for r in results.values()]
    assert all(a <= b for a, b in pairwise(shares))
    check_coverage(results[1.0], areas)


def test_inactive_coast_floor_changes_nothing():
    # at q = 0.25 every region keeps more coast than its floor, so the floor never acts
    gdf = frame(sawtooth_coast())
    off = compact_coverage(gdf, strength=1.0, coast_pull=0.0).geometries
    for q in (0.0, 0.25):
        result = compact_coverage(gdf, strength=1.0, coast_pull=0.0, coast_floor=q).geometries
        assert shapely.equals_exact(off.geometry.values, result.geometry.values, tolerance=0).all()


def test_coast_floor_is_deterministic():
    gdf = frame(sawtooth_coast())
    first, second = (compact_coverage(gdf, strength=1.0, coast_pull=0.0, coast_floor=0.75).geometries for _ in range(2))
    assert shapely.equals_exact(first.geometry.values, second.geometry.values, tolerance=0).all()


def test_coast_floor_gradient():
    # central differences of the floor penalty and of the whole energy, with half of the regions below their floor
    gdf = frame(sawtooth_coast())
    geometries = list(gdf.geometry)
    mesh = build_mesh(read_polygons(geometries))
    targets = gdf.area.values
    rng = np.random.default_rng(0)
    floor = np.ones(len(targets))
    problem = Problem(
        mesh, targets, mesh.X, mesh.outline, _outline_segments(mesh, targets), 1.0, 3.0, 1.0, coast_floor=floor
    )
    X = mesh.X + 0.05 * problem.h * rng.standard_normal(mesh.X.shape)

    def penalty(X):
        args = (problem.ei, problem.ej, problem.coast_edge, problem.edge_region, problem.floor, problem.island_coast)
        return _kernels.floor_energy(X, *args, problem.strength / problem.norm)

    coast = penalty(X)[2]
    problem.floor = np.where(np.arange(len(coast)) % 2 == 0, 1.3 * coast, 0.7 * coast)
    gradient, total_gradient = penalty(X)[1], problem.energy(X)[1]
    assert np.abs(gradient).max() > 0
    eps = 1e-4 * problem.h
    for v in rng.choice(len(X), 60, replace=False):
        for c in range(2):
            plus, minus = X.copy(), X.copy()
            plus[v, c] += eps
            minus[v, c] -= eps
            numeric = (penalty(plus)[0] - penalty(minus)[0]) / (2 * eps)
            assert numeric == pytest.approx(gradient[v, c], abs=1e-6 * np.abs(gradient).max())
            numeric = (problem.energy(plus)[0] - problem.energy(minus)[0]) / (2 * eps)
            assert numeric == pytest.approx(total_gradient[v, c], abs=1e-5 * np.abs(total_gradient).max())


def test_coast_is_measured_between_the_vertices():
    # a square with a bay; moving the vertices of the bay along the coast to its mouth leaves a straight line across it
    bay = Polygon([(0, 0), (S, 0), (S, S), (0.6 * S, S), (0.5 * S, 0.6 * S), (0.4 * S, S), (0, S)])
    mesh = build_mesh(read_polygons([bay]))
    args = (np.asarray([bay.area]), mesh.X, mesh.outline, _outline_segments(mesh, np.asarray([bay.area])), 0.3)
    problem, free = Problem(mesh, *args, 30.0, 1.0), Problem(mesh, *args, 0.0, 1.0)
    X = mesh.X.copy()
    inside = (X[:, 1] < S - 1e-6) & (np.abs(X[:, 0] - 0.5 * S) < 0.15 * S) & (X[:, 1] > 0.5 * S)
    X[inside] = np.column_stack([np.where(X[inside, 0] < 0.5 * S, 0.4 * S, 0.6 * S), np.full(inside.sum(), S)])
    assert shapely.distance(shapely.points(X), bay.exterior).max() < 1e-6 * S  # every vertex is on the outline
    assert problem.energy(mesh.X)[0] == pytest.approx(free.energy(mesh.X)[0])
    assert problem.energy(X)[0] - free.energy(X)[0] > 1e-3
    # the long line across the bay is then measured at more points, once
    assert problem.refine_coast(X)
    assert not problem.refine_coast(X)
    assert problem.coast_stretches.max() > 1
    assert problem.energy(X)[0] - free.energy(X)[0] > 1e-3


def arm_and_land(land=None, width=20, length=300):
    """A disk of diameter 200 with an arm toward +x, and optionally a second region that does not touch it."""
    disk = Point(0, 0).buffer(100, quad_segs=64)
    arm = disk.union(box(np.sqrt(100**2 - (width / 2) ** 2) - 1, -width / 2, 100 + length, width / 2))
    return frame([g.segmentize(3) for g in (arm, land) if g is not None])


def arm_loss(result, length=300):
    """Share of the length of the arm of the first region that is gone."""
    return (100 + length - result.geometry.iloc[0].bounds[2]) / length


def test_a_long_arm_is_kept():
    result = compact_coverage(arm_and_land(), strength=0.3).geometries
    assert arm_loss(result) < 0.1


@pytest.mark.parametrize("land", [box(150, 12, 400, 60), box(405, -90, 505, 90)], ids=["beside", "beyond"])
def test_lost_land_pulls_only_the_coast_of_its_own_landmass(land):
    # were the other land pulled toward the lost arm as well, it would bulge into it, and the arm would lose more
    result = compact_coverage(arm_and_land(land), strength=0.3).geometries
    assert arm_loss(result) < 0.08


def test_lost_land_energy():
    # two landmasses, one with a lake: the energy agrees with a direct computation, and so does its gradient
    geometries = [
        Polygon([(0, 0), (100, 0), (100, 100), (0, 100)], [[(30, 30), (30, 60), (60, 60), (60, 30)]]),
        box(100, 0, 200, 100),
        box(230, 0, 300, 100),
    ]
    mesh = build_mesh(read_polygons(geometries))
    areas = shapely.area(geometries)
    outline = _outline_segments(mesh, areas)
    problem = Problem(mesh, areas, mesh.X, mesh.outline, outline, 0.3, 30.0, 1.0)
    rng = np.random.default_rng(0)
    # shrink every region toward its middle and roughen the boundary, so that points are covered and uncovered
    middle = np.where(mesh.X[:, :1] < 215, [100.0, 50.0], [265.0, 50.0])
    X = middle + 0.9 * (mesh.X - middle) + 0.05 * problem.h * rng.standard_normal(mesh.X.shape)

    def lost(X):
        return _kernels.lost_land_energy(
            X,
            problem.land_a,
            problem.land_b,
            problem.land_start,
            outline.points,
            outline.land,
            outline.weights,
            np.full(len(outline.points), -1),
        )

    land = defaultdict(list)
    for _, part, ids in mesh.rings:
        land[mesh.part_land[part]].append(Polygon(X[ids]))
    # exterior rings run counterclockwise and holes clockwise
    land = {
        k: shapely.union_all([p for p in v if p.exterior.is_ccw]).difference(
            shapely.union_all([p for p in v if not p.exterior.is_ccw])
        )
        for k, v in land.items()
    }
    assert len(land) == 2
    expected = sum(
        w * shapely.distance(Point(p), land[k]) ** 2
        for p, w, k in zip(outline.points, outline.weights, outline.land, strict=True)
    )
    energy, gradient = lost(X)
    assert energy == pytest.approx(expected, rel=1e-9)
    assert energy > 0
    eps = 1e-5 * problem.h
    for v in rng.choice(len(X), 80, replace=False):
        for c in range(2):
            plus, minus = X.copy(), X.copy()
            plus[v, c] += eps
            minus[v, c] -= eps
            numeric = (lost(plus)[0] - lost(minus)[0]) / (2 * eps)
            assert numeric == pytest.approx(gradient[v, c], abs=1e-5 * np.abs(gradient).max())


def test_lost_land_is_continuous_where_a_point_is_uncovered():
    # the right side of a square moves past points that lie on it
    mesh = build_mesh(read_polygons([box(0, 0, S, S)]))
    problem = Problem(mesh, np.asarray([S * S]), mesh.X, mesh.outline, _outline_segments(mesh, [S * S]), 0.3, 30.0, 1.0)
    outline = problem.outline

    def energy(shift):
        X = mesh.X.copy()
        X[X[:, 0] > S - 1e-6, 0] += shift
        nearest = np.full(len(outline.points), -1)
        args = (problem.land_a, problem.land_b, problem.land_start, outline.points, outline.land, outline.weights)
        return _kernels.lost_land_energy(X, *args, nearest)[0]

    eps = 1e-6 * S
    assert energy(eps) < 1e-20  # covered, up to rounding
    assert 0 < energy(-eps) < 1e-8  # grows with the square of the distance
    assert energy(-2 * eps) == pytest.approx(4 * energy(-eps), rel=1e-3)


def test_release_cuts_short_borders():
    # the border between regions 1 and 2 is 0.1 times the square root of their areas long
    gdf = frame(shifted_squares(0.1 * S))
    kept = compact_coverage(gdf, release=0.05).geometries
    cut = compact_coverage(gdf, release=0.15).geometries
    check_coverage(cut, gdf.area.values)
    assert (1, 2) in neighbor_pairs(kept)
    assert neighbor_pairs(cut) == neighbor_pairs(kept) - {(1, 2)} | {(0, 3)}


@pytest.mark.parametrize("coast_pull, zipped", [(0.0, True), (0.6, False)])
def test_collapsed_arm_is_zipped_unless_the_pull_holds_it(coast_pull, zipped):
    # a spike into the water 1 % of the square root of the area wide, narrower than release / 2 of it
    w = 0.01 * S
    spike = Polygon([
        (0, 0),
        (S, 0),
        (S, 0.5 * (S - w)),
        (2 * S, 0.5 * (S - w)),
        (2 * S, 0.5 * (S + w)),
        (S, 0.5 * (S + w)),
        (S, S),
        (0, S),
    ])
    gdf = frame([spike, box(-S, 0, 0, S)])
    result = compact_coverage(gdf, coast_pull=coast_pull).geometries
    check_coverage(result, gdf.area.values)
    reach = result.geometry[0].bounds[2]
    assert reach < 1.3 * S if zipped else reach > 1.8 * S


def test_enclave():
    inner = box(S, S, 2 * S, 2 * S)
    gdf = frame([box(0, 0, 3 * S, 3 * S).difference(inner), inner])
    result = compact_coverage(gdf).geometries
    check_coverage(result, gdf.area.values)
    assert len(result.geometry[0].interiors) == 1


def test_islands_keep_their_shape():
    # below the floor: the square of a collapsed arm, 25 wide for a region of this size
    island = box(1.2 * S, 0, 1.22 * S, 0.02 * S)
    gdf = frame([MultiPolygon([box(0, 0, S, S), island]), box(0, S, S, 2 * S)])
    result = compact_coverage(gdf).geometries
    check_coverage(result, gdf.area.values)
    small = min(result.geometry[0].geoms, key=lambda p: p.area)
    moved = shapely.affinity.translate(small, *np.subtract(island.centroid.coords[0], small.centroid.coords[0]))
    assert shapely.equals_exact(moved.normalize(), island.normalize(), tolerance=1e-6)


@pytest.mark.parametrize(("side", "meshed"), [(0.024 * S, 1), (0.026 * S, 2)])
def test_a_detached_part_is_meshed_from_the_floor_on(side, meshed):
    # the floor is one area for the whole map: that of a square 0.025 * sqrt(mean region area) wide
    island = box(1.2 * S, 0, 1.2 * S + side, side)
    regions = [MultiPolygon([box(0, 0, S, S - side**2 / S), island]), box(0, S, S, 2 * S)]
    areas = shapely.area(regions)
    result = compact(read_polygons(regions), areas, 0.3, 30.0, 1.0, 0.05, False, 0.0)
    assert len({part for _, part, _ in result.rings}) == meshed + 1
    assert len(result.islands) == 2 - meshed


@pytest.mark.parametrize("value", ["500 m2", "0.0005 km2", 0.0005])
def test_small_parts_are_removed_and_their_area_stays_with_the_region(value):
    islands_ = [box(1.2 * S, 0, 1.2 * S + 20, 20), box(1.4 * S, 0, 1.4 * S + 40, 40)]
    gdf = frame([MultiPolygon([box(0, 0, S, S), *islands_]), box(0, S, S, 2 * S)])
    points = gpd.GeoDataFrame(geometry=[Point(1.2 * S + 10, 10)], crs=gdf.crs)
    result = compact_coverage(gdf, min_part_area=value, landmarks={"points": points})
    check_coverage(result.geometries, gdf.area.values)
    assert len(result.geometries.geometry[0].geoms) == 2  # 400 is below the limit of 500, 1600 is not
    assert result.landmarks["points"].geometry.intersects(result.geometries.geometry[0]).all()


def test_the_largest_part_of_a_region_is_never_removed():
    gdf = frame([MultiPolygon([box(0, 0, 100, 100), box(200, 0, 250, 50)]), box(400, 0, 500, 100)])
    result = compact_coverage(gdf, min_part_area="1 km2").geometries
    check_coverage(result, gdf.area.values)
    assert [len(shapely.get_parts(g)) for g in result.geometry] == [1, 1]


def test_parts_that_share_a_border_are_not_removed():
    ring = MultiPolygon([box(0, 0, S, S), box(2 * S, 0, 2 * S + 20, 20)])  # the second part borders the other region
    other = Polygon([(S, 0), (2 * S, 0), (2 * S, 20), (2 * S, S), (S, S)])
    result = compact_coverage(frame([ring, other]), min_part_area="1000 m2").geometries
    assert len(result.geometry[0].geoms) == 2


def test_a_limit_below_every_part_changes_nothing():
    gdf = frame([MultiPolygon([box(0, 0, S, S), box(1.2 * S, 0, 1.3 * S, 0.1 * S)]), box(0, S, S, 2 * S)])
    with_limit = compact_coverage(gdf, min_part_area="1 m2").geometries
    assert shapely.equals_exact(with_limit.geometry.values, compact_coverage(gdf).geometries.geometry.values, 0).all()


@pytest.mark.parametrize(
    ("value", "error"),
    [("100", ValueError), ("10 km", ValueError), (1.0, ValueError), (0, ValueError), (True, TypeError)],
)
def test_min_part_area_is_checked(value, error):
    with pytest.raises(error, match="min_part_area"):
        compact_coverage(frame([box(0, 0, S, S)]), min_part_area=value)


def test_an_area_needs_a_unit_of_length():
    with pytest.raises(ValueError, match="unit of length"):
        compact_coverage(gpd.GeoDataFrame(geometry=[box(0, 0, S, S)]), min_part_area="100 m2")


def test_warns_when_detached_parts_outnumber_the_regions():
    parts = [box(0, 0, S, S), box(2 * S, 0, 2.1 * S, 0.1 * S), box(3 * S, 0, 3.1 * S, 0.1 * S)]
    with pytest.warns(UserWarning, match="min_part_area"):
        compact_coverage(frame([MultiPolygon(parts)]))


def test_crowded_islands_do_not_overlap_or_enclose_water():
    # two columns of small islands just off the coast, closer to it and to each other than the usual water gap
    islands = [box(S + 0.5 + 12 * i, 45 * j + 5, S + 10.5 + 12 * i, 45 * j + 45) for j in range(20) for i in range(2)]
    gdf = frame([MultiPolygon([box(0, 0, S, S), *islands])])
    result = compact_coverage(gdf).geometries.geometry[0]
    assert result.is_valid
    parts = list(result.geoms)
    assert len(parts) == len(islands) + 1
    union = shapely.union_all(parts)
    assert union.area == pytest.approx(sum(p.area for p in parts), rel=1e-9)
    assert sum(len(p.interiors) for p in shapely.get_parts(union)) == 0
    distances = [parts[i].distance(parts[j]) for i in range(len(parts)) for j in range(i)]
    assert min(distances) > 0


def test_region_of_many_small_parts():
    gdf = frame([MultiPolygon([box(3 * i * S, 0, 3 * i * S + S, S) for i in range(150)])])
    result = compact_coverage(gdf).geometries
    check_coverage(result, gdf.area.values)


def test_target_areas():
    gdf = frame([box(0, 0, S, S), box(S, 0, 2 * S, S)], value=[1.0, 1.2])
    wanted = gdf.value / gdf.value.sum() * gdf.area.sum()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        by_column = compact_coverage(gdf, target_areas="value").geometries
        by_values = compact_coverage(gdf, target_areas=[10.0, 12.0]).geometries
    check_coverage(by_column, wanted)
    check_coverage(by_values, wanted)


def test_distant_target_areas_warn():
    gdf = frame([box(0, 0, S, S), box(S, 0, 2 * S, S)])
    with pytest.warns(UserWarning, match="factor of 1.5"):
        compact_coverage(gdf, target_areas=[1.0, 3.0])


def test_overlapping_input_warns():
    gdf = frame([box(0, 0, S, S), box(0.5 * S, 0, 1.5 * S, S)])
    with pytest.warns(UserWarning, match="overlaps"):
        compact_coverage(gdf)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"strength": 0.0}, "strength"),
        ({"strength": 1.5}, "strength"),
        ({"coast_pull": -0.1}, "coast_pull"),
        ({"coast_pull": 1.0}, "coast_pull"),
        ({"coast_pull": float("nan")}, "coast_pull"),
        ({"adhesion": 1.5}, "adhesion"),
        ({"adhesion": -1.5}, "adhesion"),
        ({"release": 0.005}, "release"),
        ({"release": 0.3}, "release"),
        ({"coast_floor": -0.1}, "coast_floor"),
        ({"coast_floor": 1.5}, "coast_floor"),
        ({"target_areas": [1.0]}, "one value per row"),
        ({"target_areas": [1.0, -1.0]}, "negative"),
        ({"target_areas": [0.0, 0.0]}, "at least one positive"),
        ({"target_areas": "missing"}, "not found"),
    ],
)
def test_bad_arguments(options, message):
    gdf = frame([box(0, 0, S, S), box(S, 0, 2 * S, S)])
    with pytest.raises(ValueError, match=message):
        compact_coverage(gdf, **options)


def test_non_polygon_input():
    with pytest.raises(ValueError, match="Polygon"):
        compact_coverage(frame([LineString([(0, 0), (S, S)])]))


def test_percentile95_is_numpy_percentile():
    rng = np.random.default_rng(0)
    for n in [*range(1, 60), 1000, 1241]:
        for values in (rng.random(n), np.round(rng.exponential(size=n), 1), np.repeat(rng.random(n // 2 + 1), 2)):
            assert percentile95(values) == np.percentile(values, 95)


def test_island_placement_matches_one_offset_at_a_time(monkeypatch):
    offsets = islands._search_offsets(3.0)
    island = Polygon([(0, 0), (10, 1), (4, 7)])
    shifted = islands._translated(island, offsets)
    for geometry, offset in zip(shifted, offsets, strict=True):
        expected = shapely.affinity.translate(island, *offset)
        assert np.array_equal(shapely.get_coordinates(geometry), shapely.get_coordinates(expected))
    # the crowded islands of test_crowded_islands_do_not_overlap_or_enclose_water, placed in batches and one by one
    parts = [box(S + 0.5 + 12 * i, 45 * j + 5, S + 10.5 + 12 * i, 45 * j + 45) for j in range(20) for i in range(2)]
    gdf = frame([MultiPolygon([box(0, 0, S, S), *parts])])
    batched = compact_coverage(gdf).geometries
    monkeypatch.setattr(islands, "_BATCH_ENDS", tuple(range(1, len(islands._search_offsets(1.0)))))
    single = compact_coverage(gdf).geometries
    assert shapely.equals_exact(batched.geometry.values, single.geometry.values, tolerance=0).all()


def test_a_result_is_compacted_as_its_table():
    first = compact_coverage(frame(irregular_coverage()), 0.3)
    passed = compact_coverage(first, 0.3)
    table = compact_coverage(first.to_geodataframe(), 0.3)
    assert all(a.equals_exact(b, 0) for a, b in zip(passed.geometries.geometry, table.geometries.geometry, strict=True))


def squares_below_a_wide_region(speck=None):
    """Two 1000 km squares below one wide region, with a triangle of side ``speck`` (meters) where the two meet the
    coast, as a second part of the first square."""
    size = 1e6
    s = speck or 1.4
    first = box(0, 0, size, size)
    if speck:
        first = MultiPolygon([first, Polygon([(size, 0), (size + s, 0), (size + s / 2, -s)])])
    return gpd.GeoDataFrame(
        geometry=[
            first,
            Polygon([(size, 0), (size + s, 0), (2 * size, 0), (2 * size, size), (size, size)]),
            Polygon([(0, size), (size, size), (2 * size, size), (2 * size, 2 * size), (0, 2 * size)]),
        ],
        crs="EPSG:6933",
    )


def moved_share(result, source):
    """Share of the area of each region's largest part that has moved."""

    def largest(g):
        return max(shapely.get_parts(g), key=lambda p: p.area)

    pairs = zip(result.geometry, source.geometry, strict=True)
    return [largest(a).symmetric_difference(largest(b)).area / largest(b).area for a, b in pairs]


@pytest.mark.parametrize("speck", [1.4, 100.0])
def test_a_tiny_part_on_the_coast_does_not_stop_the_compaction(speck):
    source = squares_below_a_wide_region(speck)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = compact_coverage(source, strength=0.8).to_geodataframe()
    # without the triangle the regions move by 0.080, 0.080 and 0.088
    assert np.all(np.array(moved_share(result, source)) > 0.075)
    assert shapely.is_valid(result.geometry.values).all()


def regions_at_a_short_border(length):
    """Three regions around a border of about ``length`` that all of them use."""
    a, b = (0, 0), (length, -0.4 * length)
    return gpd.GeoDataFrame(
        geometry=[
            Polygon([a, b, (100, 0), (100, 100), (0, 100)]),
            Polygon([(-100, 0), (-100, 100), (0, 100), a, b]),
            Polygon([(-100, -100), (-100, 0), b, a, (100, 0), (100, -100)]),
        ]
    )


@pytest.mark.parametrize("length", [1e-3, 0.1])
def test_a_very_short_border_does_not_stall_the_descent(length):
    source = regions_at_a_short_border(length)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the three polygons overlap in the tiny triangle at the border
        result = compact_coverage(source, strength=0.3, projection=None).to_geodataframe()
    changed = shapely.area(shapely.symmetric_difference(source.geometry.values, result.geometry.values))
    assert changed.sum() / source.area.sum() > 0.01  # a stalled descent leaves the input


def test_warns_when_a_very_short_border_stalls_the_descent(monkeypatch):
    # without tying features that almost touch together, the barrier of the short border refuses every step
    monkeypatch.setattr(solver._Safety, "near", lambda self: (*(p[:0] for p in self.pairs), self.distance[:0]))
    with pytest.warns(UserWarning, match=r"stopped early.*rows \[0, 1, 2\]"):
        compact_coverage(regions_at_a_short_border(1e-4), strength=0.3, projection=None)


@pytest.mark.parametrize("strength", [1e-3, 0.3, 1.0])
@pytest.mark.parametrize(
    "shape",
    [Point(0, 0).buffer(10, 64), box(0, 0, 10, 10)],
    ids=["disk", "square"],
)
def test_no_warning_when_there_is_nothing_left_to_gain(shape, strength):
    # no step lowers the energy of a shape that is already at its optimum, and nothing holds the descent back
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        compact_coverage(gpd.GeoDataFrame(geometry=[shape]), strength=strength, projection=None)


def test_warns_when_close_boundaries_block_every_step(monkeypatch):
    # without the second crossing test for very small rings, and without tying features that almost touch together,
    # the tiny triangle blocks the descent
    monkeypatch.setattr(solver, "SMALL_RING", 0.0)
    monkeypatch.setattr(solver._Safety, "near", lambda self: (*(p[:0] for p in self.pairs), self.distance[:0]))
    with pytest.warns(UserWarning, match=r"stopped early.*rows \[0, 1\]"):
        compact_coverage(squares_below_a_wide_region(1.4), strength=0.8)


@pytest.mark.parametrize(
    "step_of_point, step_of_far_end, unsafe",
    [
        ((0.0, 3.0), (0.0, 0.0), False),  # the point follows the near end; the far end of the long segment stays
        ((0.0, -3.0), (0.0, 0.0), True),  # the point moves toward the segment
        ((0.0, 3.0), (0.0, 200.0), True),  # the segment turns too much
    ],
)
def test_crossing_test_of_a_point_close_to_the_end_of_a_long_segment(step_of_point, step_of_far_end, unsafe):
    # a point 1 above a segment of length 100, at its near end, which moves up by 3
    X = np.array([[0.0, 1.0], [0.0, 0.0], [100.0, 0.0]])
    D = np.array([step_of_point, (0.0, 3.0), step_of_far_end])
    pair = np.array([0]), np.array([1]), np.array([2]), np.array([1.0])
    assert bool(_kernels.unsafe(D, X, *pair, np.array([True]))[0]) is unsafe
    if not unsafe:  # pairs that are not of a very small ring keep the simple test
        assert _kernels.unsafe(D, X, *pair, np.array([False]))[0] == 1


def test_a_vertex_next_to_the_end_of_a_shared_border_does_not_divide_it():
    """Two junctions closer than the tolerance of T-junctions: the border that ends at one of them stays shared."""
    x, y = S - 2.8e-7 * S, S + 2.8e-7 * S  # the second junction, a little off the first one at (S, S)
    below = Polygon([(0, 0), (2 * S, 0), (2 * S, S), (S, S), (0, S)])
    left = Polygon([(0, S), (S, S), (x, y), (S, 2 * S), (0, 2 * S)])
    right = Polygon([(S, S), (2 * S, S), (2 * S, 2 * S), (S, 2 * S), (x, y)])
    pos, rings = joined_rings(read_polygons([below, left, right]))
    coast = np.zeros(3)
    use = _edge_counts(rings)
    for region, _, ids in rings:
        for a, b in zip(ids, np.roll(ids, -1), strict=True):
            if use[(min(a, b), max(a, b))] == 1:
                coast[region] += np.linalg.norm(pos[b] - pos[a])
    np.testing.assert_allclose(coast, [4 * S, 2 * S, 2 * S], rtol=1e-6)


def test_coast_share_ignores_a_slight_overlap_of_neighbors():
    """Neighbors whose copies of a border differ slightly share that border: it is not coast."""
    left = box(0, 0, S, S)
    right = Polygon([(S - 1e-9 * S, 0), (2 * S, 0), (2 * S, S), (S - 1e-9 * S, S)])
    np.testing.assert_allclose(coast_share(read_polygons([left, right])), [0.75, 0.75])


def test_borders_that_cross_in_the_input_are_not_divided_ever_finer():
    """Two neighbors that overlap with crossing borders: the mesh keeps its spacing."""
    left = Polygon([(0, 0), (S, 0), (1.2 * S, S), (0, S)])
    right = Polygon([(S, 0), (2 * S, 0), (2 * S, S), (0.8 * S, S)])
    mesh = build_mesh(read_polygons([left, right]))
    assert len(mesh.X) < 500


def inlet_region():
    """A square into which a narrow winding inlet cuts from the top: straight chords of its two walls would cross."""
    y = np.linspace(S, 0.4 * S, 301)
    x = 0.5 * S + 40 * np.sin((S - y) / 10)
    walls = [np.column_stack([x + 2, y]), np.column_stack([x - 2, y])[::-1]]
    return Polygon(np.vstack([[(0, 0), (S, 0), (S, S)], *walls, [(0, S)]]))


def test_only_the_chords_that_cross_are_divided():
    region = inlet_region()
    mesh = build_mesh(read_polygons([region]))
    ids = mesh.rings[0][2]
    assert Polygon(mesh.X[ids]).is_valid
    # the whole coast is one arc: away from the inlet it keeps the mesh spacing
    edges = np.linalg.norm(mesh.X[np.roll(ids, -1)] - mesh.X[ids], axis=1)
    assert np.median(edges) > 0.5 * mesh.spacing
    assert len(ids) < 2 * region.length / mesh.spacing
    # the same when the arcs are divided again
    again, _, _ = resample_arcs(mesh, mesh.X.copy(), mesh.outline.copy())
    assert Polygon(again.X[again.rings[0][2]]).is_valid
    assert len(again.X) < 2 * region.length / mesh.spacing


def test_near_pairs_are_the_same_for_every_chunk_size(monkeypatch):
    mesh = build_mesh(read_polygons(irregular_coverage()))
    targets = shapely.area(np.asarray(irregular_coverage(), dtype=object))
    problem_ = Problem(mesh, targets, mesh.X, mesh.outline, _outline_segments(mesh, targets), 0.3, 30.0, 1.0)
    X, radius = mesh.X, 4 * mesh.spacing
    # every vertex against every edge
    a, b = problem_.ua, problem_.ub
    p, e = (k.ravel() for k in np.meshgrid(np.arange(len(X)), np.arange(len(a)), indexing="ij"))
    keep = (p != a[e]) & (p != b[e])
    p, e = p[keep], e[keep]
    keep = _kernels.pair_dist(X, p, a[e], b[e]) < radius
    expected = p[keep], a[e[keep]], b[e[keep]]
    assert len(expected[0]) > len(X)
    for chunk in (7, problem_module.PAIR_CHUNK):
        monkeypatch.setattr(problem_module, "PAIR_CHUNK", chunk)
        for found, wanted in zip(problem_.near_pairs(X, radius), expected, strict=True):
            np.testing.assert_array_equal(found, wanted)


def test_rings_that_touch_in_one_point_keep_their_arcs_when_divided_again():
    """Two regions that share only a corner, at which both closed coasts start."""
    squares = [box(0, 0, S, S), box(S, S, 1.5 * S, 1.5 * S)]
    mesh = build_mesh(read_polygons(squares))
    again, _, _ = resample_arcs(mesh, mesh.X.copy(), mesh.outline.copy())
    areas = [Polygon(again.X[ids]).area for *_, ids in again.rings]
    np.testing.assert_allclose(areas, [S**2, S**2 / 4], rtol=0.01)


def test_only_the_arcs_with_split_pieces_are_divided_again():
    region = inlet_region()
    mesh = build_mesh(read_polygons([region, box(2 * S, 0, 3 * S, S)]))
    assert mesh.split is not None
    again, _, _ = resample_arcs(mesh, mesh.X.copy(), mesh.outline.copy(), only=mesh.split)
    # the coast of the square has no split piece and keeps its vertices
    np.testing.assert_array_equal(again.X[again.rings[1][2]], mesh.X[mesh.rings[1][2]])


def test_crossing_segments_are_those_of_the_predicate():
    # random segments on a coarse grid, so that many share ends, touch or overlap
    A, B = np.random.default_rng(0).integers(0, 8, (2, 400, 2)).astype(float)
    B[(A == B).all(axis=1)] += 1
    segments = shapely.linestrings(np.stack([A, B], axis=1))
    expected = shapely.STRtree(segments).query(segments, predicate="crosses")
    found = _crossing_segments(A, B)
    assert set(zip(*map(np.ndarray.tolist, found), strict=True)) == set(zip(*expected.tolist(), strict=True))


def test_chords_that_turn_a_ring_over_are_found():
    # a sliver: three chords at equal distances run the other way around, two of them can also meet in one point
    X = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 2.0], [10.0, 1.0]])
    arcs, rings = [np.array([0, 1, 2, 3, 0])], [[(0, True)]]
    for chain in ([0, 0], [0, 3], [2, 1], [0, 0]), ([0, 0], [20, 2], [20, 2], [0, 0]):
        assert _turned_over(X, arcs, [np.array(chain, float)], rings) == {0}
    assert _turned_over(X, arcs, [X[arcs[0]]], rings) == set()


@pytest.mark.parametrize("zeros", [("Rhode Island", "Massachusetts", "New York", "Washington")])
def test_regions_with_target_zero_do_not_end_the_area_solve(zeros):
    states = load_us_census(level="state", contiguous_only=True)
    empty = states["State Name"].isin(zeros).to_numpy()
    values = np.where(empty, 0.0, states.geometry.area)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = compact_coverage(states, target_areas=values)
    assert np.abs(result.area_error_pct[~empty]).max() < 0.1


def test_regions_with_target_zero_miss_no_area_where_a_step_ends_on_a_new_mesh():
    # with these regions at zero, releases fail after a topology change, so a step ends without a descent of its own
    states = load_us_census(level="state", contiguous_only=True).to_crs(5070)
    empty = states["State Name"].isin(("Michigan", "Virginia", "Washington")).to_numpy()
    values = np.where(empty, 0.0, states.geometry.area)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = compact_coverage(states, target_areas=values)
    assert np.abs(result.area_error_pct[~empty]).max() < 0.1


def test_a_part_without_area_does_not_end_the_solve():
    square = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    flat = np.array([[20.0, 0.0], [22.0, 2.0], [22.0, 0.0], [20.0, 2.0]])  # its two loops enclose areas that cancel
    rings = [(0, 0, np.arange(4)), (1, 1, np.arange(4, 8)), (1, 2, np.arange(8, 12))]
    mesh, _ = mesh_from_rings(np.vstack([square, flat, 0.1 * square + [30.0, 0.0]]), rings, 2, 1.0, [])
    targets = np.array([100.0, 1.0])
    outline = _outline_segments(mesh, targets)
    vanishing = np.array([False, True])
    problem = Problem(mesh, targets, mesh.X.copy(), mesh.outline, outline, 0.3, 30.0, 1.0, vanishing=vanishing)
    assert (problem.Tp > 0).all()
    X = solver.solve(problem).X
    assert problem.part_area(X)[0] == pytest.approx(100.0, rel=1e-6)


def test_compaction_after_a_flow_cartogram_with_zero_values():
    states = load_us_census(level="state", contiguous_only=True, population=True)
    empty = states["State Name"].isin(("Rhode Island", "Massachusetts", "New York", "Washington")).to_numpy()
    states["value"] = np.where(empty, 0.0, states["Population"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        flow = create_flow_cartogram(states, "value", options=MorphOptions(show_progress=False)).to_geodataframe()
        # the regions with value zero are left as contorted slivers, and some are not valid polygons
        flow = flow.set_geometry(repair_polygons(flow.geometry.values), crs=states.crs)
        result = compact_coverage(flow, target_areas=states["value"].to_numpy())
        # merging the parts of the slivers, with the default targets
        merged = compact_coverage(flow, merge_parts=True)
    assert np.abs(result.area_error_pct[~empty]).max() < 0.1
    assert np.abs(merged.area_error_pct).max() < 0.1


def test_island_keeps_the_gap_it_had_to_another_region():
    # the island is closer to the other region than the usual water gap, 0.02 * sqrt(mean area)
    island = box(1.2 * S, 0, 1.22 * S, 0.02 * S)
    other = box(1.22 * S + 5, 0, 2.22 * S, S)
    gdf = frame([MultiPolygon([box(0, 0, S, S), island]), other])
    parts, neighbor = compact_coverage(gdf, strength=0.01).to_geodataframe().geometry
    small = min(parts.geoms, key=lambda p: p.area)
    assert small.distance(neighbor) >= 5 * (1 - 1e-6)
    assert small.distance(neighbor) < 0.02 * S
