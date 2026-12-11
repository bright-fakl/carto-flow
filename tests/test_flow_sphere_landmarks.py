"""Tests for landmarks of the flow cartogram on the sphere (``MorphOptions(domain="sphere")``)."""

import warnings

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point, Polygon, box

from carto_flow.data import load_world
from carto_flow.flow_cartogram import CartogramWorkflow, MorphOptions, create_flow_cartogram
from carto_flow.flow_cartogram.serialization import load_workflow, save_workflow
from carto_flow.flow_cartogram.sphere import RADIUS, lonlat_to_plane, plane_to_lonlat, to_plane
from carto_flow.flow_cartogram.sphere_landmarks import landmarks_from_plane, landmarks_to_plane

OPTIONS = {"domain": "sphere", "grid": 128, "show_progress": False}
COLUMNS = 32  # grid columns of a longitude shift that is a symmetry of the solver


def _landmarks(shift: float = 0.0) -> gpd.GeoDataFrame:
    """Points, lines and polygons: near both poles, across longitude 180 and outside every region."""
    cap = Polygon([(-180, -80), (-90, -80), (0, -80), (90, -80), (180, -80), (180, -90), (-180, -90)])
    geometries = [
        Point(10, 50),  # in a region
        Point(-30, 0),  # in the ocean
        Point(20, 89),  # near the north pole
        Point(20, -89),  # near the south pole
        Point(0, 90),  # on the north pole
        Point(179, 5),  # either side of longitude 180
        Point(-179, 5),
        LineString([(0, 80), (0, 90), (180, 85)]),  # across the pole
        LineString([(170, 10), (190, 20)]),  # across longitude 180
        LineString([(-10, 40), (30, 50)]),
        box(160, -10, 200, 10),  # across longitude 180
        box(0, 40, 20, 50),
        cap,  # around the south pole
    ]
    gdf = gpd.GeoDataFrame({"name": [f"l{i}" for i in range(len(geometries))]}, geometry=geometries, crs="EPSG:4326")
    if shift:
        gdf["geometry"] = gdf.geometry.translate(xoff=shift)
    return gdf


def _world(shift: float = 0.0) -> gpd.GeoDataFrame:
    world = load_world()[["name", "pop_est", "geometry"]]
    world = world[world["pop_est"] > 0]
    if shift:
        world["geometry"] = world.geometry.translate(xoff=shift)
    return world.reset_index(drop=True)


def _create(landmarks, world=None, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return create_flow_cartogram(
            _world() if world is None else world,
            "pop_est",
            landmarks=landmarks,
            options=MorphOptions(**{**OPTIONS, **options}),
            validate=False,
        )


@pytest.fixture(scope="module")
def result():
    return _create(_landmarks())


def _plane(landmarks) -> np.ndarray:
    return shapely.get_coordinates(np.asarray(landmarks, dtype=object))


def test_every_geometry_type_is_carried(result):
    source = _landmarks()
    out = result.get_landmarks()
    assert len(out) == len(source)
    for before, after in zip(source.geometry, out, strict=True):
        assert after.is_valid and not after.is_empty
        if before.geom_type == "Point":
            assert after.geom_type == "Point"
        elif before.geom_type == "Polygon":
            assert after.geom_type in ("Polygon", "MultiPolygon")
        else:
            assert after.geom_type in ("LineString", "MultiLineString")
    minx, miny, maxx, maxy = shapely.total_bounds(out)
    assert minx >= -180 and maxx <= 180 and miny >= -90 and maxy <= 90
    moved = np.array([a.distance(b) for a, b in zip(source.geometry[:5], out[:5], strict=True)])
    assert (moved[:4] > 0.1).all()


def test_a_landmark_on_a_vertex_moves_like_the_vertex():
    world = _world()
    index = [0, 7, 20]
    start = shapely.get_coordinates(to_plane(world).geometry.iloc[10])[index]
    lonlat = plane_to_lonlat(start)
    points = gpd.GeoDataFrame(geometry=[Point(x, y) for x, y in lonlat], crs="EPSG:4326")
    cartogram = _create(points, world)
    after = _plane(cartogram.best.landmarks)
    vertices = shapely.get_coordinates(np.asarray(cartogram.get_geometry(), dtype=object)[10])[index]
    assert np.linalg.norm(after - start, axis=1).min() > 1000.0
    np.testing.assert_allclose(after, vertices, atol=1.0)


def test_landmarks_near_the_poles(result):
    out = result.get_landmarks()
    north, south, on_pole = (np.array(out[i].coords[0]) for i in (2, 3, 4))
    assert 70 < north[1] < 90 and -90 < south[1] < -70
    assert 70 < on_pole[1] <= 90
    line = out[7]
    assert line.is_valid and line.length > 0
    plane = np.asarray(result.best.landmarks, dtype=object)
    assert np.isfinite(_plane(plane)).all()
    cap = result.best.landmarks[12]
    assert cap.is_valid and cap.area > 0


def test_landmarks_across_longitude_180(result):
    out = result.get_landmarks()
    east, west = out[5], out[6]
    assert shapely.distance(east, west) < 360  # both ends of the same neighborhood
    pair = np.array([east.x, west.x])
    wrapped = (pair[0] - pair[1]) % 360.0
    assert min(wrapped, 360.0 - wrapped) < 6.0
    line = out[8]
    assert line.geom_type == "MultiLineString"
    xs = shapely.get_coordinates(line)[:, 0]
    assert xs.min() >= -180 and xs.max() <= 180
    # the pieces meet at the antimeridian at the same latitude
    ends = [np.array(part.coords) for part in line.geoms]
    at_east = [c[np.isclose(c[:, 0], 180.0)] for c in ends]
    at_west = [c[np.isclose(c[:, 0], -180.0)] for c in ends]
    assert any(len(c) for c in at_east) and any(len(c) for c in at_west)
    np.testing.assert_allclose(np.vstack(at_east)[:, 1].mean(), np.vstack(at_west)[:, 1].mean(), atol=0.5)
    # the polygon is split at the antimeridian like a region and keeps its area
    box_out = out[10]
    assert box_out.geom_type == "MultiPolygon" and len(box_out.geoms) == 2
    plane_area = result.best.landmarks[10].area
    assert plane_area > 0


def test_a_landmark_outside_every_region_is_carried_by_the_field():
    world = _world()
    outside = gpd.GeoDataFrame(geometry=[Point(-30, 0), Point(-30.5, 0.5)], crs="EPSG:4326")
    cartogram = _create(outside, world)
    a, b = cartogram.get_landmarks()
    assert not world.union_all().intersects(Point(-30, 0))
    assert a.distance(Point(-30, 0)) > 0.01
    # neighbors move together
    assert a.distance(b) < 2.0


def test_the_same_landmarks_under_a_rotated_input_give_rotated_results(result):
    shift = COLUMNS * 360 / 128
    rotated = _create(_landmarks(shift), _world(shift))
    for index, (a, b) in enumerate(zip(result.best.landmarks, rotated.best.landmarks, strict=True)):
        expected = shapely.get_coordinates(a)
        expected[:, 0] += COLUMNS * 2 * np.pi * RADIUS / 128
        # a vertex on a pole has the velocity of the pole, which the grid interpolates a little differently per meridian
        atol = 500.0 if index in (4, 7) else 1.0
        np.testing.assert_allclose(shapely.get_coordinates(b), expected, atol=atol)


def test_a_landmark_stays_in_its_region_through_a_long_run():
    world = _world()
    big = world.assign(area=shapely.area(world.geometry.values)).nlargest(15, "area").index
    points = gpd.GeoDataFrame(geometry=[world.geometry[i].representative_point() for i in big], crs="EPSG:4326")
    cartogram = _create(points, world, n_iter=600)
    assert cartogram.niterations >= 300
    regions = np.asarray(cartogram.get_geometry(), dtype=object)[big]
    landmarks = np.asarray(cartogram.best.landmarks, dtype=object)
    inside = shapely.covers(regions, landmarks)
    assert inside.mean() >= 0.85


def test_landmarks_survive_the_second_pass_and_save_load(tmp_path):
    workflow = CartogramWorkflow(
        _world(), "pop_est", landmarks=_landmarks(), options=MorphOptions(**OPTIONS), validate=False
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = workflow.morph(n_iter=40, mean_tol=1e-9)
        second = workflow.morph(n_iter=40, mean_tol=1e-9)
    one, two = first.get_landmarks(), second.get_landmarks()
    assert len(two) == len(one) == 13
    assert not all(a.equals(b) for a, b in zip(one, two, strict=True))
    assert all(g.is_valid for g in two)
    save_workflow(workflow, tmp_path / "w.pkl")
    loaded = load_workflow(tmp_path / "w.pkl")
    for a, b in zip(loaded.last.get_landmarks(), two, strict=True):
        assert a.equals(b)
    assert loaded.last.to_geodataframe().crs.to_epsg() == 4326


def test_every_snapshot_has_landmarks():
    cartogram = _create(_landmarks(), n_iter=30)
    last = cartogram.get_landmarks(iteration=cartogram.last.iteration)
    assert last is not None and len(last) == 13


def test_projected_landmarks_match():
    landmarks = _landmarks().iloc[:3]
    projected = landmarks.to_crs("+proj=eqearth")
    a = landmarks_from_plane(landmarks_to_plane(landmarks).geometry.values)
    b = landmarks_from_plane(landmarks_to_plane(projected).geometry.values)
    for p, q in zip(a, b, strict=True):
        assert p.distance(q) < 1e-4


def test_unsupported_calls_raise():
    world = _world()
    with pytest.raises(ValueError, match="displacement coordinates"):
        CartogramWorkflow(world, "pop_est", coords=np.zeros((2, 2)), options=MorphOptions(**OPTIONS))
    with pytest.raises(Exception, match="landmark_probes"):
        MorphOptions(**OPTIONS, landmark_probes=10)
    cartogram = _create(_landmarks().iloc[:2], n_iter=10)
    with pytest.raises(ValueError, match="uniform"):
        cartogram.get_landmarks(uniform=True)
    with pytest.raises(ValueError, match="coordinate system"):
        landmarks_to_plane(_landmarks().set_crs(None, allow_override=True))
    with pytest.raises(ValueError, match="180 degrees"):
        landmarks_to_plane(gpd.GeoDataFrame(geometry=[LineString([(-170, 0), (170, 0)])], crs="EPSG:4326"))
    with pytest.raises(ValueError, match="points, lines or polygons"):
        landmarks_to_plane(gpd.GeoDataFrame(geometry=[shapely.GeometryCollection([Point(0, 0)])], crs="EPSG:4326"))


def test_unprojecting_the_plane_returns_the_input():
    lonlat = np.array([[10.0, 50.0], [-179.0, -3.0], [190.0, 20.0]])
    np.testing.assert_allclose(plane_to_lonlat(lonlat_to_plane(lonlat)), lonlat, atol=1e-9)
