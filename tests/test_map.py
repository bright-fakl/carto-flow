"""The internal map model: reading polygons, areas, borders, landmasses, crossings and views."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import MultiPolygon, Polygon, box

from carto_flow._map import SPHERE, Map, drawing_pieces, read, view
from carto_flow._map import sphere as surface
from carto_flow.data import load_us_census, load_world
from carto_flow.geo_utils.plane import RADIUS, to_plane
from carto_flow.geo_utils.sphere import wrap_longitudes

SPHERE_AREA = 4.0 * np.pi
TINY = Polygon([
    (38.00465589955672, -84.7644836341624),
    (38.00464836833983, -84.76448386071255),
    (38.004657122478726, -84.76448359533208),
])


def _frame(*geometries, crs=4326):
    return gpd.GeoDataFrame(geometry=list(geometries), crs=crs)


def _again(m: Map, crs=4326, computed=SPHERE) -> Map:
    return read(_frame(*view(m), crs=crs), computed)


def _assert_same_map(a: Map, b: Map) -> None:
    """The same borders, with the same regions on their sides, between points at the same positions."""
    assert len(a.points) == len(b.points)
    distance, number = cKDTree(b.points).query(a.points)
    assert distance.max() < 1e-9 * max(1.0, np.abs(a.points).max())

    def borders(m, renumber):
        return {
            (min(renumber[i], renumber[j]), max(renumber[i], renumber[j]))
            + ((left, right) if renumber[i] < renumber[j] else (right, left))
            for i, j, left, right in zip(*m.borders(), strict=True)
        }

    assert borders(a, number) == borders(b, np.arange(len(b.points)))
    np.testing.assert_allclose(a.areas(), b.areas(), rtol=1e-9, atol=1e-12)


def _turned(gdf, degrees):
    out = gdf.copy()
    out["geometry"] = [shapely.transform(g, lambda c: c + np.array([degrees, 0.0])) for g in gdf.geometry]
    return wrap_longitudes(out)


@pytest.fixture(scope="module")
def world():
    return load_world()


@pytest.mark.parametrize("degrees", [0.0, 37.0, -101.5, 180.0])
def test_world_read_view_read_gives_the_same_map(world, degrees):
    m = read(world if degrees == 0.0 else _turned(world, degrees), SPHERE)
    polygons = view(m)
    assert shapely.is_valid(polygons).all()
    _assert_same_map(m, _again(m))


@pytest.mark.parametrize("level", ["state", "county"])
def test_united_states_read_view_read_gives_the_same_map(level):
    data = load_us_census(population=True, level=level) if level == "county" else load_us_census(population=True)
    _assert_same_map(read(data, SPHERE), _again(read(data, SPHERE)))
    plane = read(data)
    _assert_same_map(plane, _again(plane, crs=data.crs, computed=None))


def test_input_points_are_the_points_of_the_map():
    data = load_us_census(population=True)
    m = read(data)
    np.testing.assert_array_equal(
        np.unique(m.points, axis=0), np.unique(shapely.get_coordinates(data.geometry), axis=0)
    )
    assert not m.added.any()
    np.testing.assert_allclose(m.areas(), data.area, rtol=1e-9)


def test_point_on_a_pole():
    wedges = _frame(*[Polygon([(0, 90), (lon, 60), (lon + 90, 60)]) for lon in (-180, -90, 0, 90)])
    m = read(wedges, SPHERE)
    assert (np.abs(surface.to_lonlat(m.points)[:, 1]) == 90.0).sum() == 1
    assert m.landmasses().tolist() == [0, 0, 0, 0]
    _assert_same_map(m, _again(m))


def test_cap_around_a_pole_and_the_rest_of_the_earth():
    cap, rest = box(-180, 60, 180, 90).segmentize(30), box(-180, -90, 180, 60).segmentize(30)
    m = read(_frame(cap, rest), SPHERE)
    np.testing.assert_allclose(m.areas().sum(), SPHERE_AREA)
    assert m.areas()[0] < m.areas()[1]
    # the cuts along longitude 180 and the poles are no borders
    lat = surface.to_lonlat(m.points)[:, 1]
    assert (np.abs(lat) < 89.0).all()
    _assert_same_map(m, _again(m))


def test_region_that_covers_the_whole_earth():
    m = read(_frame(box(-180, -90, 180, 90).segmentize(30)), SPHERE)
    assert m.everywhere.all()
    assert len(m.borders()[0]) == 0
    np.testing.assert_allclose(m.areas(), SPHERE_AREA)
    assert view(m)[0].bounds == (-180.0, -90.0, 180.0, 90.0)


def test_cut_at_180_joins_the_parts_of_a_region():
    both = MultiPolygon([box(170, 0, 180, 10), box(-180, 0, -170, 10)])
    m = read(_frame(both), SPHERE)
    assert len(m.polygon_region) == 1
    assert m.landmasses().tolist() == [0]
    _assert_same_map(m, _again(m))


def test_tiny_part_has_its_own_area():
    for part in (TINY, Polygon(TINY.exterior.coords[::-1])):
        m = read(_frame(part), SPHERE)
        np.testing.assert_allclose(m.areas() * RADIUS**2, 8.76e-6, rtol=1e-2)
        np.testing.assert_allclose(to_plane(_frame(part)).area, 8.76e-6, rtol=1e-2)


def test_ring_without_area_is_not_the_whole_earth():
    line = Polygon([(0, -80), (1e-5, -80), (2e-5, -80)])
    assert read(_frame(line), SPHERE).areas() * RADIUS**2 < 1.0
    assert to_plane(_frame(line)).area.iloc[0] < 1.0


def test_triangle_around_a_pole_has_shortest_path_edges():
    triangle = _frame(box(0, 0, 1, 1))
    corners = surface.from_lonlat(np.array([(0.0, 60.0), (120.0, 60.0), (-120.0, 60.0)]))
    m = read(triangle, SPHERE)
    m = Map(**{
        **m.__dict__,
        "points": corners,
        "ring_vertices": np.arange(3),
        "ring_offsets": np.array([0, 3]),
        "added_from": np.full(3, -1),
        "added_to": np.full(3, -1),
        "added_at": np.zeros(3),
    })
    area = m.areas()
    np.testing.assert_allclose(area * RADIUS**2, 15.8e12, rtol=1e-2)

    pieces = drawing_pieces(m, [corners], 1000.0)
    assert (pieces > 1).all()
    drawn = view(m, pieces=pieces)[0]
    assert drawn.bounds[3] == 90.0
    np.testing.assert_allclose(to_plane(_frame(drawn)).area, area * RADIUS**2, rtol=1e-3)
    # without drawing points the edges are still read as shortest paths, so the area is the same
    np.testing.assert_allclose(to_plane(_frame(view(m)[0])).area, area * RADIUS**2, rtol=1e-3)


def test_drawing_pieces_are_the_same_for_all_states():
    m = read(_frame(box(0, 40, 20, 60), box(20, 40, 40, 60)), SPHERE)
    moved = surface.step(m.points, np.where(m.points[:, :1] > m.points[:, :1].mean(), 0.05, 0.0) * [0.0, 1.0, 0.0])
    pieces = drawing_pieces(m, [m.points, moved], 500.0)
    np.testing.assert_array_equal(pieces, np.maximum(*[drawing_pieces(m, [s], 500.0) for s in (m.points, moved)]))
    counts = [shapely.get_num_coordinates(view(m, s, pieces=pieces)) for s in (m.points, moved)]
    np.testing.assert_array_equal(*counts)


def test_area_follows_the_side_of_an_outline():
    m = read(_frame(box(0, 0, 10, 10)), SPHERE)
    before = m.areas()
    folded = m.points.copy()
    lonlat = surface.to_lonlat(folded)
    folded = surface.from_lonlat(np.column_stack([10.0 - lonlat[:, 0], lonlat[:, 1]]))  # the outline turns inside out
    assert m.areas(folded, previous=np.zeros(1))[0] < 0
    assert m.areas(folded)[0] > SPHERE_AREA / 2
    np.testing.assert_allclose(m.areas(previous=before), before)


@pytest.mark.parametrize(
    ("computed", "spacing"),
    [(SPHERE, np.radians(1.0) * RADIUS), ("+proj=laea +lat_0=0 +lon_0=20 +ellps=WGS84", 25_000.0)],
)
def test_points_added_on_long_edges_are_marked(computed, spacing):
    data = _frame(box(0, 0, 10, 10), box(10, 0, 20, 10))
    m = read(data, computed)
    assert m.added.any()
    assert (~m.added).sum() == 6  # the corners, shared ones once
    original = surface.from_lonlat(np.array([(0, 0), (10, 0), (10, 10), (0, 10), (20, 0), (20, 10)], float))
    longest = surface.length(original, original[[1, 2, 3, 0, 5, 2]]).max()
    assert m.added.sum() >= 7 * np.floor(longest / spacing) * 0.9
    # an added point lies on its input edge, at its fraction of the shortest path
    lonlat = np.array([(0, 0), (10, 0), (10, 10), (0, 10), (20, 0), (20, 10)], float)
    if computed == SPHERE:
        k = np.flatnonzero(m.added)
        on_edge = surface.interpolate(m.points[m.added_from[k]], m.points[m.added_to[k]], m.added_at[k])
        np.testing.assert_allclose(m.points[k], on_edge, atol=1e-12)
        corners = surface.to_lonlat(m.points[~m.added])
        assert cKDTree(lonlat).query(corners)[0].max() < 1e-9


def test_projected_input_on_the_sphere_keeps_straight_edges_of_its_projection():
    data = _frame(box(0, 0, 3_000_000, 3_000_000), crs="+proj=laea +lat_0=30 +lon_0=0 +ellps=WGS84 +units=m")
    m = read(data, SPHERE)
    assert m.added.any()
    np.testing.assert_allclose(m.areas() * RADIUS**2, 9e12, rtol=1e-4)


@pytest.mark.parametrize("crs", ["ESRI:54034", "EPSG:8857"])
@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("south, north", [(-10, 10), (40, 80)])
def test_projected_neighbors_across_180_keep_their_own_edges(crs, order, south, north):
    boxes = [box(170, south, 180, north), box(-180, south, -170, north)][::order]
    lonlat = _frame(*(shapely.segmentize(b, 1.0) for b in boxes))
    projected = lonlat.to_crs(crs)
    expected, m = read(lonlat, SPHERE), read(projected, SPHERE)
    # the two regions share the points at longitude 180, which have two positions in the projection
    assert int((~m.added).sum()) == int((~expected.added).sum())
    np.testing.assert_allclose(m.areas(), expected.areas(), rtol=1e-3)
    # every added point is on the straight line of its edge as one of the regions has it in the projection
    ll = surface.to_lonlat(m.points[m.added])
    assert (ll[:, 1] > south - 0.5).all()
    assert (ll[:, 1] < north + 0.5).all()
    assert (np.abs(ll[:, 0]) > 169.5).all()


def test_landmasses_and_coast():
    m = read(_frame(box(0, 0, 1, 1), box(1, 0, 2, 1), box(5, 0, 6, 1)), "EPSG:3857")
    assert m.landmasses().tolist() == [0, 0, 1]
    _, _, left, right = m.borders()
    shared = ~m.coast()
    assert shared.any()
    assert set(left[shared]) | set(right[shared]) == {0, 1}


@pytest.mark.parametrize("computed", [None, SPHERE])
def test_crossing_borders(computed):
    bowtie = _frame(Polygon([(0, 0), (4, 4), (4, 0), (0, 3)]))
    assert len(read(bowtie, computed).crossings()) == 1
    assert len(read(_frame(box(0, 0, 4, 4), box(4, 0, 8, 4)), computed).crossings()) == 0


def test_collapsed_region():
    point = Polygon([(1, 1)] * 4)
    for computed in (None, SPHERE):
        m = read(_frame(box(0, 0, 4, 4), point), computed)
        assert m.areas()[1] == 0
        assert view(m)[1].area == 0
        assert not view(m)[1].is_empty


@pytest.mark.parametrize(
    ("data", "computed", "message"),
    [
        (_frame(box(0, 0, 1, 1), crs=None), SPHERE, "coordinate system"),
        (_frame(shapely.Point(0, 0)), SPHERE, "no polygon"),
        (_frame(box(-170, 0, 170, 10)), SPHERE, "more than 180 degrees"),
    ],
)
def test_bad_input(data, computed, message):
    with pytest.raises(ValueError, match=message):
        read(data, computed)
