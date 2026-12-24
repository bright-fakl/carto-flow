"""Overlap of pre-scaled components: the warning, the growth limited to none, and the error."""

import itertools
import warnings

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import MultiPolygon, box

from carto_flow.flow_cartogram import MorphOptions, create_flow_cartogram
from carto_flow.flow_cartogram._regions import SphereRegions
from carto_flow.flow_cartogram.sphere_prescale import prescale_sphere
from carto_flow.geo_utils import prescale_connected_components
from carto_flow.geo_utils.plane import from_plane, to_plane
from carto_flow.voronoi_cartogram import VoronoiOptions, create_voronoi_cartogram

MESSAGE = "Pre-scaling makes components overlap"


def _scale(geometries, values, **kwargs):
    """Pre-scale to the mean density and return the overlap warnings."""
    areas = sum(g.area for g in geometries)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prescale_connected_components(geometries, np.asarray(values, float), sum(values) / areas, **kwargs)
    return [str(w.message) for w in caught if MESSAGE in str(w.message)]


def test_a_component_that_grows_over_its_neighbor_warns():
    # the two squares grow to several times their side, the third region shrinks
    messages = _scale([box(0, 0, 4, 4), box(5, 0, 9, 4), box(100, 0, 140, 40)], [10.0, 10.0, 1.0])
    assert len(messages) == 1
    assert "rows 0 and 1" in messages[0]


def test_components_that_stay_apart_do_not_warn():
    assert not _scale([box(0, 0, 4, 4), box(50, 0, 54, 4)], [7.0, 1.0])


def test_components_that_shrink_do_not_warn():
    assert not _scale([box(0, 0, 4, 4), box(5, 0, 9, 4), box(20, 0, 60, 40)], [1.0, 1.0, 1000.0])


def test_an_overlap_of_the_input_does_not_warn():
    # the values are proportional to the areas, so nothing is scaled
    squares = [box(0, 0, 4, 4), box(3.9, 3.9, 6, 6)]
    assert not _scale(squares, [g.area for g in squares], components=[[0], [1]])


def test_a_polygon_of_the_same_region_is_named():
    region = MultiPolygon([box(0, 0, 10, 10), box(11, 4, 13, 6)])
    other = box(40, 0, 50, 10)
    messages = _scale([region, other], [300.0, 20.0], polygon_components=[[0], [1], [2]])
    assert len(messages) == 1
    assert "two parts of row 0" in messages[0]


def _ring_around_a_square(x0):
    """A wide ring that has to shrink, around a square that does not have to, in longitude and latitude."""
    ring = box(x0, -30, x0 + 60, 30).difference(box(x0 + 10, -20, x0 + 50, 20))
    inner = box(x0 + 15, -5, x0 + 25, 5)
    far = box(x0 + 150, -30, x0 + 210, 30)
    return shapely.segmentize([ring, inner, far], 2)


@pytest.mark.parametrize("x0", [-30, 150], ids=["center", "across longitude 180"])
def test_sphere_warns_when_a_shrinking_group_covers_another(x0):
    geometries = _ring_around_a_square(x0)
    if x0 == 150:  # the square is given on the other side of longitude 180
        geometries[1] = shapely.transform(geometries[1], lambda c: c - [360.0, 0.0])
        geometries[2] = shapely.transform(geometries[2], lambda c: c - [360.0, 0.0])
    plane = list(to_plane(gpd.GeoDataFrame(geometry=geometries, crs="EPSG:4326")).geometry)
    values = np.array([1.0, 1.0, 10.0])
    rings = SphereRegions.from_plane(plane)
    density = values.sum() / rings.compute_areas().sum()
    with pytest.warns(UserWarning, match=MESSAGE):
        prescale_sphere(rings, plane, values, density)


def test_sphere_does_not_warn_for_groups_that_stay_apart():
    plane = list(to_plane(gpd.GeoDataFrame(geometry=[box(0, 0, 20, 20), box(60, 0, 80, 20)], crs="EPSG:4326")).geometry)
    values = np.array([1.0, 3.0])
    rings = SphereRegions.from_plane(plane)
    density = values.sum() / rings.compute_areas().sum()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert prescale_sphere(rings, plane, values, density)


def _two_squares(gap):
    # the two squares grow to about twice their side, the third region shrinks
    geometry = shapely.segmentize([box(0, 0, 4, 4), box(4 + gap, 0, 8 + gap, 4), box(200, 0, 216, 16)], 0.5)
    return gpd.GeoDataFrame({"v": [10.0, 10.0, 4.0]}, geometry=geometry)


def _overlap_warnings(function):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        function()
    return [w for w in caught if MESSAGE in str(w.message)]


def _flow(gdf, scaling, **kwargs):
    options = MorphOptions(show_progress=False, grid=64, n_iter=2, component_scaling=scaling)
    return create_flow_cartogram(gdf, "v", options=options, **kwargs)


def test_flow_prescale_does_not_overlap_or_warn():
    assert not _overlap_warnings(lambda: _flow(_two_squares(1.0), "prescale"))


def test_flow_prescale_exact_raises_on_overlap():
    with pytest.raises(ValueError, match=MESSAGE):
        _flow(_two_squares(1.0), "prescale-exact")


@pytest.mark.parametrize("scaling", ["prescale", "prescale-exact"])
def test_flow_prescale_without_overlap_scales_fully(scaling):
    gdf = _two_squares(40.0)
    values = gdf["v"].to_numpy()
    full = prescale_connected_components(list(gdf.geometry), values, values.sum() / gdf.area.sum())
    partial = prescale_connected_components(list(gdf.geometry), values, values.sum() / gdf.area.sum(), overlap="limit")
    assert all(a.equals_exact(b, 0.0) for a, b in zip(full, partial, strict=True))
    assert not _overlap_warnings(lambda: _flow(gdf, scaling))


def _limited(geometries, values, **kwargs):
    """The areas after the limited pre-scaling to the mean density, as a share of the areas before and of the targets."""
    before = np.array([g.area for g in geometries])
    density = sum(values) / before.sum()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        scaled = prescale_connected_components(
            geometries, np.asarray(values, float), density, overlap="limit", **kwargs
        )
    after = np.array([g.area for g in scaled])
    return scaled, after / before, after / (np.asarray(values) / density)


def test_limit_stops_growth_at_the_first_contact_and_shrinks_fully():
    scaled, change, reached = _limited([box(0, 0, 4, 4), box(5, 0, 9, 4), box(100, 0, 140, 40)], [10.0, 10.0, 1.0])
    assert scaled[0].intersection(scaled[1]).area < 1e-4
    assert scaled[0].distance(scaled[1]) < 0.01
    # both squares grow to a side of 5, about their own center, one unit apart before
    np.testing.assert_allclose(change[:2], (5 / 4) ** 2, rtol=2e-3)
    np.testing.assert_allclose(reached[2], 1.0)


def test_limit_lets_a_component_with_room_grow_further():
    # a chain: the first two squares meet early, the third has more room
    geometries = [box(0, 0, 4, 4), box(5, 0, 9, 4), box(15, 0, 19, 4), box(200, 0, 240, 40)]
    scaled, change, _ = _limited(geometries, [10.0, 10.0, 10.0, 1.0])
    assert change[2] > change[1] * 1.5
    assert all(a.intersection(b).area < 1e-4 for a, b in itertools.pairwise(scaled[:3]))


def test_limit_stops_at_a_component_that_would_be_passed_through():
    # a small square would grow past a thin wall: it stops at the wall although the two no longer overlap at full size
    wall = box(6, -100, 6.1, 100)
    geometries = [box(0, 0, 4, 4), wall, box(500, 0, 600, 100)]
    scaled, _, reached = _limited(geometries, [2000.0, wall.area, 1.0])
    assert scaled[0].bounds[2] <= 6.01
    assert reached[0] < 1


def test_limit_of_polygons_of_the_same_region():
    region = MultiPolygon([box(0, 0, 10, 10), box(11, 4, 13, 6)])
    geometries = [region, box(40, 0, 50, 10)]
    scaled, change, _ = _limited(geometries, [300.0, 20.0], polygon_components=[[0], [1], [2]])
    first, second = scaled[0].geoms
    assert first.intersection(second).area < 1e-4
    assert change[0] > 1


def test_prescale_connected_components_rejects_an_unknown_overlap():
    with pytest.raises(ValueError, match="overlap must be"):
        prescale_connected_components([box(0, 0, 1, 1)], np.ones(1), 1.0, overlap="no")


def _sphere(geometries, values, exact):
    plane = list(to_plane(gpd.GeoDataFrame(geometry=geometries, crs="EPSG:4326")).geometry)
    rings = SphereRegions.from_plane(plane)
    before = rings.compute_areas()
    values = np.asarray(values, float)
    density = values.sum() / before.sum()
    prescale_sphere(rings, plane, values, density, exact=exact)
    return before, rings.compute_areas(), values / density


def test_sphere_exact_grows_and_shrinks():
    across = MultiPolygon([box(150, 70, 180, 80), box(-180, 70, -150, 80)])  # one group across longitude 180
    geometries = shapely.segmentize([box(0, 0, 20, 20), box(60, 0, 80, 20), across], 0.5)
    before, after, target = _sphere(geometries, [1.0, 3.0, 1.0], exact=True)
    np.testing.assert_allclose(after, target, rtol=1e-3)
    assert (after > before).any() and (after < before).any()
    _, without, _ = _sphere(geometries, [1.0, 3.0, 1.0], exact=False)
    np.testing.assert_allclose(without, after, rtol=1e-12)  # no overlap: the same scaling


@pytest.mark.parametrize("x0", [0, 165], ids=["center", "across longitude 180"])
def test_sphere_exact_raises_on_overlap(x0):
    boxes = [box(x0, 0, x0 + 10, 10), box(x0 + 11, 0, x0 + 21, 10), box(x0 + 100, 0, x0 + 160, 40)]
    geometries = shapely.segmentize(boxes, 1)
    geometries = [shapely.transform(g, lambda c: c - [360.0, 0.0]) if g.bounds[0] > 180 else g for g in geometries]
    with pytest.raises(ValueError, match=MESSAGE):
        _sphere(geometries, [10.0, 10.0, 1.0], exact=True)


def _sphere_limited(boxes, values, polygon=None):
    """Areas before and after ``"prescale"`` on the sphere, the targets and the scaled regions."""
    geometries = shapely.segmentize(boxes, 0.5)
    plane = list(to_plane(gpd.GeoDataFrame(geometry=geometries, crs="EPSG:4326")).geometry)
    rings = SphereRegions.from_plane(plane)
    before = rings.compute_areas()
    values = np.asarray(values, float)
    density = values.sum() / before.sum()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        prescale_sphere(rings, plane, values, density)
    return before, rings.compute_areas(), values / density, rings.geometries()


@pytest.mark.parametrize("x0", [0, 169], ids=["center", "across longitude 180"])
def test_sphere_growth_stops_at_contact(x0):
    boxes = [box(x0, 0, x0 + 10, 10), box(x0 + 12, 0, x0 + 22, 10), box(x0 + 100, 0, x0 + 160, 40)]
    boxes = [shapely.transform(g, lambda c: c - [360.0, 0.0]) if g.bounds[0] >= 180 else g for g in boxes]
    before, after, target, scaled = _sphere_limited(boxes, [10.0, 10.0, 1.0])
    # both small regions grow by about 1.44 in area, up to the gap between them, and the large one shrinks fully
    np.testing.assert_allclose(after[:2] / before[:2], 1.44, rtol=3e-2)
    np.testing.assert_allclose(after[2], target[2], rtol=1e-2)
    west, east = from_plane(scaled[:2])
    gap = (east.bounds[0] - west.bounds[2]) % 360.0
    assert min(gap, 360.0 - gap) < 0.05


def test_sphere_growth_stops_short_of_the_antipode():
    thin, large = box(0, 0, 150, 2), box(180, -60, 330, 60)
    before, after, target, _ = _sphere_limited([thin, large], [1000.0, 0.001])
    assert before[0] < after[0] < target[0]


def test_sphere_exact_raises_beyond_the_antipode():
    with pytest.raises(ValueError, match="antipode"):
        thin, large = box(0, 0, 150, 2), box(180, -60, 330, 60)
        _sphere(shapely.segmentize([thin, large], 1), [1000.0, 0.001], exact=True)


@pytest.mark.parametrize("premorph", [None, MorphOptions(show_progress=False, grid=64, n_iter=2)])
def test_voronoi_pre_scaling_does_not_overlap(premorph):
    def run(gap):
        options = VoronoiOptions(n_iter=2, prescale_components=True)
        create_voronoi_cartogram(_two_squares(gap), weights="v", premorph=premorph, options=options)

    assert not _overlap_warnings(lambda: run(1.0))
