"""The pre-scaling warns when it makes components overlap."""

import warnings

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import MultiPolygon, box

from carto_flow.flow_cartogram import MorphOptions, create_flow_cartogram
from carto_flow.flow_cartogram.sphere import to_plane
from carto_flow.flow_cartogram.sphere_prescale import prescale_sphere
from carto_flow.flow_cartogram.sphere_rings import SphereRings
from carto_flow.geo_utils import prescale_connected_components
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
    rings = SphereRings(plane)
    density = values.sum() / rings.compute_areas().sum()
    with pytest.warns(UserWarning, match=MESSAGE):
        prescale_sphere(rings, plane, values, density)


def test_sphere_does_not_warn_for_groups_that_stay_apart():
    plane = list(to_plane(gpd.GeoDataFrame(geometry=[box(0, 0, 20, 20), box(60, 0, 80, 20)], crs="EPSG:4326")).geometry)
    values = np.array([1.0, 3.0])
    rings = SphereRings(plane)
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


@pytest.mark.parametrize(("gap", "count"), [(1.0, 1), (40.0, 0)])
def test_flow_cartogram_warns_once(gap, count):
    options = MorphOptions(show_progress=False, grid=64, n_iter=2, component_scaling="prescale")
    assert len(_overlap_warnings(lambda: create_flow_cartogram(_two_squares(gap), "v", options=options))) == count


@pytest.mark.parametrize("premorph", [None, MorphOptions(show_progress=False, grid=64, n_iter=2)])
def test_voronoi_pre_scaling_warns(premorph):
    def run(gap):
        options = VoronoiOptions(n_iter=2, prescale_components=True)
        create_voronoi_cartogram(_two_squares(gap), weights="v", premorph=premorph, options=options)

    assert _overlap_warnings(lambda: run(1.0))
    assert not _overlap_warnings(lambda: run(40.0))
