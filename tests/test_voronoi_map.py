"""A Voronoi cartogram on the sphere keeps a map of its cells, in which a following step continues."""

import dataclasses
import warnings

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import box

from carto_flow import compact_coverage
from carto_flow._result_input import read_input
from carto_flow.flow_cartogram import create_flow_cartogram
from carto_flow.voronoi_cartogram import VoronoiCartogram, VoronoiOptions, create_voronoi_cartogram

pytestmark = pytest.mark.filterwarnings("ignore:Polygon overlaps a neighbor", "ignore:projection='auto'")

VALUES = [1.0, 3.0, 2.0, 4.0]
S = 10.0  # degrees


@pytest.fixture(scope="module")
def squares():
    cells = [box(i * S, 30 + j * S, (i + 1) * S, 30 + (j + 1) * S) for j in (0, 1) for i in (0, 1)]
    cells = shapely.segmentize(cells, S / 20)
    return gpd.GeoDataFrame({"value": VALUES}, geometry=cells, crs="EPSG:4326")


@pytest.fixture(scope="module")
def result(squares):
    return create_voronoi_cartogram(squares, weights="value", projection="sphere", options=VoronoiOptions(n_iter=10))


def _map_areas(map_):
    return map_.areas() / map_.areas().sum()


def _cell_areas(result):
    return shapely.area(result.cells) * np.cos(np.radians(shapely.get_y(shapely.centroid(result.cells))))


def test_the_map_has_the_cells_without_their_drawing_points(result):
    map_ = result._map
    assert len(map_.crossings()) == 0
    # the drawing points of a cell edge are 0.1 degrees apart, the points of the map up to 1 degree
    assert len(map_.points) < 0.8 * len(np.unique(shapely.get_coordinates(result.cells), axis=0))
    np.testing.assert_allclose(_map_areas(map_), _cell_areas(result) / _cell_areas(result).sum(), rtol=0.02)
    _, _, left, right = map_.borders()
    assert ((left >= 0) & (right >= 0)).any()


def test_a_following_step_takes_the_map(result):
    assert read_input(result, "auto").state is not None
    with warnings.catch_warnings():
        warnings.filterwarnings("error", "Polygon overlaps a neighbor")
        compacted = compact_coverage(result, 0.3)
    assert compacted.geometries.is_valid.all()
    again = create_voronoi_cartogram(result, weights="value", options=VoronoiOptions(n_iter=10))
    assert again.cells.shape == (4,)


def test_a_loaded_result_has_the_map(result, tmp_path):
    result.save(tmp_path / "cells.json")
    loaded = VoronoiCartogram.load(tmp_path / "cells.json")
    np.testing.assert_allclose(loaded._map.areas(), result._map.areas())


def test_a_repair_of_the_topology_moves_the_regions_of_the_map(result, monkeypatch):
    from carto_flow.voronoi_cartogram import contiguity

    order = np.array([2, 0, 3, 1])
    result = dataclasses.replace(result, _weighted=False)  # the repair refuses weighted cartograms
    monkeypatch.setattr(contiguity, "_repair_topology", lambda *args, **kwargs: (order, []))
    repaired = result.repair_topology().cartogram
    np.testing.assert_allclose(repaired._map.areas(), result._map.areas()[order])


def test_a_result_of_the_plane_keeps_no_map(squares):
    result = create_voronoi_cartogram(
        squares, weights="value", projection="EPSG:6933", options=VoronoiOptions(n_iter=5)
    )
    assert result._map is None


def test_an_explicit_sphere_takes_the_map_too(result):
    assert read_input(result, "sphere").state is not None
    assert read_input(result, "EPSG:6933").state is None


@pytest.mark.parametrize("projection", ["auto", "sphere"])
def test_every_result_of_the_sphere_is_read_from_its_map(squares, result, projection):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        flow = create_flow_cartogram(squares, "value", projection="sphere")
        compacted = compact_coverage(result, strength=0.2)
    for given in (flow, result, compacted):
        assert read_input(given, projection).state is not None
