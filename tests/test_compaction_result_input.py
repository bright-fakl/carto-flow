"""A compaction takes a result in the coordinates that it was computed in, and passes its own coordinates on."""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Polygon, box

from carto_flow import compact_coverage
from carto_flow._result_input import read_input

S = 1.0  # degrees


@pytest.fixture(scope="module")
def squares():
    cells = [box(i * S, j * S, (i + 1) * S, (j + 1) * S) for j in (0, 1) for i in (0, 1)]
    return gpd.GeoDataFrame(geometry=cells, crs="EPSG:4326")


@pytest.fixture(scope="module")
def compacted(squares):
    return compact_coverage(squares, 0.3, projection="ESRI:54035")


def test_a_compaction_of_the_plane_keeps_its_borders_and_coordinates(compacted):
    source = read_input(compacted, "auto")
    assert source.resolution.crs == compacted.projection
    assert source.computed.crs == compacted.projection
    assert source.frame.crs.is_geographic
    np.testing.assert_allclose(
        source.computed.area, compacted.to_geodataframe().to_crs(compacted.projection).area, rtol=1e-6
    )
    assert len(compacted._map.crossings()) == 0


def test_a_compaction_continues_in_the_coordinates_of_a_result(compacted):
    again = compact_coverage(compacted, 0.3)
    assert again.projection == compacted.projection
    assert again.geometries.crs == compacted.geometries.crs
    np.testing.assert_allclose(again.target_areas, read_input(compacted, "auto").computed.area)


class _Crossed:
    """A result in which the outline of one region crosses itself."""

    projection = None

    def to_geodataframe(self):
        bow = Polygon([(0, 0), (2, 0), (2, 1), (1.5, -0.1), (1, 1), (0, 1)])
        return gpd.GeoDataFrame(geometry=[bow, box(0, 1, 2, 2)], crs="ESRI:54035")


def test_a_result_with_crossing_outlines_is_accepted():
    with pytest.warns(UserWarning, match="not valid polygons"):
        result = compact_coverage(_Crossed(), 0.3)
    assert result.geometries.is_valid.all()
