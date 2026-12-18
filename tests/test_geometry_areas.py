"""``GeometryCoordinateInfo.compute_areas`` with and without threads."""

import numpy as np
import pytest
import shapely

from carto_flow.geo_utils.geometry import unpack_geometries


@pytest.mark.parametrize("use_parallel", [False, True])
def test_areas_of_holes_and_parts(use_parallel):
    holed = shapely.Polygon(shapely.box(0, 0, 4, 4).exterior, [shapely.box(1, 1, 2, 3).exterior])
    parts = shapely.MultiPolygon([shapely.box(5, 0, 6, 1), holed])
    info = unpack_geometries([holed, parts, shapely.box(0, 0, 3, 1)])
    np.testing.assert_allclose(info.compute_areas(use_parallel=use_parallel), [14.0, 15.0, 3.0])


def test_areas_of_no_geometries():
    assert unpack_geometries([shapely.Polygon()]).compute_areas(use_parallel=False).tolist() == [0.0]
