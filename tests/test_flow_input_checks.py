"""Input that the flow morph rejects."""

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from carto_flow.flow_cartogram import MorphOptions, morph_geometries

MAP = [box(0, 0, 4, 4), box(4, 0, 8, 4)]
POINT = Polygon([(9, 6)] * 4)


@pytest.mark.parametrize(
    ("geometries", "values", "message"),
    [
        (MAP, [0.0, 0.0], "all values are zero"),
        ([*MAP, Polygon()], [1.0, 2.0, 3.0], "null or empty geometry"),
        ([*MAP, None], [1.0, 2.0, 0.0], "null or empty geometry"),
        ([*MAP, POINT], [1.0, 2.0, 3.0], "collapsed to a point"),
    ],
    ids=["all-zero", "empty", "null", "point-with-value"],
)
def test_morph_geometries_rejects(geometries, values, message):
    with pytest.raises(ValueError, match=message):
        morph_geometries(geometries, np.array(values), options=MorphOptions(grid=64, show_progress=False))


def test_morph_geometries_takes_a_point_with_value_zero():
    result = morph_geometries(
        [*MAP, POINT], np.array([1.0, 2.0, 0.0]), options=MorphOptions(grid=64, show_progress=False)
    )
    assert result.get_geometry()[2].area == 0
