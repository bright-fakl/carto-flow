"""Coverages made of shapes that were computed separately."""

import numpy as np
import pytest
import shapely
from shapely.geometry import box

from carto_flow.geo_utils.coverage import as_coverage


def test_noding_gives_neighbors_shared_vertices():
    cells = np.array([box(0, 0, 10, 10), box(10, 0, 20, 4), box(10, 4, 20, 10)], dtype=object)
    assert not shapely.coverage_is_valid(cells)
    noded = as_coverage(cells)
    assert shapely.coverage_is_valid(noded)
    np.testing.assert_allclose(shapely.area(noded), shapely.area(cells))


@pytest.mark.parametrize(("left_edge", "right_edge"), [(4e-4, 6e-4), (6e-4, 4e-4)], ids=["gap", "overlap"])
def test_noding_borders_that_differ_by_rounding(left_edge, right_edge):
    """The two sides of a border round to different grid lines, which leaves a hair-thin gap or overlap."""
    m = 500_000
    cells = np.array(
        [
            box(0, 0, m + left_edge, m),
            box(m + right_edge, 0, 2 * m, 4e5),
            box(m + right_edge, 4e5, 2 * m, m),
            box(0, -1e5, 2 * m, 0),
            box(0, m, 2 * m, m + 1e5),
        ],
        dtype=object,
    )
    noded = as_coverage(cells)
    assert shapely.coverage_is_valid(noded)
    union = shapely.union_all(noded)
    assert union.geom_type == "Polygon"
    assert not union.interiors
    np.testing.assert_allclose(shapely.area(noded), shapely.area(cells), rtol=1e-6)
