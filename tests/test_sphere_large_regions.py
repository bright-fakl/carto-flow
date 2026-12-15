"""Regions that cover more than half of the earth."""

import geopandas as gpd
import pytest
import shapely

from carto_flow.compaction import compact_coverage
from carto_flow.geo_utils import equal_area_crs, geodesic_area
from carto_flow.noncontiguous_cartogram import create_noncontiguous_cartogram
from carto_flow.proportional_cartogram import generate_dot_density, partition_geometries

EARTH = 5.10065622e14


def _box(*bounds):
    return shapely.segmentize(shapely.box(*bounds), 5.0)


@pytest.fixture(scope="module")
def ocean_and_land():
    """A box of land in four parts, and the ocean around it."""
    land = [_box(x, y, x + 60, y + 40) for x in (-60, 0) for y in (-40, 0)]
    ocean = _box(-180, -90, 180, 90).difference(shapely.union_all(land))
    return gpd.GeoDataFrame({"v": 1.0, "a": 0.5, "b": 0.5}, index=range(5), geometry=[ocean, *land], crs=4326)


def test_area_of_more_than_half_of_the_earth(ocean_and_land):
    ocean, *land = geodesic_area(ocean_and_land)
    assert ocean == pytest.approx(EARTH - sum(land), rel=1e-3)
    assert geodesic_area(_box(-180, -30, 180, 90))[0] == pytest.approx(0.75 * EARTH, rel=3e-3)


@pytest.mark.parametrize(
    "cartogram",
    [
        lambda g, **kw: create_noncontiguous_cartogram(g, "v", **kw),
        lambda g, **kw: partition_geometries(g, ["a", "b"], **kw),
        lambda g, **kw: generate_dot_density(g.assign(n=10.0), ["n"], n_dots=5, **kw),
    ],
    ids=["noncontiguous", "partition", "dots"],
)
def test_local_projections_name_the_region(ocean_and_land, cartogram):
    with pytest.raises(ValueError, match=r"rows \[0\] cover more than half"):
        cartogram(ocean_and_land, projection="sphere")
    cartogram(ocean_and_land, projection=equal_area_crs())  # what the error suggests


def test_compaction_names_the_touching_regions(ocean_and_land):
    with pytest.raises(ValueError, match="cover more than half"):
        compact_coverage(ocean_and_land, projection="sphere")
    flat = ocean_and_land.to_crs(equal_area_crs())  # what the error suggests
    assert len(compact_coverage(flat).geometries) == len(flat)
