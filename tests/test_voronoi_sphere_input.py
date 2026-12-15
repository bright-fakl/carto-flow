"""Longitudes from 0 to 360, and weights that no cells on the sphere can follow."""

from itertools import pairwise

import geopandas as gpd
import numpy as np
import pytest
import shapely

from carto_flow.data import load_world
from carto_flow.geo_utils import geodesic_area
from carto_flow.geo_utils.sphere import wrap_longitudes
from carto_flow.voronoi_cartogram import create_voronoi_cartogram


def _to_360(geometries):
    """Longitudes from 0 to 360: a part west of 0 moves by 360, and a part that crosses 0 is cut there."""
    out = []
    for geometry in geometries:
        parts = []
        for part in shapely.get_parts(geometry):
            minx, _, maxx, _ = part.bounds
            if maxx <= 0:
                parts.append(shapely.transform(part, lambda c: c + np.array([360.0, 0.0])))
            elif minx >= 0:
                parts.append(part)
            else:
                for piece in shapely.get_parts(shapely.intersection(part, shapely.box(-180, -90, 0, 90))):
                    parts.append(shapely.transform(piece, lambda c: c + np.array([360.0, 0.0])))
                parts += list(shapely.get_parts(shapely.intersection(part, shapely.box(0, -90, 180, 90))))
        out.append(shapely.union_all(parts))
    return out


@pytest.fixture(scope="module")
def countries():
    world = load_world()
    return world.sort_values("pop_est", ascending=False).iloc[:10].reset_index(drop=True)


def test_longitudes_from_0_to_360_are_wrapped(countries):
    shifted = countries.copy()
    shifted["geometry"] = _to_360(countries.geometry.values)
    assert shifted.total_bounds[2] > 180
    wrapped = wrap_longitudes(shifted)
    assert wrapped.total_bounds[0] >= -180 and wrapped.total_bounds[2] <= 180
    assert geodesic_area(wrapped) == pytest.approx(geodesic_area(countries), rel=1e-4)


def test_longitudes_within_180_are_left_alone(countries):
    assert wrap_longitudes(countries) is countries


def test_voronoi_from_0_to_360_follows_the_weights(countries):
    shifted = countries.copy()
    shifted["geometry"] = _to_360(countries.geometry.values)
    result = create_voronoi_cartogram(shifted, weights="pop_est", projection="sphere", boundary="union", validate=False)
    assert result.metrics["mean_area_error_pct"] < 1.0
    cells = result.to_geodataframe()
    assert cells.total_bounds[0] >= -180 and cells.total_bounds[2] <= 180
    share = geodesic_area(cells) / geodesic_area(cells).sum()
    assert share == pytest.approx(countries.pop_est / countries.pop_est.sum(), rel=0.02)


def _bands(weights):
    edges = np.linspace(-90, 90, len(weights) + 1)
    bands = [shapely.segmentize(shapely.box(-180, a, 180, b), 5.0) for a, b in pairwise(edges)]
    return gpd.GeoDataFrame({"w": weights}, geometry=bands, crs=4326)


@pytest.mark.parametrize("weights", [[6, 2, 1, 1], [52, 30, 18], [1, 1, 3]])
def test_a_cell_cannot_hold_half_of_the_whole_earth(weights):
    with pytest.raises(ValueError, match="no cell can hold more than 50%"):
        create_voronoi_cartogram(_bands(weights), weights="w", projection="sphere", boundary="bbox", validate=False)


def test_cells_of_less_than_half_each_follow_the_weights():
    result = create_voronoi_cartogram(
        _bands([4, 3, 2, 1]), weights="w", projection="sphere", boundary="bbox", validate=False
    )
    assert result.metrics["mean_area_error_pct"] < 1.0


def test_a_cell_of_more_than_half_of_a_small_land_is_possible():
    edges = np.linspace(10, 50, 4)
    patch = gpd.GeoDataFrame(
        {"w": [1, 6, 1]},
        geometry=[shapely.segmentize(shapely.box(0, a, 90, b), 5.0) for a, b in pairwise(edges)],
        crs=4326,
    )
    result = create_voronoi_cartogram(patch, weights="w", projection="sphere", boundary="union", validate=False)
    assert result.metrics["mean_area_error_pct"] < 1.0


def test_a_belt_has_no_hemisphere_with_most_of_its_area():
    halves = gpd.GeoDataFrame(
        {"w": [3, 1]},
        geometry=[
            shapely.segmentize(shapely.box(0, -30, 180, 30), 5.0),
            shapely.segmentize(shapely.box(-180, -30, 0, 30), 5.0),
        ],
        crs=4326,
    )
    with pytest.raises(ValueError, match="no cell can hold more than"):
        create_voronoi_cartogram(halves, weights="w", projection="sphere", boundary="union", validate=False)


def test_groups_of_cells_without_a_shared_boundary_on_the_land_are_reported():
    """The land between some of the twelve most populous countries holds no region, so the cells form two groups."""
    world = load_world()
    twelve = world.sort_values("pop_est", ascending=False).iloc[:12].reset_index(drop=True)
    with pytest.warns(RuntimeWarning, match="no shared boundary on the land"):
        result = create_voronoi_cartogram(
            twelve, weights="pop_est", projection="sphere", boundary="union", validate=False
        )
    assert not result.metrics["converged"]


def test_a_weight_far_below_the_land_of_its_region_is_reported():
    world = load_world()
    big = world.sort_values("pop_est", ascending=False).iloc[:20].copy()
    big.loc[big.index[0], "pop_est"] = 1.0
    with pytest.warns(RuntimeWarning, match="times larger than their weights"):
        create_voronoi_cartogram(big, weights="pop_est", projection="sphere", boundary="union", validate=False)
