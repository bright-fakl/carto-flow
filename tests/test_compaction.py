"""Tests for compact_coverage."""

import warnings

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, MultiPolygon, Polygon, box

from carto_flow import compact_coverage
from carto_flow.compaction.problem import MAX_BORDER_COST, border_cost

S = 1000.0


def frame(geometries, **columns):
    return gpd.GeoDataFrame(columns, geometry=list(geometries), crs="EPSG:3857")


def compactness(geometries):
    g = np.asarray(geometries, dtype=object)
    return 4 * np.pi * shapely.area(g) / shapely.length(g) ** 2


def check_coverage(result, areas):
    """Valid polygons without overlaps, with the wanted areas."""
    g = np.asarray(result.geometry.values, dtype=object)
    assert shapely.is_valid(g).all()
    np.testing.assert_allclose(shapely.area(g), areas, rtol=1e-4)
    assert shapely.area(g).sum() - shapely.union_all(g).area <= 1e-6 * shapely.area(g).sum()


def irregular_coverage():
    """Four square regions with wavy shared borders."""
    t = np.linspace(0, 2 * S, 81)
    wave = 80 * np.sin(2 * np.pi * t / S)  # zero where the two borders cross
    vertical = LineString(np.column_stack([S + wave, t]))
    horizontal = LineString(np.column_stack([t, S + wave]))
    lines = shapely.union_all([vertical, horizontal, box(0, 0, 2 * S, 2 * S).boundary])
    return list(shapely.get_parts(shapely.polygonize(shapely.get_parts(lines))))


def test_square_becomes_round():
    gdf = frame([box(0, 0, S, S)])
    result = compact_coverage(gdf, strength=1.0, coast_weight=0.0)
    check_coverage(result, [S * S])
    assert compactness(result.geometry)[0] > 0.99


def test_areas_held_and_regions_more_compact():
    geoms = irregular_coverage()
    assert len(geoms) == 4
    gdf = frame(geoms)
    result = compact_coverage(gdf)
    check_coverage(result, gdf.area.values)
    assert compactness(result.geometry).mean() > compactness(gdf.geometry).mean() + 0.05


def test_output_keeps_index_columns_and_crs():
    gdf = frame([box(0, 0, S, S), box(S, 0, 2 * S, S)], value=[1, 2])
    gdf.index = ["west", "east"]
    original = gdf.geometry.copy()
    result = compact_coverage(gdf)
    assert list(result.index) == ["west", "east"]
    assert list(result.columns) == list(gdf.columns)
    assert result.crs == gdf.crs
    assert gdf.geometry.equals(original)  # the input is not changed


def test_neighbors_still_share_their_border():
    gdf = frame([box(0, 0, S, S), box(S, 0, 2 * S, S)])
    result = compact_coverage(gdf)
    a, b = result.geometry
    assert a.intersection(b).length > 0.5 * S


def test_is_deterministic():
    gdf = frame(irregular_coverage())
    first, second = compact_coverage(gdf), compact_coverage(gdf)
    assert shapely.equals_exact(first.geometry.values, second.geometry.values).all()


def test_strength_controls_compaction():
    gdf = frame([box(0, 0, 3 * S, S)])
    values = [compactness(compact_coverage(gdf, strength=s, coast_weight=0.0).geometry)[0] for s in (0.05, 0.3, 0.95)]
    assert values[0] < values[1] < values[2]


def test_border_cost_mapping():
    assert border_cost(1.0) / 2 == (2.0 - 1.0) / 2  # the default weight is that of the former formula
    assert border_cost(1.0) == 1.0
    assert border_cost(0.5) == 3.0
    assert border_cost(0.0) == MAX_BORDER_COST == 5.0
    costs = [border_cost(k) for k in np.linspace(1, 0, 11)]
    assert np.all(np.diff(costs) > 0)


def test_default_stickiness_is_one():
    gdf = frame(irregular_coverage())
    default, explicit = compact_coverage(gdf), compact_coverage(gdf, stickiness=1.0)
    assert shapely.equals_exact(default.geometry.values, explicit.geometry.values, tolerance=0).all()


def test_stickiness_shortens_shared_borders():
    gdf = frame(irregular_coverage())

    def borders(k):
        result = compact_coverage(gdf, strength=0.95, coast_weight=0.0, stickiness=k)
        g = np.asarray(result.geometry.values, dtype=object)
        return (shapely.length(g).sum() - shapely.union_all(g).length) / 2

    lengths = [borders(k) for k in (1.0, 0.5, 0.0)]
    assert lengths[0] > lengths[1] > lengths[2]


def test_coast_weight_keeps_outline():
    gdf = frame([box(0, 0, 3 * S, S)])

    def moved(weight):
        result = compact_coverage(gdf, coast_weight=weight)
        return result.geometry[0].symmetric_difference(gdf.geometry[0]).area

    assert moved(300.0) < moved(30.0) < moved(0.0)


def test_thin_arms_can_be_kept():
    # the top region reaches along the right one in an arm 120 wide
    left = Polygon([(0, 0), (S, 0), (S, S), (2.2 * S, S), (2.2 * S, 1.12 * S), (S, 1.12 * S), (0, 1.12 * S)])
    gdf = frame([left, box(S, 0, 2.2 * S, S)])

    def shared(result):
        return result.geometry[0].intersection(result.geometry[1]).length

    cut = compact_coverage(gdf, strength=0.05)
    kept = compact_coverage(gdf, strength=0.05, cut_thin_arms=False)
    check_coverage(kept, gdf.area.values)
    assert shared(kept) > shared(cut) + 0.3 * S


def test_enclave():
    inner = box(S, S, 2 * S, 2 * S)
    gdf = frame([box(0, 0, 3 * S, 3 * S).difference(inner), inner])
    result = compact_coverage(gdf)
    check_coverage(result, gdf.area.values)
    assert len(result.geometry[0].interiors) == 1


def test_islands_keep_their_shape():
    island = box(1.2 * S, 0, 1.25 * S, 0.05 * S)
    gdf = frame([MultiPolygon([box(0, 0, S, S), island]), box(0, S, S, 2 * S)])
    result = compact_coverage(gdf)
    check_coverage(result, gdf.area.values)
    small = min(result.geometry[0].geoms, key=lambda p: p.area)
    assert small.area == pytest.approx(island.area)


def test_crowded_islands_do_not_overlap_or_enclose_water():
    # two columns of small islands just off the coast, closer to it and to each other than the usual water gap
    islands = [box(S + 0.5 + 12 * i, 45 * j + 5, S + 10.5 + 12 * i, 45 * j + 45) for j in range(20) for i in range(2)]
    gdf = frame([MultiPolygon([box(0, 0, S, S), *islands])])
    result = compact_coverage(gdf).geometry[0]
    assert result.is_valid
    parts = list(result.geoms)
    assert len(parts) == len(islands) + 1
    union = shapely.union_all(parts)
    assert union.area == pytest.approx(sum(p.area for p in parts), rel=1e-9)
    assert sum(len(p.interiors) for p in shapely.get_parts(union)) == 0
    distances = [parts[i].distance(parts[j]) for i in range(len(parts)) for j in range(i)]
    assert min(distances) > 0


def test_region_of_many_small_parts():
    gdf = frame([MultiPolygon([box(3 * i * S, 0, 3 * i * S + S, S) for i in range(150)])])
    result = compact_coverage(gdf)
    check_coverage(result, gdf.area.values)


def test_target_areas():
    gdf = frame([box(0, 0, S, S), box(S, 0, 2 * S, S)], value=[1.0, 1.2])
    wanted = gdf.value / gdf.value.sum() * gdf.area.sum()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        by_column = compact_coverage(gdf, target_areas="value")
        by_values = compact_coverage(gdf, target_areas=[10.0, 12.0])
    check_coverage(by_column, wanted)
    check_coverage(by_values, wanted)


def test_distant_target_areas_warn():
    gdf = frame([box(0, 0, S, S), box(S, 0, 2 * S, S)])
    with pytest.warns(UserWarning, match="factor of 1.5"):
        compact_coverage(gdf, target_areas=[1.0, 3.0])


def test_overlapping_input_warns():
    gdf = frame([box(0, 0, S, S), box(0.5 * S, 0, 1.5 * S, S)])
    with pytest.warns(UserWarning, match="overlaps"):
        compact_coverage(gdf)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"strength": 0.0}, "strength"),
        ({"strength": 1.5}, "strength"),
        ({"coast_weight": -1.0}, "coast_weight"),
        ({"stickiness": 2.0}, "stickiness"),
        ({"target_areas": [1.0]}, "one value per row"),
        ({"target_areas": [1.0, 0.0]}, "zero"),
        ({"target_areas": "missing"}, "not found"),
    ],
)
def test_bad_arguments(options, message):
    gdf = frame([box(0, 0, S, S), box(S, 0, 2 * S, S)])
    with pytest.raises(ValueError, match=message):
        compact_coverage(gdf, **options)


def test_non_polygon_input():
    with pytest.raises(ValueError, match="Polygon"):
        compact_coverage(frame([LineString([(0, 0), (S, S)])]))
