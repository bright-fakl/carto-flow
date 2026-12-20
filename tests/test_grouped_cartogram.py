"""Grouped cartograms, subdivision, and the landmarks they rely on."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import Point, box

from carto_flow import MorphOptions, create_flow_cartogram, create_grouped_cartogram, subdivide
from carto_flow.geo_utils import densify_coverage, explode_geodataframe
from carto_flow.noncontiguous_cartogram import create_noncontiguous_cartogram

METHODS = ["flow", "voronoi", "symbol", "noncontiguous"]


def members():
    """36 squares of side 10 in two regions of two groups each."""
    cells = [box(10 * i, 10 * j, 10 * i + 10, 10 * j + 10) for i in range(6) for j in range(6)]
    group = ["abcd"[2 * (i // 3) + j // 3] for i in range(6) for j in range(6)]
    region = ["west" if g in "ab" else "east" for g in group]
    out = gpd.GeoDataFrame(
        {"region": region, "group": group, "pop": 1.0 + np.arange(36) % 4},
        index=[f"m{i}" for i in range(36)],
        geometry=cells,
        crs="EPSG:5070",
    )
    return densify_coverage(out, max_segment_length=2.0)


def cities():
    frame = gpd.GeoDataFrame({"name": ["p", "q"]}, index=[7, 3], geometry=[Point(5, 5), Point(45, 45)], crs="EPSG:5070")
    return {"cities": frame}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("method", METHODS)
def test_members_and_landmarks_move_with_their_groups(method):
    out = create_grouped_cartogram(method, members(), by="group", size="pop", landmarks=cities())
    assert list(out.members.index) == list(members().index)
    assert list(out.members["pop"]) == list(members()["pop"])
    assert list(out.groups.index) == list("abcd")
    assert list(out.landmarks["cities"].index) == [7, 3]
    assert list(out.landmarks["cities"]["name"]) == ["p", "q"]
    assert list(out.cartogram.landmarks) == ["cities"]
    assert len(out.cartogram.landmarks["cities"]) == 2
    inside = [
        out.groups.geometry[g].buffer(0.5).contains(m.representative_point())
        for m, g in zip(out.members.geometry, out.members["group"], strict=True)
    ]
    assert np.mean(inside) > 0.95


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("method", METHODS)
def test_no_landmarks_of_the_user(method):
    out = create_grouped_cartogram(method, members(), by="group", size="pop")
    assert out.landmarks is None
    assert out.cartogram.landmarks is None


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("method", ["voronoi", "proportional"])
def test_subdivide_fills_each_parent(method):
    grouped = create_grouped_cartogram("voronoi", members(), by="group", size="pop", landmarks=cities())
    filled, moved = subdivide(
        grouped.groups, grouped.members, by="group", size="pop", method=method, landmarks=grouped.landmarks
    )
    assert list(filled.index) == list(members().index)
    assert list(moved["cities"]["name"]) == ["p", "q"]
    for key, part in filled.groupby("group"):
        parent = grouped.groups.geometry[key]
        assert shapely.union_all(part.geometry.values).symmetric_difference(parent).area < 0.01 * parent.area
        np.testing.assert_allclose(part.area / parent.area, part["pop"] / part["pop"].sum(), rtol=0.05)


@pytest.mark.filterwarnings("ignore")
def test_three_levels():
    grouped = create_grouped_cartogram("voronoi", members(), by=["region", "group"], size="pop")
    assert list(grouped.levels["group"]["region"]) == ["west", "west", "east", "east"]
    states, counties = subdivide(
        grouped.groups, grouped.levels["group"], by="region", size="pop", landmarks={"members": grouped.members}
    )
    filled, _ = subdivide(states, counties["members"], by="group", size="pop")
    np.testing.assert_allclose(filled.area / filled.area.sum(), filled["pop"] / filled["pop"].sum(), rtol=0.1)


@pytest.mark.filterwarnings("ignore")
def test_flow_landmarks_are_those_of_a_run_on_the_groups():
    """Carrying the members along changes nothing about the landmarks of the user, uniform ones included."""
    options = MorphOptions(landmark_probes=50, show_progress=False)
    grouped = create_grouped_cartogram("flow", members(), by="group", size="pop", landmarks=cities(), options=options)
    groups = members().dissolve("group", aggfunc="sum")
    direct = create_flow_cartogram(groups, "pop", landmarks=cities(), options=options)
    for uniform in (False, True):
        got = grouped.cartogram.get_landmarks(uniform=uniform)["cities"]
        want = direct.get_landmarks(uniform=uniform)["cities"]
        np.testing.assert_allclose(
            shapely.get_coordinates(got.geometry), shapely.get_coordinates(want.geometry), atol=0.5
        )


def quadrants():
    """Two parents with four children each, listed in an order that does not follow where they are."""
    offsets = [(1, 1), (-1, -1), (-1, 1), (1, -1)]
    cells = [
        box(x0 + 10 * min(x, 0), 10 * min(y, 0), x0 + 10 * max(x, 0), 10 * max(y, 0))
        for x0 in (0, 100)
        for x, y in offsets
    ]
    children = gpd.GeoDataFrame({"g": ["a"] * 4 + ["b"] * 4}, geometry=cells, crs="EPSG:5070")
    parents = gpd.GeoDataFrame(index=["a", "b"], geometry=[box(0, 0, 30, 30), box(50, 0, 80, 30)], crs="EPSG:5070")
    return parents, children, offsets * 2


@pytest.mark.parametrize("strategy", ["treemap", "radial", "radial_treemap"])
def test_subdivide_by_position_keeps_the_arrangement(strategy):
    parents, children, offsets = quadrants()
    options = {"cuts": "positions"} if strategy == "radial_treemap" else {}
    filled, _ = subdivide(
        parents, children, by="g", method="proportional", by_position=True, strategy=strategy, **options
    )
    for part, key, (x, y) in zip(filled.geometry, filled["g"], offsets, strict=True):
        center = parents.geometry[key].centroid
        assert np.sign(part.centroid.x - center.x) == x
        assert np.sign(part.centroid.y - center.y) == y
    np.testing.assert_allclose(filled.area, 30 * 30 / 4)


def test_subdivide_by_position_conflicts():
    parents, children, _ = quadrants()
    with pytest.raises(ValueError, match="needs strategy"):
        subdivide(parents, children, by="g", method="proportional", by_position=True, strategy="sequential")
    with pytest.raises(ValueError, match="give one of them"):
        subdivide(parents, children, by="g", method="proportional", by_position=True, positions=[(0, 0)] * 4)


def test_columns_that_do_not_nest():
    gdf = members()
    gdf.iloc[0, gdf.columns.get_loc("region")] = "east"
    with pytest.raises(ValueError, match="do not nest"):
        create_grouped_cartogram("voronoi", gdf, by=["region", "group"])


def test_noncontiguous_landmarks_scale_with_their_region():
    gdf = gpd.GeoDataFrame({"v": [4.0, 1.0]}, geometry=[box(0, 0, 2, 2), box(2, 0, 4, 2)], crs="EPSG:5070")
    marks = gpd.GeoDataFrame(geometry=[Point(3.5, 1), box(2.5, 0.5, 3.5, 1.5), Point(9, 9)], crs="EPSG:5070")
    out = create_noncontiguous_cartogram(gdf, "v", landmarks={"marks": marks}).landmarks["marks"]
    assert out.geometry.iloc[0].equals_exact(Point(3.25, 1), 1e-9)
    assert out.geometry.iloc[1].area == pytest.approx(0.25)
    assert out.geometry.iloc[2].equals(Point(9, 9))


def test_explode_moves_landmarks_with_their_region():
    gdf = gpd.GeoDataFrame(geometry=[box(0, 0, 2, 2), box(1, 0, 3, 2)])
    marks = gpd.GeoDataFrame(geometry=[Point(0.5, 1), Point(2.5, 1), Point(10, 10)])
    out, moved_sets = explode_geodataframe(gdf, 0.0, landmarks={"marks": marks})
    moved = moved_sets["marks"]
    for i in (0, 1):
        dx = out.geometry.iloc[i].bounds[0] - gdf.geometry.iloc[i].bounds[0]
        assert moved.geometry.iloc[i].x - marks.geometry.iloc[i].x == pytest.approx(dx)
    assert moved.geometry.iloc[2].equals(Point(10, 10))
