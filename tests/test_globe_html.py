"""Tests for the rotatable globes (``to_globe_html``)."""

import json
import re

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import MultiPolygon, Point, box

from carto_flow import to_globe_html
from carto_flow.noncontiguous_cartogram import create_noncontiguous_cartogram


def _blocks() -> gpd.GeoDataFrame:
    geometries = [box(x, y, x + 20, y + 20) for x in (-20, 0) for y in (-20, 0)]
    return gpd.GeoDataFrame({"name": list("abcd"), "value": [1.0, 10.0, 100.0, 1000.0]}, geometry=geometries, crs=4326)


def _part(page: str, name: str):
    return json.loads(re.search(rf"^const {name} = (.*);$", page, re.M).group(1))


def test_features_colors_and_tooltip():
    page = to_globe_html(_blocks(), facecolor="value", norm="log")
    features = _part(page, "data")["features"]
    assert len({f["properties"]["color"] for f in features}) == 4
    assert features[1]["properties"]["values"] == [["name", "b"], ["value", "10"]]
    guide = _part(page, "settings")["guide"]
    assert guide["label"] == "value"
    assert guide["ticks"] == ["1", "31.6", "1k"]


def test_outer_rings_are_clockwise_with_short_edges():
    # d3 reads a counterclockwise ring as the rest of the sphere and joins vertices by great circles
    for feature in _part(to_globe_html(_blocks()), "data")["features"]:
        ring = np.array(feature["geometry"]["coordinates"][0][0])
        assert not shapely.is_ccw(shapely.linearrings(ring))
        assert np.abs(np.diff(ring, axis=0)).max() <= 1.02


def test_the_cut_at_longitude_180_is_not_a_border():
    halves = MultiPolygon([box(170, -10, 180, 10), box(-180, -10, -170, 10)])
    page = to_globe_html(gpd.GeoDataFrame(geometry=[halves], crs=4326))
    for line in _part(page, "borders")["coordinates"]:
        xy = np.array(line)
        assert not ((np.abs(xy[:-1, 0]) == 180) & (np.abs(xy[1:, 0]) == 180)).any()


def test_points_categories_and_projected_input():
    points = gpd.GeoDataFrame({"kind": ["x", "y"]}, geometry=[Point(0, 0), Point(10, 10)], crs=4326)
    page = to_globe_html(points.to_crs("+proj=cea"), facecolor="kind", cmap={"x": "red"})
    features = _part(page, "data")["features"]
    assert features[0]["geometry"]["type"] == "MultiPoint"
    assert features[0]["properties"]["color"] == "#ff0000"
    assert [item[0] for item in _part(page, "settings")["guide"]["items"]] == ["x", "y"]


def test_result_file_and_notebook_display(tmp_path):
    result = create_noncontiguous_cartogram(_blocks(), "value", local_equal_area=True)
    path = tmp_path / "globe.html"
    page = to_globe_html(result, path, title="A & B", view=(5, 5))
    assert path.read_text(encoding="utf-8") == page
    assert "<title>A &amp; B</title>" in page
    assert 'integrity="sha384-' in page
    assert page._repr_html_().startswith('<iframe srcdoc="&lt;!doctype html&gt;')


def test_values_cannot_leave_the_script():
    gdf = _blocks().assign(name=["</script><b>", "b", "c", "d"])
    page = to_globe_html(gdf)
    assert "</script><b>" not in page
    assert _part(page, "data")["features"][0]["properties"]["values"][0][1] == "</script><b>"


def test_invalid_input():
    with pytest.raises(ValueError, match="tooltip columns"):
        to_globe_html(_blocks(), tooltip="nothing")
    with pytest.raises(ValueError, match="latitude of view"):
        to_globe_html(_blocks(), view=(0, 100))


def test_points_of_one_group_share_a_feature():
    points = gpd.GeoDataFrame({"kind": ["x"] * 3 + ["y"]}, geometry=[Point(i, 0) for i in range(4)], crs=4326)
    features = _part(to_globe_html(points, facecolor="kind"), "data")["features"]
    assert [len(f["geometry"]["coordinates"]) for f in features] == [3, 1]
