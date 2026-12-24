"""Squares and rectangles of the centroid and packing layouts on the sphere."""

import warnings

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pytest
import shapely
from shapely.geometry import Point, box

from carto_flow import orthographic, plot_globe, to_globe_html
from carto_flow.geo_utils.plane import to_plane
from carto_flow.symbol_cartogram import CentroidLayout, PackingLayout, create_layout, create_symbol_cartogram
from carto_flow.symbol_cartogram.layouts._aspect import geometry_aspects
from carto_flow.symbol_cartogram.layouts._oriented import separating_axis
from carto_flow.symbol_cartogram.layouts._pairs import (
    PUSH_RULES,
    SPHERE_BOX_MARGIN,
    measure,
    pair_reach,
    symbol_extents,
)
from carto_flow.symbol_cartogram.layouts._shapes import read_shapes
from carto_flow.symbol_cartogram.layouts._sphere import angular_radii, local_aspects

LAYOUTS = [CentroidLayout, PackingLayout]


def _regions(boxes, values=None):
    geometry = gpd.GeoSeries([box(*b) for b in boxes], crs="EPSG:4326").segmentize(1)
    return gpd.GeoDataFrame(
        {"value": values or [1.0] * len(boxes), "g": [i % 2 for i in range(len(boxes))]}, geometry=geometry
    )


# regions on both sides of longitude 180 at high latitude, and a block at the equator
SEAM = [(160, 55, 180, 75), (-180, 55, -160, 75), (140, 55, 160, 75), (-160, 55, -140, 75), (0, -10, 20, 10)]
# a cap around the north pole; the first region is centered on the pole itself
POLE = [(-180, 80, 180, 90), (-30, 62, 30, 80), (60, 62, 120, 80), (150, 62, 180, 80), (-120, 62, -60, 80)]


def _overlaps(symbols):
    """Pairs of drawn symbols that overlap by more than 0.5 % of the smaller one, each pair in its own projection."""
    centers = np.radians(symbols[["_symbol_x", "_symbol_y"]].to_numpy())
    unit = np.column_stack([
        np.cos(centers[:, 1]) * np.cos(centers[:, 0]),
        np.cos(centers[:, 1]) * np.sin(centers[:, 0]),
        np.sin(centers[:, 1]),
    ])
    count = 0
    for i in range(len(symbols)):
        for j in range(i + 1, len(symbols)):
            if unit[i] @ unit[j] < 0.5:  # far apart
                continue
            x, y, z = unit[i] + unit[j]
            # rounded: PROJ gives infinities for a center within a fraction of a meter of a pole
            lon, lat = np.degrees([np.arctan2(y, x), np.arctan2(z, np.hypot(x, y))]).round(3)
            pair = gpd.GeoSeries(symbols.geometry.iloc[[i, j]].values, crs=4326).to_crs(
                f"+proj=laea +lat_0={lat} +lon_0={lon}"
            )
            first, second = shapely.make_valid(pair.values)
            count += first.intersection(second).area > 0.005 * min(first.area, second.area)
    return count


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("boxes", [SEAM, POLE], ids=["seam", "pole"])
@pytest.mark.parametrize("aspect", [None, 2.0])
def test_boxes_do_not_overlap(layout, boxes, aspect):
    shape = "square" if aspect is None else "rectangle"
    result = create_symbol_cartogram(
        _regions(boxes),
        "value",
        layout=layout(shape=shape),
        aspect=aspect,
        projection="sphere",
        show_progress=False,
    )
    assert result.layout_result.projection == "sphere"
    assert _overlaps(result.symbols) == 0


@pytest.mark.parametrize("layout", LAYOUTS)
def test_symbol_on_the_pole(layout):
    # the first point is exactly on the pole, where no direction is north
    points = gpd.GeoDataFrame(
        {"value": [1.0] * 5},
        geometry=[Point(0, 90), Point(0, 85), Point(90, 85), Point(180, 85), Point(-90, 85)],
        crs="EPSG:4326",
    )
    cap = gpd.GeoSeries([box(-180, 75, 180, 90)], crs="EPSG:4326").segmentize(1).iloc[0]
    result = create_symbol_cartogram(
        points,
        "value",
        layout=layout(shape="rectangle"),
        aspect=2.0,
        boundary=cap,
        projection="sphere",
        show_progress=False,
    )
    symbols = result.symbols
    assert _overlaps(symbols) == 0
    # the rectangles have the area they stand for, also at the pole
    areas = symbols.geometry.to_crs("+proj=laea +lat_0=90 +lon_0=0").area
    np.testing.assert_allclose(areas, np.pi * symbols["_symbol_size"].iloc[0] ** 2 * 4 / np.pi, rtol=0.01)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("push_rule", PUSH_RULES)
@pytest.mark.parametrize("spacing", [0.0, 0.05])
def test_coincident_tiles_separate(layout, push_rule, spacing):
    data = _regions(SEAM[:2])
    data["n"] = [3, 2]
    result = create_symbol_cartogram(
        data,
        "value",
        tile_count="n",
        layout=layout(shape="square", push_rule=push_rule, spacing=spacing),
        collapse_group=1.0,
        projection="sphere",
        show_progress=False,
    )
    assert len(result.symbols) == 5
    assert np.isfinite(result.symbols[["_symbol_x", "_symbol_y"]].to_numpy()).all()
    # with no spacing the approximation per pair can leave a sliver
    assert _overlaps(result.symbols) == 0 or spacing == 0


@pytest.mark.parametrize("layout", LAYOUTS)
def test_group_by_point_input_and_export(layout, tmp_path):
    grouped = create_symbol_cartogram(
        _regions(SEAM),
        "value",
        group_by="g",
        collapse_group=0.5,
        layout=layout(shape="square", spacing=0.05)
        if layout is CentroidLayout
        else layout(shape="square", group_weight=0.5),
        projection="sphere",
        show_progress=False,
    )
    assert _overlaps(grouped.symbols) == 0

    points = gpd.GeoDataFrame(
        {"value": [1.0, 2.0, 3.0]}, geometry=[Point(170, 60), Point(-170, 62), Point(0, 0)], crs="EPSG:4326"
    )
    result = create_symbol_cartogram(
        points,
        "value",
        layout=layout(shape="square"),
        boundary=_regions([(-180, -20, 180, 70)]).geometry.iloc[0],
        size_normalization="max",
        projection="sphere",
        show_progress=False,
    )
    assert _overlaps(result.symbols) == 0
    assert plot_globe(result, "value").collections
    result.plot(projection=orthographic((180, 60)))
    plt.close("all")
    to_globe_html(result, tmp_path / "globe.html")
    assert (tmp_path / "globe.html").stat().st_size > 0


@pytest.mark.parametrize("layout", LAYOUTS)
def test_auto_uses_the_sphere_for_the_world(layout):
    data = _regions([*SEAM, (-100, -40, -80, -20), (60, 0, 80, 20)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = create_layout(data, "value", layout=layout(shape="square"), show_progress=False)
    assert result.projection == "sphere"


def test_ratios_from_the_geometry_are_read_in_the_projection_of_each_region():
    # 40 degrees of longitude at 70 degrees north are narrower than the plane of the layout shows them
    data = _regions([(0, 65, 40, 75), (0, -5, 40, 5)])
    result = create_layout(
        data,
        "value",
        layout=CentroidLayout(shape="rectangle"),
        aspect="geometry",
        projection="sphere",
        show_progress=False,
    )
    high, equator = result.aspects
    assert 1.0 < high < 2.0
    assert equator == pytest.approx(4.0, rel=0.05)
    plane = to_plane(data).geometry.values
    assert geometry_aspects(plane, "geometry")[0] > 3 * high
    np.testing.assert_allclose(local_aspects(read_shapes(data)[0], "geometry"), [high, equator])


def test_boxes_along_the_equator_are_boxes_of_the_plane():
    base = np.array([[1.0, 0.0, 0.0]])
    second = np.array([[np.cos(0.3), np.sin(0.3), 0.0]])
    reach = np.array([[0.1, 0.2, 0.3, 0.1]])
    for rule in PUSH_RULES:
        dist, touch, normal = separating_axis(base, second - base, reach, 0.0, rule)
        planar = measure(np.array([[0.3, 0.0]]), np.array([[0.4, 0.3]]), 0.0, rule=rule)
        np.testing.assert_allclose([dist[0], touch[0]], [planar[0][0], planar[1][0]])
        assert normal[0] @ base[0] < normal[0] @ second[0]


def test_extents_on_the_sphere_are_the_angles_of_the_drawn_half_sides():
    half_side = np.array([2e6])
    radii = angular_radii(half_side)
    extents = symbol_extents(radii, "rectangle", 4.0, sphere=True)
    np.testing.assert_allclose(extents[0], angular_radii(half_side[0] * np.array([2.0, 0.5])))
    np.testing.assert_allclose(symbol_extents(radii, "square", sphere=True)[0], np.repeat(radii, 2))
    pair = pair_reach(extents, np.array([0]), np.array([0]), sphere=True)
    np.testing.assert_allclose(pair[0], SPHERE_BOX_MARGIN * np.tile(extents[0], 2))


@pytest.mark.parametrize("layout", LAYOUTS)
def test_boxes_are_the_same_in_every_run(layout):
    def positions():
        result = create_symbol_cartogram(
            _regions(SEAM),
            "value",
            layout=layout(shape="square"),
            projection="sphere",
            show_progress=False,
        )
        return result.symbols[["_symbol_x", "_symbol_y"]].to_numpy()

    np.testing.assert_array_equal(positions(), positions())
