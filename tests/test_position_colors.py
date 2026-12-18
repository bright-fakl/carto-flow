"""``position_colors``: colors by where a region is."""

import geopandas as gpd
import pytest
import shapely

from carto_flow import position_colors

CORNERS = ["black", "red", "blue", "white"]
# Southwest, southeast, northwest, northeast
SQUARES = [shapely.box(x, y, x + 1, y + 1) for y in (0, 1) for x in (0, 1)]


def test_corners_and_index():
    gdf = gpd.GeoDataFrame(geometry=SQUARES, index=list("abcd"))
    colors = position_colors(gdf, corners=CORNERS)
    assert colors.tolist() == ["#000000", "#ff0000", "#0000ff", "#ffffff"]
    assert colors.index.tolist() == list("abcd")
    assert position_colors(gdf.geometry, corners=CORNERS).equals(colors)


def test_groups_are_colored_on_their_own():
    far = [shapely.affinity.translate(s, 10, 0) for s in SQUARES]
    gdf = gpd.GeoDataFrame({"group": ["w"] * 4 + ["e"] * 4}, geometry=SQUARES + far)
    colors = position_colors(gdf, by="group", corners=CORNERS)
    assert colors[:4].tolist() == colors[4:].tolist() == position_colors(SQUARES, corners=CORNERS).tolist()
    assert position_colors(gdf, by=gdf["group"].to_numpy(), corners=CORNERS).equals(colors)


def test_no_extent_takes_the_middle():
    same = ["red", "red", "red", "red"]
    assert position_colors(SQUARES[:1], corners=same).tolist() == ["#ff0000"]
    row = position_colors(SQUARES[:2], corners=["black", "white", "black", "white"])
    assert row.tolist() == ["#000000", "#ffffff"]


@pytest.mark.parametrize(
    "data, options, message",
    [
        (SQUARES, {"corners": CORNERS[:3]}, "4 colors"),
        ([SQUARES[0], shapely.Polygon()], {}, "no geometry"),
        (SQUARES, {"by": ["a"]}, "one label per region"),
        (SQUARES, {"by": ["a", "a", None, "b"]}, "no label"),
    ],
)
def test_wrong_input(data, options, message):
    with pytest.raises(ValueError, match=message):
        position_colors(data, **options)
