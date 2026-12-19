"""Landmarks of symbol and Voronoi cartograms on the sphere."""

import geopandas as gpd
import numpy as np
import pyproj
import pytest
import shapely
from shapely.geometry import MultiPolygon, Point, Polygon, box

from carto_flow.geo_utils.region_landmarks import map_by_region
from carto_flow.geo_utils.sphere_landmarks import place_landmarks_on_sphere
from carto_flow.symbol_cartogram import create_symbol_cartogram
from carto_flow.voronoi_cartogram import VoronoiCartogram, create_voronoi_cartogram

WGS84 = pyproj.CRS.from_epsg(4326)
GEOD = WGS84.get_geod()


def _km(a, b):
    return GEOD.inv(a.x, a.y, b.x, b.y)[2] / 1000.0


def _place(points, region, cell):
    return place_landmarks_on_sphere(points, gpd.GeoSeries([region], crs=WGS84), [cell], WGS84)


@pytest.mark.parametrize(
    ("region", "points"),
    [
        (box(-180, 75, 180, 90), [Point(0, 85), Point(90, 85), Point(180, 85), Point(-90, 78), Point(30, 89.5)]),
        (MultiPolygon([box(165, -10, 180, 10), box(-180, -10, -165, 10)]), [Point(170, 5), Point(-170, -5)]),
        (box(165, -10, 195, 10), [Point(170, 5), Point(-170, -5)]),
    ],
    ids=["north pole", "split at 180", "longitudes beyond 180"],
)
def test_a_cell_equal_to_its_region_keeps_the_landmarks(region, points):
    placed = _place(points, region, region)
    assert max(_km(a, b) for a, b in zip(points, placed, strict=True)) < 1.0


def test_orientation_is_carried_over_a_pole():
    # an L-shaped region, and the same shape moved along the meridians 0 and 180 over the north pole
    corners = [(-300, -300), (300, -300), (300, 0), (0, 0), (0, 300), (-300, 300)]
    outline = shapely.get_coordinates(shapely.segmentize(Polygon(corners), 20))
    marks = [(-200, -200), (150, -150), (-200, 150)]

    def on_earth(xy, lon, lat, turn):
        x, y = np.asarray(xy, dtype=float).T
        lons, lats, _ = GEOD.fwd(
            np.full(len(x), lon), np.full(len(x), lat), np.degrees(np.arctan2(x, y)) + turn, np.hypot(x, y) * 1000
        )
        return np.column_stack([lon + (np.asarray(lons) - lon + 180.0) % 360.0 - 180.0, lats])

    region = Polygon(on_earth(outline, 0.0, 83.0, 0.0))
    cell = Polygon(on_earth(outline, 180.0, 83.0, 180.0))
    placed = _place(list(shapely.points(on_earth(marks, 0.0, 83.0, 0.0))), region, cell)
    expected = shapely.points(on_earth(marks, 180.0, 83.0, 180.0))
    assert max(_km(a, b) for a, b in zip(placed, expected, strict=True)) < 40.0


def test_landmarks_of_a_region_beyond_a_hemisphere_stay_with_a_warning():
    point = Point(10, 10)
    with pytest.warns(UserWarning, match="stay where they are"):
        placed = _place([point], box(-170, -60, 170, 60), box(0, 0, 10, 10))
    assert placed[0].equals(point)


def test_map_by_region_puts_the_parts_of_a_landmark_together():
    regions = [box(0, 0, 10, 10), box(20, 0, 30, 10)]
    marks = [MultiPolygon([box(1, 1, 2, 2), box(21, 1, 22, 2), box(50, 0, 51, 1)]), Point(385, 5), Point(50, 50)]
    seen = []

    def move(k, shapes):
        seen.append(k)
        return [shapely.transform(s, lambda c: c + np.array([0.0, 20.0])) for s in shapes]

    out = map_by_region(marks, regions, move)
    assert sorted(seen) == [0, 1]
    assert out[0].equals(MultiPolygon([box(1, 21, 2, 22), box(21, 21, 22, 22), box(50, 0, 51, 1)]))
    assert out[1].equals(Point(385, 25))  # longitude 385 is longitude 25
    assert out[2].equals(marks[2])


@pytest.fixture(scope="module")
def globe():
    """Regions around the earth, one of them split at longitude 180, one around the north pole."""
    regions = [box(lon, -30, lon + 60, 30) for lon in (-150, -90, -30, 30, 90)]
    regions.append(MultiPolygon([box(150, -30, 180, 30), box(-180, -30, -150, 30)]))
    regions.append(shapely.segmentize(box(-180, 60, 180, 90), 90))
    return gpd.GeoDataFrame({"v": [1.0, 3, 1, 2, 1, 2, 1]}, geometry=regions, crs=WGS84)


def _marks(globe):
    points = gpd.GeoDataFrame(
        {"name": list("abcdefg")}, geometry=list(globe.geometry.representative_point()), crs=globe.crs
    )
    areas = gpd.GeoDataFrame(geometry=list(points.geometry.buffer(3)), crs=globe.crs)
    return {"points": points, "areas": areas}


def _check(result, shapes, globe):
    assert list(result.landmarks) == ["points", "areas"]
    assert list(result.landmarks["points"]["name"]) == list("abcdefg")
    for name, frame in result.landmarks.items():
        assert frame.crs == globe.crs, name
        assert frame.is_valid.all(), name
        for mark, shape in zip(frame.geometry, shapes, strict=True):
            assert shape.buffer(0.1).contains(mark.representative_point()), name


@pytest.mark.parametrize("projection", ["auto", "sphere"])
def test_voronoi_places_landmarks_on_the_sphere(globe, projection, tmp_path):
    result = create_voronoi_cartogram(globe, weights="v", projection=projection, landmarks=_marks(globe))
    assert result.projection == "sphere"
    _check(result, result.cells, globe)
    result.save(tmp_path / "v.json")
    loaded = VoronoiCartogram.load(tmp_path / "v.json")
    loaded._place_landmarks()
    _check(loaded, loaded.cells, globe)


@pytest.mark.parametrize("projected", [False, True])
def test_symbol_places_landmarks_on_the_sphere(globe, projected):
    gdf, marks = globe, _marks(globe)
    if projected:
        plane = "+proj=cea +datum=WGS84"
        gdf, marks = globe.to_crs(plane), {name: frame.to_crs(plane) for name, frame in marks.items()}
    result = create_symbol_cartogram(gdf, "v", projection="sphere", landmarks=marks, show_progress=False)
    for cartogram in (result, result.restyle(symbol="hexagon")):
        symbols = cartogram.symbols.geometry
        if projected:
            assert cartogram.landmarks["points"].crs == gdf.crs
            # longitude and latitude to compare with the symbols; the pieces split at 180 stay split
            marks_back = {name: frame.to_crs(WGS84) for name, frame in cartogram.landmarks.items()}
            for frame in marks_back.values():
                for mark, shape in zip(frame.geometry, symbols, strict=True):
                    assert shape.buffer(0.1).contains(mark.representative_point())
        else:
            _check(cartogram, symbols, globe)
