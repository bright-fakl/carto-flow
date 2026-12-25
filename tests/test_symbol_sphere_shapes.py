"""The regions on the sphere that the sphere modes of the symbol and tile layouts measure."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import MultiPolygon, box

from carto_flow.symbol_cartogram import TileLayout, create_symbol_cartogram
from carto_flow.symbol_cartogram.layouts._shapes import bordering_pairs, lonlat, read_shapes
from carto_flow.symbol_cartogram.layouts.tiles import _on_sphere, _premorph


def _frame(geometries):
    return gpd.GeoDataFrame(
        {"value": np.ones(len(geometries))}, geometry=list(shapely.segmentize(geometries, 1.0)), crs="EPSG:4326"
    )


def test_the_middle_of_a_region_is_in_longitude_and_latitude_of_the_input():
    shapes, _ = read_shapes(_frame([box(0, 30, 10, 40)]))
    # the middle of the area on the globe: a little south of the middle latitude
    lat = np.radians(np.linspace(30, 40, 2001))
    spread = np.sin(np.radians(5)) / np.radians(5)  # the mean direction across the 10 degrees of longitude
    middle = np.degrees(np.arctan(np.sum(np.sin(lat) * np.cos(lat)) / (spread * np.sum(np.cos(lat) ** 2))))
    assert lonlat(shapes[0].center)[0] == pytest.approx([5.0, middle], abs=0.03)


def test_neighbors_across_longitude_180_and_across_a_pole():
    shapes, _ = read_shapes(
        _frame([box(170, 0, 180, 10), box(-180, 0, -170, 10), box(0, 80, 30, 90), box(180 - 30, 80, 180, 90)])
    )
    pairs = {(i, j) for i, j, _ in bordering_pairs(shapes)}
    assert pairs == {(0, 1)}
    shapes, _ = read_shapes(_frame([box(-180, 80, 0, 90), box(0, 80, 180, 90)]))
    assert [(i, j) for i, j, _ in bordering_pairs(shapes)] == [(0, 1)]


def test_a_region_of_several_polygons_has_an_outline():
    two = MultiPolygon([box(0, 0, 10, 10), box(20, 0, 22, 2)])
    shapes, _ = read_shapes(_frame([two, box(10, 0, 20, 10)]))
    problem = _on_sphere._SphereProblem.__new__(_on_sphere._SphereProblem)
    problem._vectors = _on_sphere._centers_of(shapes)
    share, _ = problem._coasts(shapes, 0.1)
    assert np.all((share > 0.4) & (share < 0.95))
    problem._near = np.zeros((2, 2), dtype=bool)
    problem.step = 0.1
    assert problem._nearby(shapes, 0.05)[0].tolist() == [0, 1]


def test_the_pre_morph_of_the_sphere_layout_runs_on_the_sphere(monkeypatch):
    asked = []

    def record(pieces, capacity, *args, sphere=False, **kwargs):
        asked.append(sphere)
        return pieces, False

    monkeypatch.setattr(_on_sphere, "morph_pieces", record)
    data = _frame([box(0, 0, 10, 10), box(10, 0, 20, 10)])
    create_symbol_cartogram(data, projection="sphere", layout=TileLayout(pre_morph=True), show_progress=False)
    assert asked == [True]
    assert _premorph.morph_pieces is not record
