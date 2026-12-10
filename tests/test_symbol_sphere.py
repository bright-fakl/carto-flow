"""Symbols of the whole earth (``layout="sphere"``)."""

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pytest
from shapely.geometry import box

from carto_flow import create_symbol_cartogram, plot_globe
from carto_flow.data import load_world
from carto_flow.geo_utils import geodesic_area
from carto_flow.symbol_cartogram import SphereLayout, SymbolCartogram

RADIUS = 6371007.18


def _angles(result):
    """Angle between every pair of symbol centers, and the angular radius of every symbol."""
    lon, lat = np.radians(result.symbols[["_symbol_x", "_symbol_y"]].to_numpy().T)
    unit = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    return np.arccos(np.clip(unit @ unit.T, -1, 1)), result.layout_result.sizes / RADIUS


def _overlap(result):
    """The largest overlap of two symbols, as a share of the smaller radius."""
    distance, radius = _angles(result)
    gap = distance - (radius[:, None] + radius[None, :])
    np.fill_diagonal(gap, np.inf)
    return max(0.0, -float((gap / np.minimum(radius[:, None], radius[None, :])).min()))


def _regions(boxes, values):
    return gpd.GeoDataFrame({"value": values}, geometry=[box(*b) for b in boxes], crs="EPSG:4326")


@pytest.fixture(scope="module")
def world():
    return load_world()


@pytest.fixture(scope="module")
def result(world):
    return create_symbol_cartogram(world, "pop_est", layout="sphere", show_progress=False)


def test_world(world, result):
    frame = result.to_geodataframe()
    assert result.status.name == "CONVERGED"
    assert frame.crs.to_epsg() == 4326
    assert len(frame) == len(world)
    assert frame.geometry.is_valid.all()
    assert _overlap(result) < 1e-3
    area = np.asarray(geodesic_area(frame))
    np.testing.assert_allclose(area / area.sum(), frame["pop_est"] / frame["pop_est"].sum(), rtol=2e-3)
    np.testing.assert_allclose(area.sum(), np.asarray(geodesic_area(world)).sum(), rtol=1e-2)
    assert result.placement_metrics["displacement_max"] < np.pi * RADIUS


def test_neighbors_across_longitude_180():
    regions = _regions([(170, -10, 180, 10), (-180, -10, -170, 10), (0, -10, 10, 10)], [1.0, 1.0, 1.0])
    result = create_symbol_cartogram(regions, "value", layout="sphere", show_progress=False)
    assert result.layout_result.adjacency[0, 1] > 0
    assert result.layout_result.adjacency[0, 2] == 0
    distance, radius = _angles(result)
    assert distance[0, 1] < 1.2 * (radius[0] + radius[1])
    assert np.abs(result.symbols["_symbol_x"].to_numpy()[:2]).min() > 150


def test_symbol_over_a_pole():
    regions = _regions([(-180, 80, 180, 90), (0, -10, 10, 10)], [1.0, 1.0])
    regions.geometry = regions.segmentize(90)  # no edge may span more than 180 degrees of longitude
    result = create_symbol_cartogram(regions, "value", layout="sphere", show_progress=False)
    assert result.symbols.geometry.is_valid.all()
    sine = lambda degrees: np.sin(np.radians(degrees))
    cap = 2 * np.pi * RADIUS**2 * (1 - sine(80))
    square = RADIUS**2 * np.radians(10) * (sine(10) - sine(-10))
    np.testing.assert_allclose(geodesic_area(result.symbols), (cap + square) / 2, rtol=1e-2)


def test_restyle_save_and_draw(world, result, tmp_path):
    hexagons = result.restyle(symbol="hexagon", scale=0.9)
    assert hexagons.symbols.geometry.is_valid.all()
    assert hexagons.symbols.total_bounds[0] >= -180
    result.save(tmp_path / "symbols.json")
    assert SymbolCartogram.load(tmp_path / "symbols.json").symbols.crs.to_epsg() == 4326
    assert plot_globe(result, "pop_est").collections
    plt.close("all")


def test_zero_and_missing_values(world):
    values = world["pop_est"].astype(float).copy()
    values[0], values[1] = 0.0, np.nan
    with pytest.warns(UserWarning, match="null"):
        result = create_symbol_cartogram(world.assign(v=values), "v", layout="sphere", show_progress=False)
    assert len(result.symbols) == len(world) - 1
    assert result.symbols.geometry.is_empty.sum() == 1
    assert result.symbols.total_bounds[0] >= -180


def test_arguments(world):
    with pytest.raises(ValueError, match="coordinate system"):
        create_symbol_cartogram(world.set_crs(None, allow_override=True), "pop_est", layout="sphere")
    with pytest.raises(ValueError, match="group_by"):
        create_symbol_cartogram(world, "pop_est", group_by="continent", layout="sphere")
    for options in ({"spacing": -1}, {"max_iterations": 1.5}, {"origin_weight": -1}):
        with pytest.raises(ValueError):
            SphereLayout(**options)
