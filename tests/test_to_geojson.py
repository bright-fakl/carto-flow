"""to_geojson on every cartogram result returns the rows of to_geodataframe as GeoJSON."""

from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from carto_flow.flow_cartogram import CartogramWorkflow, MorphOptions, create_flow_cartogram
from carto_flow.noncontiguous_cartogram import create_noncontiguous_cartogram
from carto_flow.symbol_cartogram import PackingLayout, create_symbol_cartogram
from carto_flow.voronoi_cartogram import ExactBackend, VoronoiOptions, create_voronoi_cartogram


def _gdf() -> gpd.GeoDataFrame:
    rng = np.random.default_rng(3)
    geoms = [box(c, r, c + 1, r + 1) for r in range(3) for c in range(3)]
    return gpd.GeoDataFrame(
        {"population": rng.integers(100, 10_000, size=9).astype(float), "name": [f"r{i}" for i in range(9)]},
        geometry=geoms,
    )


def _flow():
    return create_flow_cartogram(_gdf(), "population", options=MorphOptions(grid=32, n_iter=5, show_progress=False))


def _workflow():
    workflow = CartogramWorkflow(_gdf(), "population", options=MorphOptions(grid=32, n_iter=5, show_progress=False))
    workflow.morph()
    return workflow


def _noncontiguous():
    return create_noncontiguous_cartogram(_gdf(), "population")


def _voronoi():
    return create_voronoi_cartogram(_gdf(), backend=ExactBackend(), options=VoronoiOptions(n_iter=5))


def _symbol():
    return create_symbol_cartogram(_gdf(), "population", layout=PackingLayout(max_iterations=20), show_progress=False)


@pytest.mark.parametrize("make", [_flow, _workflow, _noncontiguous, _voronoi, _symbol])
def test_to_geojson_matches_to_geodataframe(make, tmp_path):
    result = make()
    frame = result.to_geodataframe()

    text = result.to_geojson()
    data = json.loads(text)
    assert data["type"] == "FeatureCollection"
    assert len(data["features"]) == len(frame)
    assert [f["properties"]["name"] for f in data["features"]] == list(frame["name"])

    path = tmp_path / "out.geojson"
    assert result.to_geojson(path) is None
    assert path.read_text(encoding="utf-8") == text


def test_to_geojson_writes_wgs84():
    gdf = _gdf()
    gdf.geometry = gdf.geometry.scale(1e5, 1e5, origin=(0, 0))
    gdf = gdf.set_crs("EPSG:3857")
    result = create_noncontiguous_cartogram(gdf, "population")
    coords = json.loads(result.to_geojson())["features"][0]["geometry"]["coordinates"]
    assert abs(coords[0][0][0]) < 180
    assert abs(coords[0][0][1]) < 90
