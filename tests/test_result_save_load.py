"""``save`` and ``load`` of the Voronoi and noncontiguous results."""

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from geopandas.testing import assert_geodataframe_equal

from carto_flow.noncontiguous_cartogram import NoncontiguousCartogram, create_noncontiguous_cartogram
from carto_flow.voronoi_cartogram import RasterBackend, VoronoiCartogram, VoronoiOptions, create_voronoi_cartogram

# An EPSG code, an ESRI system without one, and no coordinate system
CRS_CASES = ["EPSG:6933", "ESRI:54009", None]


def _regions(crs, scale=1e5):
    boxes = [shapely.box(x, y, x + 1, y + 1) for x in range(3) for y in range(2)]
    boxes = shapely.transform(np.asarray(boxes), lambda xy: xy * scale)
    return gpd.GeoDataFrame(
        {"value": [1.0, 2.0, 3.0, 2.0, 1.0, 3.0], "name": list("abcdef")},
        geometry=shapely.segmentize(boxes, scale / 4),
        crs=crs,
        index=pd.Index(list("uvwxyz"), name="id"),
    )


def _round_trip(result, tmp_path):
    path = tmp_path / "result.json"
    result.save(path)
    return type(result).load(path)


def _assert_same_export(loaded, result):
    assert_geodataframe_equal(loaded.to_geodataframe(), result.to_geodataframe(), check_dtype=False)


@pytest.mark.parametrize("crs", CRS_CASES)
def test_noncontiguous_round_trip(crs, tmp_path):
    result = create_noncontiguous_cartogram(_regions(crs), "value")
    loaded = _round_trip(result, tmp_path)
    _assert_same_export(loaded, result)
    assert_geodataframe_equal(loaded.source, result.source, check_dtype=False)
    np.testing.assert_array_equal(loaded.scale, result.scale)
    np.testing.assert_array_equal(loaded.capped, result.capped)
    np.testing.assert_allclose(loaded.area_error_pct, result.area_error_pct)
    assert loaded.projection == result.projection


def test_noncontiguous_round_trip_on_the_sphere(tmp_path):
    result = create_noncontiguous_cartogram(_regions(4326, scale=10), "value", projection="sphere")
    loaded = _round_trip(result, tmp_path)
    assert loaded.projection == "sphere"
    _assert_same_export(loaded, result)


@pytest.mark.parametrize("crs", CRS_CASES)
def test_voronoi_round_trip(crs, tmp_path):
    result = create_voronoi_cartogram(
        _regions(crs), backend=RasterBackend(resolution=60), options=VoronoiOptions(n_iter=3)
    )
    loaded = _round_trip(result, tmp_path)
    _assert_same_export(loaded, result)
    np.testing.assert_array_equal(loaded.positions, result.positions)
    assert loaded.metrics == result.metrics
    assert loaded.options == result.options
    assert loaded.convergence_history == result.convergence_history
    assert loaded.projection == result.projection
    assert loaded.history is None and loaded.premorph is None and loaded.landmarks is None


def test_voronoi_weights_landmarks_and_history(tmp_path):
    gdf = _regions("EPSG:6933")
    landmarks = gpd.GeoDataFrame({"city": ["p"]}, geometry=[shapely.Point(5e4, 5e4)], crs=gdf.crs)
    result = create_voronoi_cartogram(
        gdf,
        weights="value",
        landmarks={"marks": landmarks},
        backend=RasterBackend(resolution=60),
        options=VoronoiOptions(n_iter=3, record_history=True, record_cells=True),
    )
    loaded = _round_trip(result, tmp_path)
    _assert_same_export(loaded, result)
    np.testing.assert_allclose(loaded.area_errors, result.area_errors)
    assert_geodataframe_equal(loaded.landmarks["marks"], result.landmarks["marks"], check_dtype=False)
    assert loaded._weighted
    assert len(loaded.history.snapshots) == len(result.history.snapshots)
    for a, b in zip(loaded.history.snapshots, result.history.snapshots, strict=True):
        assert a.iteration == b.iteration
        np.testing.assert_array_equal(a.positions, b.positions)
        assert a.max_step == b.max_step
        assert shapely.equals_exact(np.asarray(a.cells), np.asarray(b.cells)).all()


def test_voronoi_file_that_stored_the_area_cv(tmp_path):
    options = VoronoiOptions(n_iter=2, record_history=True)
    result = create_voronoi_cartogram(_regions("EPSG:6933"), backend=RasterBackend(resolution=60), options=options)
    path = tmp_path / "result.json"
    result.save(path)
    data = json.loads(path.read_text())
    data["options"]["area_cv_tol"] = None
    data["metrics"].update(initial_area_cv=0.5, final_area_cv=0.1)
    data["convergence_history"] = [0.5, 0.1]
    for snapshot in data["history"]:
        snapshot["area_cv"] = snapshot.pop("max_step")
    path.write_text(json.dumps(data))
    loaded = VoronoiCartogram.load(path)
    assert loaded.metrics == result.metrics
    assert loaded.options == result.options
    assert loaded.convergence_history == []
    assert all(np.isnan(snapshot.max_step) for snapshot in loaded.history)
    np.testing.assert_array_equal(loaded.positions, result.positions)


def test_voronoi_premorph(tmp_path):
    result = create_voronoi_cartogram(
        _regions("EPSG:6933"),
        weights="value",
        premorph=True,
        backend=RasterBackend(resolution=60),
        options=VoronoiOptions(n_iter=2),
    )
    loaded = _round_trip(result, tmp_path)
    assert loaded.premorph.status == result.premorph.status
    assert_geodataframe_equal(loaded.premorph.to_geodataframe(), result.premorph.to_geodataframe(), check_dtype=False)


def test_voronoi_on_the_sphere(tmp_path):
    result = create_voronoi_cartogram(_regions(4326, scale=10), projection="sphere", options=VoronoiOptions(n_iter=2))
    loaded = _round_trip(result, tmp_path)
    assert loaded.projection == "sphere"
    _assert_same_export(loaded, result)


def test_load_names_a_file_of_another_class(tmp_path):
    path = tmp_path / "result.json"
    create_noncontiguous_cartogram(_regions("EPSG:6933"), "value").save(path)
    with pytest.raises(ValueError, match="is a saved NoncontiguousCartogram"):
        VoronoiCartogram.load(path)
    path.write_text("{}")
    with pytest.raises(ValueError, match="not a file written by"):
        NoncontiguousCartogram.load(path)
