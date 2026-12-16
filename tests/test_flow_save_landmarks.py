"""Landmarks and displacement coordinates survive ``Cartogram.save`` and ``Cartogram.load``."""

import json

import geopandas as gpd
import numpy as np
import pytest
import shapely

import carto_flow.flow_cartogram as flow


def _cartogram(projection="auto", coords="points", landmarks=True, series=False):
    sphere = projection == "sphere"
    scale, crs = (1.0, 4326) if sphere else (1e5, 6933)
    boxes = [shapely.box(x * scale, 0, (x + 10) * scale, 10 * scale) for x in (0, 10)]
    gdf = gpd.GeoDataFrame({"v": [1.0, 3.0]}, geometry=shapely.segmentize(boxes, scale), crs=crs)
    marks = gpd.GeoDataFrame(geometry=shapely.points(np.array([[3, 4], [16, 6]]) * scale), crs=crs)
    x, y = np.meshgrid(np.linspace(2, 18, 4) * scale, np.linspace(2, 8, 3) * scale)
    given = {"points": np.column_stack([x.ravel(), y.ravel()]), "grid": (x, y), "mesh": np.dstack([x, y])}
    options = flow.MorphOptions(
        show_progress=False, n_iter=20, **({} if sphere else {"grid": 64, "landmark_probes": 30})
    )
    return flow.create_flow_cartogram(
        gdf,
        "v",
        landmarks=(marks.geometry if series else marks) if landmarks else None,
        displacement_coords=given[coords] if coords else None,
        options=options,
        projection=projection,
    )


def _round_trip(cartogram, tmp_path):
    path = tmp_path / "cartogram.json"
    cartogram.save(path)
    return flow.Cartogram.load(path)


def _landmark_xy(landmarks):
    geometries = landmarks.geometry.values if hasattr(landmarks, "geometry") else landmarks
    return shapely.get_coordinates(np.asarray(geometries, dtype=object))


@pytest.mark.parametrize("projection", ["auto", "sphere"])
def test_landmarks_round_trip(projection, tmp_path):
    cartogram = _cartogram(projection)
    loaded = _round_trip(cartogram, tmp_path)
    np.testing.assert_allclose(_landmark_xy(loaded.get_landmarks()), _landmark_xy(cartogram.get_landmarks()))


@pytest.mark.parametrize("projection", ["auto", "sphere"])
@pytest.mark.parametrize("fmt", ["points", "grid", "mesh"])
def test_coords_round_trip_in_their_format(projection, fmt, tmp_path):
    cartogram = _cartogram(projection, coords=fmt)
    loaded = _round_trip(cartogram, tmp_path)
    expected, actual = cartogram.get_coords(), loaded.get_coords()
    assert np.shape(actual) == np.shape(expected)
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected))


def test_uniform_correction_after_load(tmp_path):
    cartogram = _cartogram()
    loaded = _round_trip(cartogram, tmp_path)
    np.testing.assert_allclose(
        _landmark_xy(loaded.get_landmarks(uniform=True)), _landmark_xy(cartogram.get_landmarks(uniform=True))
    )
    np.testing.assert_allclose(loaded.get_coords(uniform=True), cartogram.get_coords(uniform=True))


def test_file_without_landmarks_or_coords(tmp_path):
    cartogram = _cartogram(coords=None, landmarks=False)
    loaded = _round_trip(cartogram, tmp_path)
    assert loaded.get_landmarks() is None
    assert loaded.get_coords() is None
    saved = json.loads((tmp_path / "cartogram.json").read_text())
    assert not {"landmarks", "source_landmarks", "coords", "source_coords", "probe_positions"} & set(saved)


def test_sphere_accepts_landmarks_as_a_geoseries():
    series = _cartogram("sphere", series=True).get_landmarks()
    frame = _cartogram("sphere").get_landmarks()
    np.testing.assert_allclose(_landmark_xy(series), _landmark_xy(frame))
