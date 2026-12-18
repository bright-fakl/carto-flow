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
        landmarks={"marks": marks.geometry.to_frame("geometry") if series else marks} if landmarks else None,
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


def test_landmarks_property_is_the_last_get_landmarks():
    cartogram = _cartogram()
    np.testing.assert_array_equal(
        _landmark_xy(cartogram.landmarks["marks"]), _landmark_xy(cartogram.get_landmarks()["marks"])
    )
    assert _cartogram(landmarks=False).landmarks is None


@pytest.mark.parametrize("projection", ["auto", "sphere"])
def test_landmarks_round_trip(projection, tmp_path):
    cartogram = _cartogram(projection)
    loaded = _round_trip(cartogram, tmp_path)
    np.testing.assert_allclose(
        _landmark_xy(loaded.get_landmarks()["marks"].geometry.values),
        _landmark_xy(cartogram.get_landmarks()["marks"].geometry.values),
    )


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
        _landmark_xy(loaded.get_landmarks(uniform=True)["marks"].geometry.values),
        _landmark_xy(cartogram.get_landmarks(uniform=True)["marks"].geometry.values),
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
    series = _cartogram("sphere", series=True).get_landmarks()["marks"].geometry.values
    frame = _cartogram("sphere").get_landmarks()["marks"].geometry.values
    np.testing.assert_allclose(_landmark_xy(series), _landmark_xy(frame))


def _sets_cartogram(**options):
    gdf = gpd.GeoDataFrame(
        {"v": [1.0, 3.0]},
        geometry=shapely.segmentize([shapely.box(x * 1e5, 0, (x + 10) * 1e5, 1e6) for x in (0, 10)], 1e5),
        crs=6933,
    )
    cities = gpd.GeoDataFrame(
        {"name": ["a", "b"]}, geometry=shapely.points([[3e5, 4e5], [16e5, 6e5]]), index=[7, 9], crs=6933
    )
    squares = gpd.GeoDataFrame(geometry=[shapely.box(1e5, 1e5, 2e5, 2e5)], crs=6933)
    options = flow.MorphOptions(show_progress=False, n_iter=20, grid=64, snapshot_every=5, **options)
    return flow.create_flow_cartogram(gdf, "v", landmarks={"cities": cities, "_squares": squares}, options=options)


def test_named_sets_keep_their_names_index_and_columns(tmp_path):
    cartogram = _sets_cartogram()
    for result in (cartogram, _round_trip(cartogram, tmp_path)):
        out = result.get_landmarks()
        assert list(out) == ["cities", "_squares"]
        assert out["cities"].index.tolist() == [7, 9]
        assert out["cities"]["name"].tolist() == ["a", "b"]
        assert out["_squares"].geom_type.tolist() == ["Polygon"]


def test_transient_sets_are_only_in_the_returned_state():
    cartogram = _sets_cartogram(landmark_probes=30)
    earlier = [s for s in cartogram.snapshots.snapshots if s.iteration != cartogram.best_iteration]
    assert earlier
    for snapshot in earlier:
        assert list(cartogram.get_landmarks(snapshot.iteration)) == ["cities"]
        assert list(cartogram.get_landmarks(snapshot.iteration, uniform=True)) == ["cities"]
        assert snapshot.landmarks[2] is None
    assert list(cartogram.get_landmarks(uniform=True)) == ["cities", "_squares"]


@pytest.mark.parametrize(
    ("landmarks", "message"),
    [
        (gpd.GeoDataFrame(geometry=[shapely.Point(5e5, 5e5)], crs=6933), "dict of named GeoDataFrames"),
        ({"cities": gpd.GeoSeries([shapely.Point(5e5, 5e5)], crs=6933)}, "must be a GeoDataFrame"),
    ],
)
def test_other_forms_of_landmarks_are_rejected(landmarks, message):
    gdf = gpd.GeoDataFrame({"v": [1.0]}, geometry=[shapely.box(0, 0, 1e6, 1e6)], crs=6933)
    with pytest.raises(TypeError, match=message):
        flow.create_flow_cartogram(gdf, "v", landmarks=landmarks)
