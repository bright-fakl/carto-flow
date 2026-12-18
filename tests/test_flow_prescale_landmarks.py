"""The pre-scaling moves the landmarks and the displacement coordinates with their component."""

import warnings

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import box

import carto_flow.flow_cartogram as flow
from carto_flow.geo_utils.prescale import prescale_connected_components, prescale_scalings, scale_points


def _two_far_squares():
    gdf = gpd.GeoDataFrame({"v": [1.0, 4.0]}, geometry=[box(0, 0, 1, 1), box(3, 0, 4, 1)])
    rng = np.random.default_rng(0)
    points = np.vstack([
        np.column_stack([rng.uniform(0, 1, 300), rng.uniform(0, 1, 300)]),
        np.column_stack([rng.uniform(3, 4, 300), rng.uniform(0, 1, 300)]),
    ])
    return gdf, points, np.repeat([0, 1], 300)


def _options():
    return flow.MorphOptions(show_progress=False, grid=128, component_scaling="prescale", mean_tol=0.005, max_tol=0.01)


def test_landmarks_stay_in_their_region_with_prescale_components():
    gdf, points, owner = _two_far_squares()
    cartogram = flow.create_flow_cartogram(
        gdf,
        "v",
        landmarks={"marks": gpd.GeoDataFrame(geometry=gpd.GeoSeries(shapely.points(points)))},
        options=_options(),
    )
    geoms = list(cartogram.get_geometry())
    carried = shapely.get_coordinates(np.asarray(cartogram.get_landmarks()["marks"].geometry.values, dtype=object))
    for r in (0, 1):
        assert shapely.contains(geoms[r], shapely.points(carried[owner == r])).mean() > 0.99


def test_displacement_coordinates_are_scaled_with_prescale_coords():
    gdf, points, owner = _two_far_squares()
    options = _options().copy_with(prescale_coords=True)
    cartogram = flow.create_flow_cartogram(gdf, "v", displacement_coords=points, options=options)
    geoms = list(cartogram.get_geometry())
    carried = np.asarray(cartogram.get_coords())
    for r in (0, 1):
        assert shapely.contains(geoms[r], shapely.points(carried[owner == r])).mean() > 0.99


def test_displacement_coordinates_are_not_scaled_by_default():
    """A grid that is carried along to show the deformation of the plane is not affected by the pre-scaling: its points
    start where they are given, so most points of the unit square that is scaled down to 0.4 of its area are not inside it."""
    gdf, points, owner = _two_far_squares()
    cartogram = flow.create_flow_cartogram(gdf, "v", displacement_coords=points, options=_options())
    geoms = list(cartogram.get_geometry())
    carried = np.asarray(cartogram.get_coords())
    inside = shapely.contains(geoms[0], shapely.points(carried[owner == 0])).mean()
    assert inside < 0.7


def test_scale_points_scales_like_the_geometries():
    geoms = [box(0, 0, 2, 2), box(10, 0, 12, 2)]
    values = np.array([1.0, 3.0])
    scalings = prescale_scalings(geoms, values, target_density=0.5)  # target areas 2 and 6
    scaled = prescale_connected_components(geoms, values, 0.5)
    points = np.array([[0.0, 0.0], [2.0, 2.0], [10.0, 0.0], [5.0, 5.0]])
    moved, log_scaling = scale_points(points, geoms, scalings)
    # the corners of a square follow the corners of the scaled geometry
    np.testing.assert_allclose(moved[:2], [scaled[0].bounds[:2], scaled[0].bounds[2:]])
    np.testing.assert_allclose(moved[2], scaled[1].bounds[:2])
    np.testing.assert_allclose(moved[3], points[3])  # outside every geometry
    np.testing.assert_allclose(log_scaling, [np.log(scaled[0].area / 4)] * 2 + [np.log(scaled[1].area / 4), 0.0])


@pytest.mark.parametrize("domain", ["plane", "sphere"])
@pytest.mark.parametrize(
    ("landmark", "warns"),
    [
        (shapely.Point(5, 5), False),
        (shapely.Point(15, 5), True),
        (shapely.LineString([(5, 5), (15, 5)]), True),
    ],
)
def test_prescale_warns_for_landmarks_outside_every_geometry(domain, landmark, warns):
    crs = 4326 if domain == "sphere" else 6933
    scale = 1 if domain == "sphere" else 1e5
    regions = [shapely.box(0, 0, 10, 10), shapely.box(20, 0, 30, 10)]
    regions = [shapely.transform(g, lambda xy: xy * scale) for g in regions]
    gdf = gpd.GeoDataFrame({"v": [1.0, 4.0]}, geometry=shapely.segmentize(regions, scale), crs=crs)
    landmarks = gpd.GeoDataFrame(geometry=[shapely.transform(landmark, lambda xy: xy * scale)], crs=crs)
    grid = {"grid": 64} if domain == "plane" else {}
    projection = {"projection": "sphere"} if domain == "sphere" else {}
    options = flow.MorphOptions(component_scaling="prescale", n_iter=2, show_progress=False, **grid)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        flow.create_flow_cartogram(gdf, "v", landmarks={"marks": landmarks}, options=options, **projection)
    messages = [str(w.message) for w in caught if "outside every geometry" in str(w.message)]
    assert len(messages) == int(warns)
    if warns:
        assert messages[0].startswith("1 of 1 landmarks")
