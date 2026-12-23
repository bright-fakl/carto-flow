"""Tests for the globe views (``plot_globe``)."""

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyproj
import pytest
import shapely
from shapely.geometry import LineString, MultiPolygon, Point, box

from carto_flow import (
    MorphOptions,
    compact_coverage,
    create_flow_cartogram,
    create_symbol_cartogram,
    orthographic,
    partition_geometries,
    plot_globe,
    to_globe_html,
)
from carto_flow.data import load_world
from carto_flow.flow_cartogram.animation import animate_morph_history
from carto_flow.geo_utils.view import view_geometries
from carto_flow.noncontiguous_cartogram import create_noncontiguous_cartogram
from carto_flow.voronoi_cartogram import create_voronoi_cartogram


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _blocks() -> gpd.GeoDataFrame:
    """Four blocks around the equator."""
    geometries = shapely.segmentize([box(x, y, x + 20, y + 20) for x in (-20, 0) for y in (-20, 0)], 2)
    return gpd.GeoDataFrame({"value": [1.0, 2.0, 3.0, 4.0], "name": list("abcd")}, geometry=geometries, crs=4326)


def _vertices(result) -> np.ndarray:
    return np.vstack([path.vertices for c in result.collections for path in c.get_paths()])


def _outline(result) -> np.ndarray:
    return np.vstack([s for c in result.outlines for s in c.get_segments()])


def _drawn_area(result) -> float:
    total = 0.0
    for collection in result.collections:
        for path in collection.get_paths():
            # to_polygons simplifies in data units, which are as large as the globe
            path.should_simplify = False
            total += sum(shapely.Polygon(ring).area for ring in path.to_polygons() if len(ring) > 3)
    return total


def test_area_in_the_view_matches_the_area_on_the_sphere():
    cap = gpd.GeoDataFrame(geometry=[shapely.segmentize(box(-5, -5, 5, 5), 1)], crs=4326)
    result = plot_globe(cap, view=(0, 0))
    expected = np.radians(10) * 2 * np.sin(np.radians(5))
    assert _drawn_area(result) == pytest.approx(expected, rel=0.01)


def test_the_far_side_is_not_drawn():
    result = plot_globe(_blocks(), view=(180, 0))
    assert result.collections == []
    assert result.outlines[0].get_segments() == []


def test_a_region_over_the_horizon_is_cut():
    result = plot_globe(_blocks(), view=(90, 0))
    assert result.collections
    assert np.hypot(*_vertices(result).T).max() <= 1.0 + 1e-9
    assert _drawn_area(result) > 0


def test_the_cut_at_longitude_180_is_not_a_border():
    halves = MultiPolygon([box(170, -10, 180, 10), box(-180, -10, -170, 10)])
    gdf = gpd.GeoDataFrame(geometry=[shapely.segmentize(halves, 1)], crs=4326)
    result = plot_globe(gdf, view=(180, 0))
    outline = _outline(result)
    on_the_cut = (np.abs(outline[:, 0]) < 1e-9) & (np.abs(outline[:, 1]) < np.sin(np.radians(9)))
    assert not on_the_cut.any()
    assert _drawn_area(result) == pytest.approx(np.radians(20) * 2 * np.sin(np.radians(10)), rel=0.02)


def test_projected_input_gives_the_same_view():
    lonlat = plot_globe(_blocks(), view=(0, 0))
    projected = plot_globe(_blocks().to_crs("+proj=eqearth"), view=(0, 0))
    assert _drawn_area(projected) == pytest.approx(_drawn_area(lonlat), rel=0.01)


def test_default_view_is_the_middle_of_the_data():
    view = plot_globe(_blocks()).view
    np.testing.assert_allclose(view, (0, 0), atol=2)


def test_layers_share_the_view():
    first = plot_globe(_blocks(), view=(10, 10))
    points = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(180, 0)], crs=4326)
    second = plot_globe(points, facecolor="red", ax=first.ax)
    assert second.view == (10, 10)
    assert len(second.collections[0].get_offsets()) == 1
    with pytest.raises(ValueError, match="already holds a globe"):
        plot_globe(_blocks(), view=(0, 0), ax=first.ax)


@pytest.mark.parametrize("below", ["regions", "points"])
@pytest.mark.parametrize("above", ["regions", "points"])
def test_a_later_layer_is_drawn_above_an_earlier_one(below, above):
    layers = {"regions": _blocks(), "points": gpd.GeoDataFrame(geometry=[Point(0, 0)], crs=4326)}
    first = plot_globe(layers[below], view=(0, 0))
    second = plot_globe(layers[above], ax=first.ax)
    # the order in which matplotlib draws: by zorder, then by when the artist was added
    drawn = sorted(first.ax.get_children(), key=lambda artist: artist.get_zorder())
    earlier = [drawn.index(artist) for artist in first.collections + first.outlines]
    later = [drawn.index(artist) for artist in second.collections + second.outlines]
    assert max(earlier) < min(later)


def test_colors_do_not_depend_on_the_view():
    gdf = _blocks()
    far = gpd.GeoDataFrame({"value": [100.0], "name": ["e"]}, geometry=[box(170, 0, 180, 10)], crs=4326)
    gdf = pd.concat([gdf, far], ignore_index=True)
    for column in ("value", "name"):
        near = plot_globe(gdf, column, view=(0, 0), legend=False)
        wide = plot_globe(gdf, column, view=(80, 0), legend=False)
        a, b = near.collections[0], wide.collections[0]
        np.testing.assert_allclose(a.get_facecolor()[-1], b.get_facecolor()[len(b.get_facecolor()) - 1])
    near = plot_globe(gdf, "value", view=(0, 0), legend=False)
    assert near.collections[0].get_clim() == (1.0, 100.0)


def test_one_color_per_row():
    colors = ["red", "green", "blue", "black"]
    result = plot_globe(_blocks(), colors, view=(0, 0))
    assert len(np.unique(result.collections[0].get_facecolor(), axis=0)) == 4


@pytest.mark.parametrize(
    "build",
    [
        lambda g: create_flow_cartogram(g, "value", options=MorphOptions(grid=64, show_progress=False)),
        lambda g: create_flow_cartogram(
            g, "value", projection="sphere", options=MorphOptions(grid=64, show_progress=False)
        ),
        lambda g: create_noncontiguous_cartogram(g, "value", projection="sphere"),
        lambda g: partition_geometries(g.assign(share=0.5), "share", projection="sphere").set_geometry(
            "geometry_share"
        ),
        lambda g: create_voronoi_cartogram(g.to_crs("+proj=cea"), weights="value"),
        lambda g: create_symbol_cartogram(g.to_crs("+proj=laea"), "value"),
        lambda g: compact_coverage(g.to_crs("+proj=laea")),
    ],
    ids=["flow", "flow-sphere", "noncontiguous", "partitions", "voronoi", "symbol", "compaction"],
)
@pytest.mark.filterwarnings("ignore::UserWarning", "ignore::RuntimeWarning")
def test_every_cartogram_type_is_drawn(build):
    result = plot_globe(build(_blocks()), view=(0, 0))
    assert _drawn_area(result) > 0


def test_invalid_input():
    gdf = _blocks()
    with pytest.raises(ValueError, match="coordinate system"):
        plot_globe(gdf.set_crs(None, allow_override=True))
    with pytest.raises(TypeError, match="to_geodataframe"):
        plot_globe([1, 2])
    with pytest.raises(ValueError, match="latitude of view"):
        plot_globe(gdf, view=(0, 100))
    mixed = gpd.GeoDataFrame(geometry=[Point(0, 0), box(0, 0, 1, 1)], crs=4326)
    with pytest.raises(ValueError, match="separate calls"):
        plot_globe(mixed)


def test_style_argument():
    result = plot_globe(_blocks(), view=(0, 0), style="dark")
    assert result.ax.patches[0].get_facecolor() != plot_globe(_blocks(), view=(0, 0)).ax.patches[0].get_facecolor()


def _kenya():
    world = load_world()
    return world[world["name"] == "Kenya"]


@pytest.mark.parametrize(
    "view",
    [
        lambda k: k,
        lambda k: k.geometry,
        lambda k: k.geometry.iloc[0],
        lambda k: k.set_crs(None, allow_override=True),
        lambda k: k.to_crs("EPSG:3857"),
    ],
    ids=["frame", "series", "geometry", "no-crs", "projected"],
)
def test_view_centers_on_geometries(view):
    result = plot_globe(load_world(), view=view(_kenya()))
    assert result.view == pytest.approx((37.8, 0.3), abs=0.5)
    plt.close("all")


def test_view_of_geometries_across_longitude_180():
    result = plot_globe(load_world(), view=gpd.GeoSeries([box(170, -5, 180, 5), box(-180, -5, -170, 5)]))
    assert abs(result.view[0]) == pytest.approx(180.0)
    plt.close("all")


@pytest.mark.parametrize(
    "view",
    [
        box(-180, -90, 180, 90),
        gpd.GeoSeries([Point(0, 0), Point(180, 0)], crs="EPSG:4326"),
    ],
    ids=["whole-earth", "opposite"],
)
def test_view_without_a_center_raises(view):
    with pytest.raises(ValueError, match="no center"):
        plot_globe(load_world(), view=view)


def test_view_without_geometry_or_longitude_and_latitude_raises():
    with pytest.raises(ValueError, match="no geometry"):
        plot_globe(load_world(), view=_kenya().iloc[:0])
    with pytest.raises(ValueError, match="no coordinate system"):
        plot_globe(load_world(), view=box(0, 0, 500_000, 500_000))


def test_html_view_takes_geometries():
    assert '"view":[37.' in to_globe_html(load_world(), view=_kenya())


def test_categorical_column_takes_a_color_per_category():
    result = plot_globe(load_world(), "continent", cmap={"Africa": "red"}, view=(20, 0))
    assert result.ax.get_legend() is not None


def test_orthographic_is_centered_as_a_view():
    kenya = _kenya()
    view = orthographic(kenya).to_dict()
    assert view["proj"] == "ortho"
    assert (view["lon_0"], view["lat_0"]) == pytest.approx(plot_globe(load_world(), view=kenya).view)
    with pytest.raises(ValueError, match="no center"):
        orthographic(box(-180, -90, 180, 90))


def test_orthographic_cuts_shapes_at_the_horizon():
    view = orthographic((0, 0))
    across, behind = box(60, -10, 120, 10), box(150, -10, 170, 10)
    line = LineString([(60, 0), (120, 0)])
    out = view_geometries([across, behind, line, Point(150, 0), None], pyproj.CRS(4326), view)
    radius = 6_371_000
    for shape in (out[0], out[2]):
        coordinates = shapely.get_coordinates(shape)
        assert np.isfinite(coordinates).all()
        assert coordinates[:, 0].max() == pytest.approx(radius, rel=1e-3)
    assert out[1].is_empty
    assert not np.isfinite(shapely.get_coordinates(out[3])).any()
    assert out[4] is None


def test_orthographic_keeps_the_vertices_without_densify():
    view = orthographic((0, 0))
    shapes = [box(60, -10, 120, 10), box(150, -10, 170, 10)]
    out = view_geometries(shapes, pyproj.CRS(4326), view, densify=False)
    assert [shapely.get_num_coordinates(g) for g in out] == [5, 5]
    assert np.isfinite(shapely.get_coordinates(out)).all()
    assert out[0].area > 0
    assert out[1].area == 0


@pytest.mark.parametrize("layout", ["packing", "tiles"])
def test_symbol_plot_with_an_orthographic_projection_hides_the_far_side(layout):
    cartogram = create_symbol_cartogram(load_world(), "pop_est", layout=layout, projection="sphere")
    ax = cartogram.plot(projection=orthographic((20, 30)), labels="name").ax
    shown = [t for t in ax.texts if t.get_visible()]
    assert 0 < len(shown) < len(ax.texts) == len(cartogram.symbols)


def test_animation_with_an_orthographic_projection():
    cartogram = create_flow_cartogram(load_world(), "pop_est", options=MorphOptions(n_iter=10, snapshot_every=5))
    animation = animate_morph_history(cartogram, duration=1, fps=2, projection=orthographic((20, 30)))
    animation._init_draw()


def test_plot_of_shapes_behind_the_horizon_raises():
    with pytest.raises(ValueError, match="behind the horizon"):
        view_geometries([box(150, -10, 170, 10)], pyproj.CRS(4326), orthographic((0, 0)))


@pytest.mark.parametrize("center", [(37.5, 0.3), (20, 30), (-100, 0), (0, -50)])
def test_a_shape_in_view_is_not_cut_apart(center):
    # a shape across the meridian a quarter turn east or west of the center, inside the horizon
    view = orthographic(center)
    for side in (-85, 85):
        lat = center[1] / 2
        lon = (center[0] + side + 180) % 360 - 180
        shape = box(lon - 4, lat - 3, lon + 4, lat + 3)
        (out,) = view_geometries([shape], pyproj.CRS(4326), view)
        assert out.geom_type == "Polygon"
