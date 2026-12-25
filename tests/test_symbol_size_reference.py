"""A number as ``size_reference`` sets a size scale that does not depend on the data."""

import geopandas as gpd
import numpy as np
import pytest
import shapely

from carto_flow.symbol_cartogram import compute_symbol_sizes, create_layout

CELL = 1e5  # side of a square region, meters
RADIUS = CELL / np.sqrt(np.pi)  # radius of the circle with the area of a region


@pytest.fixture
def squares():
    boxes = np.array([shapely.box(i, j, i + 1, j + 1) for i in range(3) for j in range(3)])
    return gpd.GeoDataFrame(geometry=shapely.transform(boxes, lambda c: c * CELL), crs="EPSG:3035")


def _sizes(gdf, values, **kwargs):
    return create_layout(gdf.assign(v=values), "v", show_progress=False, **kwargs).sizes


@pytest.mark.parametrize("layout", ["packing", "centroid", "tiles"])
def test_equal_values_get_equal_symbols(squares, layout):
    values = np.arange(1.0, 10.0)
    kwargs = {"layout": layout, "size_reference": 36.0}
    small = _sizes(squares, values, **kwargs)
    large = _sizes(squares, values * 4, **kwargs)
    assert small == pytest.approx(RADIUS * np.sqrt(values / 36.0))
    assert large == pytest.approx(2 * small)


@pytest.mark.parametrize(("clip", "largest"), [(True, 1.0), (False, 2.0)])
def test_values_above_the_reference(squares, clip, largest):
    sizes = _sizes(squares, np.arange(1.0, 10.0) * 4, size_reference=9.0, size_clip=clip)
    assert sizes.max() == pytest.approx(RADIUS * largest)


@pytest.mark.parametrize("expansion", ["copied", "shared"])
def test_tile_count_anchors_on_the_tile_area(squares, expansion):
    gdf = squares.assign(n=2)
    sizes = _sizes(gdf, np.full(9, 5.0), size_reference=5.0, tile_count="n", tile_size_expansion=expansion)
    share = 1.0 if expansion == "copied" else 1.0 / np.sqrt(2)
    assert sizes == pytest.approx(RADIUS / np.sqrt(2) * share)


def test_without_size_a_number_has_no_effect(squares):
    result = create_layout(squares, size_reference=36.0, show_progress=False)
    assert result.sizes == pytest.approx(RADIUS)


def test_missing_value_does_not_change_the_scale(squares):
    squares = squares.set_geometry(squares.geometry.where(squares.index != 0, squares.geometry.iloc[0].buffer(CELL)))
    values = np.arange(1.0, 10.0)
    full = _sizes(squares, values, size_reference=9.0)
    values[0] = np.nan
    with pytest.warns(UserWarning, match="null"):
        missing = _sizes(squares, values, size_reference=9.0)
    assert missing == pytest.approx(full[1:])


@pytest.mark.parametrize("scale", ["sqrt", "linear", "log"])
def test_compute_symbol_sizes_gives_the_reference_the_unit_size(scale):
    values = np.array([1.0, 4.0, 9.0])
    assert compute_symbol_sizes(values, scale=scale, unit_size=2.0).max() == pytest.approx(2.0)
    assert compute_symbol_sizes(values, scale=scale, size_reference=4.0, unit_size=2.0)[1] == pytest.approx(2.0)
    mean = compute_symbol_sizes(values, scale=scale, size_reference="mean", unit_size=2.0)
    assert np.mean(mean**2) == pytest.approx(4.0)


def test_compute_symbol_sizes_clips_only_above_a_number():
    values = [1.0, 4.0, 16.0]
    assert compute_symbol_sizes(values, size_reference=4.0).tolist() == pytest.approx([0.5, 1.0, 1.0])
    assert compute_symbol_sizes(values, size_reference=4.0, size_clip=False).tolist() == pytest.approx([0.5, 1.0, 2.0])
    assert compute_symbol_sizes(values, size_reference="mean").max() > 1.0


@pytest.mark.parametrize("reference", ["total", 0, -1.0, None])
def test_compute_symbol_sizes_rejects_other_references(reference):
    with pytest.raises(ValueError, match="Unknown size_reference"):
        compute_symbol_sizes([1.0], size_reference=reference)


@pytest.mark.parametrize("name", ["target_max_size", "size_max_value"])
def test_compute_symbol_sizes_removed_arguments_raise(name):
    with pytest.raises(TypeError, match=name):
        compute_symbol_sizes([1.0], **{name: 1.0})


def test_mean_with_tile_count_is_averaged_per_tile(squares):
    gdf = squares.assign(n=np.arange(1, 10))
    sizes = _sizes(gdf, np.arange(1.0, 10.0), size_reference="mean", tile_count="n")
    assert np.pi * np.sum(sizes**2) == pytest.approx(gdf.geometry.area.sum())


def test_compute_symbol_sizes_takes_only_values_by_position():
    with pytest.raises(TypeError, match="positional"):
        compute_symbol_sizes([1.0], "sqrt")
