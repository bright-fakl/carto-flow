"""
High-performance geometry processing utilities.

This module provides Numba-optimized functions for polygon area computation,
geometry unpacking/reconstruction, and coordinate manipulation. It enables
efficient batch processing of geometries by separating coordinate storage
from geometry objects.

Classes
-------
GeometryCoordinateInfo
    Container for flattened coordinates with reconstruction metadata.

Functions
---------
unpack_geometries
    Convert list of geometries to flattened coordinate array.
unpack_geometry
    Convert single geometry to coordinates and metadata.
reconstruct_geometries
    Rebuild geometries from GeometryCoordinateInfo.
reconstruct_geometry
    Rebuild single geometry from coordinates and metadata.
compute_polygon_area_numba
    Fast shoelace formula for single polygon ring.
compute_complex_polygon_areas_numba
    Parallel area computation for polygons with holes.
contact_tolerance
    Default buffer and minimum length for polygons that share edges exactly.
find_bordering_pairs
    Find geometry pairs whose boundaries run alongside each other for a minimum length.
mean_region_diameter
    Diameter of the circle with the mean area of the geometries.
find_crossing_segments
    Mask of the segments of a set of rings that cross another segment.
find_crossing_pairs
    The pairs of crossing segments of a set of rings.
validate_geometries
    Check the input of a cartogram for invalid geometries, bad values and coverage problems.
repair_polygons
    Replace invalid polygons by valid ones.
join_borders
    Make neighbors whose borders differ by less than a tolerance share them.
simplify_coverage
    Simplify polygon geometries while preserving shared boundaries.
densify_coverage
    Insert vertices so no straight segment exceeds a given length.
explode_geodataframe
    Force-based separation of overlapping/touching polygons in a GeoDataFrame.
repair_adjacency
    Permute slots so that input-adjacent geometries stay output-adjacent.
repair_compactness
    Exchange cells to make the region of each group more compact.
repair_contiguity
    Permute slots so that each group's cells form a contiguous region.
components_from_adjacency
    Derive connected components from a dense adjacency matrix.
compute_connected_components
    Detect connected components among geometries (Union-Find over adjacency).
prescale_connected_components
    Uniformly scale each connected component to its target total area.
equal_area_crs
    An equal-area coordinate system in meters.
reproject
    Reproject without tearing polygons at the edge of the new map.
to_lonlat
    Convert projected geometries to longitude and latitude, keeping their areas.
geodesic_area
    Areas on the ellipsoid.
check_geodesic_areas
    Compare areas on the ellipsoid with target areas.
area_distortion
    How much the ratio of true area to planar area varies across a projection.

Notes
-----
**Performance Benefits**

- Numba JIT compilation for shoelace area computation
- Parallel processing of polygon rings via ``prange``
- Lazy computation and caching of ring info
- Direct array operations without geometry reconstruction

**Typical Workflow**

1. Unpack geometries to coordinate array
2. Transform coordinates in-place (displacement, scaling, etc.)
3. Compute areas directly from coordinates (no reconstruction)
4. Reconstruct geometries only when needed for output

Examples
--------
>>> from carto_flow.geo_utils import unpack_geometries, reconstruct_geometries
>>> from shapely.geometry import Polygon
>>>
>>> # Process multiple polygons efficiently
>>> polygons = [Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])]
>>> coord_info = unpack_geometries(polygons, precompute_ring_info=True)
>>>
>>> # Transform coordinates in-place
>>> coord_info.coords += displacement_vector
>>> coord_info.invalidate_cache()
>>>
>>> # Compute areas efficiently without reconstruction
>>> areas = coord_info.compute_areas(use_parallel=True)
>>>
>>> # Reconstruct geometries only when needed
>>> final_polygons = reconstruct_geometries(coord_info)

See Also
--------
[carto_flow.flow_cartogram.displacement][] : Coordinate displacement utilities.
"""

# Import and re-export main functions and classes from geometry module
from .adjacency import contact_tolerance, find_bordering_pairs, mean_region_diameter
from .borders import join_borders
from .components import components_from_adjacency, compute_connected_components
from .contiguity import repair_adjacency, repair_compactness, repair_contiguity
from .crossings import find_crossing_pairs, find_crossing_segments
from .explode import explode_geodataframe
from .geometry import (
    # Classes
    GeometryCoordinateInfo,
    compute_complex_polygon_areas_numba,
    # Area computation functions
    compute_polygon_area_numba,
    # Reconstruction functions
    reconstruct_geometries,
    reconstruct_geometry,
    # Unpacking functions
    unpack_geometries,
    unpack_geometry,
)
from .prescale import prescale_connected_components
from .reprojection import reproject
from .simplification import densify_coverage, simplify_coverage
from .sphere import (
    AreaCheck,
    area_distortion,
    check_geodesic_areas,
    equal_area_crs,
    geodesic_area,
    to_lonlat,
)
from .validity import GeometryIssue, GeometryReport, repair_polygons, validate_geometries

# Define public API for explicit control over what is exported
__all__ = [
    "AreaCheck",
    "GeometryCoordinateInfo",
    "GeometryIssue",
    "GeometryReport",
    "area_distortion",
    "check_geodesic_areas",
    "components_from_adjacency",
    "compute_complex_polygon_areas_numba",
    "compute_connected_components",
    "compute_polygon_area_numba",
    "contact_tolerance",
    "densify_coverage",
    "equal_area_crs",
    "explode_geodataframe",
    "find_bordering_pairs",
    "find_crossing_pairs",
    "find_crossing_segments",
    "geodesic_area",
    "join_borders",
    "mean_region_diameter",
    "prescale_connected_components",
    "reconstruct_geometries",
    "reconstruct_geometry",
    "repair_adjacency",
    "repair_compactness",
    "repair_contiguity",
    "repair_polygons",
    "reproject",
    "simplify_coverage",
    "to_lonlat",
    "unpack_geometries",
    "unpack_geometry",
    "validate_geometries",
]


def __getattr__(name: str):
    if name == "repair_group_assignment":
        from . import contiguity

        return getattr(contiguity, name)  # raises an error that names the replacement
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
