"""Coverages made of shapes that were computed separately."""

import numpy as np
import shapely

__all__ = ["as_coverage"]


def as_coverage(geometries: np.ndarray) -> np.ndarray:
    """*geometries* with neighbors sharing their border vertices.

    Cells computed in separate runs meet along the same lines but not at the same vertices. The borders are noded
    together and every face of the result goes to one geometry. Where the two sides of a border differ by rounding, a
    hair-thin face lies inside both geometries or inside neither: it goes to the first of the two, or to the nearest
    geometry. Larger faces inside no geometry are holes and stay empty.
    """
    if shapely.coverage_is_valid(geometries):
        return geometries
    bounds = shapely.total_bounds(geometries)
    grid = 1e-9 * max(bounds[2] - bounds[0], bounds[3] - bounds[1])
    snapped = shapely.set_precision(geometries, grid)
    lines = shapely.union_all(shapely.boundary(snapped), grid_size=grid)
    faces = shapely.get_parts(shapely.polygonize(list(shapely.get_parts(lines))))
    tree = shapely.STRtree(snapped)
    owner = np.full(len(faces), len(geometries))
    face_index, containing = tree.query(shapely.point_on_surface(faces), predicate="within")
    np.minimum.at(owner, face_index, containing)
    thin = (owner == len(geometries)) & (shapely.area(faces) < 10 * grid * shapely.length(faces))
    if thin.any():
        owner[thin] = tree.nearest(shapely.point_on_surface(faces[thin]))
    out = geometries.copy()
    for k in range(len(geometries)):
        mine = faces[owner == k]
        if len(mine):
            out[k] = shapely.coverage_union_all(mine)
    return out
