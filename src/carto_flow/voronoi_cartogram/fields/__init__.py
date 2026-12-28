"""Voronoi field backend implementations.

Class hierarchy
---------------
BaseField
    Shared init (points, boundary, weights, topology springs, adhesion).
    _constrain_points, _apply_boundary_adhesion, _topology_spring, get_points.

ExactField(BaseField)
    Lloyd relaxation of plain Voronoi cells.

RasterField(BaseField)
    Lloyd relaxation of power cells (or of geodesic cells on a grid), optionally with an elastic boundary.
"""

from ._base import BaseField, _extract_exact_cells
from ._exact import ExactField
from ._raster import RasterField

__all__ = [
    "BaseField",
    "ExactField",
    "RasterField",
    "_extract_exact_cells",
]
