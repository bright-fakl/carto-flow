"""The internal map model: points, and borders with the region on each side.

:func:`~carto_flow._map.read.read` makes a :class:`~carto_flow._map.map.Map` from polygons and
:func:`~carto_flow._map.view.view` makes polygons from a map. The geometry of the surface of a map, the plane or the
sphere, is in :mod:`~carto_flow._map.plane` and :mod:`~carto_flow._map.sphere`, two modules with the same functions.
"""

from .join import join_neighbors
from .map import Map
from .read import SPHERE, read, read_polygons
from .view import drawing_pieces, view

__all__ = ["SPHERE", "Map", "drawing_pieces", "join_neighbors", "read", "read_polygons", "view"]
