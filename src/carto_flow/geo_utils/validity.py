"""Check the input of a cartogram, and detect and repair invalid polygons (self-intersecting rings)."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

from .interior import interior_point
from .sphere import area_distortion

__all__ = ["GeometryIssue", "GeometryReport", "invalid_indices", "repair_polygons", "validate_geometries"]

# Largest variation of the ratio of true to planar area before a projection is reported as not equal-area.
_AREA_DISTORTION_WARNING = 0.02

MIN_PART_FRACTION = 1e-6
"""Parts of a repaired polygon with less than this fraction of its area are dropped (zero-area lobes)."""


def invalid_indices(geometries: Sequence[Any]) -> np.ndarray:
    """Indices of the geometries that are not valid (empty geometries count as valid)."""
    arr = np.empty(len(geometries), dtype=object)
    arr[:] = list(geometries)
    return np.flatnonzero(~shapely.is_valid(arr))


def collapsed_indices(geometries: Sequence[Any] | np.ndarray) -> np.ndarray:
    """Indices of the geometries collapsed to a single point (non-empty, with a zero-size bounding box)."""
    arr = np.empty(len(geometries), dtype=object)
    arr[:] = list(geometries)
    present = ~(shapely.is_missing(arr) | shapely.is_empty(arr))
    bounds = shapely.bounds(arr)
    point = (bounds[:, 0] == bounds[:, 2]) & (bounds[:, 1] == bounds[:, 3])
    return np.flatnonzero(present & point)


def point_polygon(geometry: Any) -> Polygon:
    """A polygon collapsed to a point inside ``geometry``: the output form of a region of value zero."""
    point = interior_point(geometry)
    return Polygon([(point.x, point.y)] * 4)


def reject_empty(gdf: Any) -> None:
    """Raise for rows without a geometry or with an empty one: they have no position."""
    geoms = np.asarray(gdf.geometry.values, dtype=object)
    missing = shapely.is_missing(geoms) | shapely.is_empty(geoms)
    if missing.any():
        raise ValueError(
            f"invalid input: Null or empty geometry in rows {_rows_text(gdf.index[missing].tolist())}. "
            "Drop these rows, e.g. gdf[~gdf.geometry.is_empty & gdf.geometry.notna()]."
        )


def is_point_polygon(geometry: Any) -> bool:
    """Whether a geometry is collapsed to a single point."""
    return len(collapsed_indices([geometry])) == 1


def reject_points_with_value(gdf: Any, values: np.ndarray) -> None:
    """Raise for regions collapsed to a point whose value (one per row, or one row of values per row) is not zero.

    For methods that size areas: a region without area cannot grow.
    """
    collapsed = collapsed_indices(gdf.geometry.values)
    values = np.asarray(values, dtype=float).reshape(len(gdf), -1)
    bad = collapsed[(values[collapsed] != 0).any(axis=1)]
    if len(bad):
        raise ValueError(
            "invalid input: region collapsed to a point has a value other than zero in rows "
            f"{_rows_text(gdf.index[bad].tolist())}. A region without area cannot grow; give it the value 0 or restore "
            "its geometry."
        )


def check_landmarks(landmarks: Any, gdf: Any, polygons: bool = False) -> None:
    """Raise unless ``landmarks`` are points, or with ``polygons`` also polygons, in the CRS of ``gdf``."""
    allowed = ["Point", "Polygon", "MultiPolygon"] if polygons else ["Point"]
    if not landmarks.geom_type.isin(allowed).all() or landmarks.geometry.is_empty.any():
        raise ValueError(
            "landmarks must be points, polygons or multipolygons" if polygons else "landmarks must be points"
        )
    if landmarks.crs is not None and gdf.crs is not None and landmarks.crs != gdf.crs:
        raise ValueError("landmarks and gdf must have the same CRS")


def _polygon_parts(geometry: Any) -> list[Polygon]:
    """Polygons of a geometry or geometry collection."""
    if isinstance(geometry, Polygon):
        return [] if geometry.is_empty else [geometry]
    if isinstance(geometry, MultiPolygon) or hasattr(geometry, "geoms"):
        return [part for member in geometry.geoms for part in _polygon_parts(member)]
    return []


def collections_to_polygons(data: Any) -> Any:
    """*data* with every ``GeometryCollection`` replaced by the union of the polygons in it, however deeply nested.

    Lines and points of such a collection are left out. A collection without a polygon, and every other geometry, is
    returned as it is.

    Parameters
    ----------
    data : shapely geometry, GeoSeries, GeoDataFrame or None
        It is returned itself if there is nothing to replace.
    """
    if data is None:
        return None
    if isinstance(data, BaseGeometry):
        if data.geom_type != "GeometryCollection":
            return data
        parts = _polygon_parts(data)
        return shapely.union_all(parts) if parts else data
    values = np.asarray(data.geometry.values, dtype=object)
    collections = np.flatnonzero(shapely.get_type_id(values) == shapely.GeometryType.GEOMETRYCOLLECTION)
    if not len(collections):
        return data
    values = values.copy()
    values[collections] = [collections_to_polygons(geometry) for geometry in values[collections]]
    series = type(data.geometry)(values, index=data.index, crs=data.crs)
    if not hasattr(data, "set_geometry"):
        return series.rename(data.name)
    out = data.copy()
    out[data.geometry.name] = series
    return out


def repair_polygons(geometries: Sequence[Any], indices: Sequence[int] | np.ndarray | None = None) -> list[Any]:
    """Valid replacements for the invalid geometries of a sequence.

    Each invalid geometry goes through :func:`shapely.make_valid`; the polygonal parts are kept, and
    parts with less than a millionth of the original area (the zero-area lobes of a pinched ring) are
    dropped. The result is a Polygon if one part remains and a MultiPolygon otherwise. A geometry
    that has no polygonal part left is returned unchanged.

    Parameters
    ----------
    geometries : sequence of shapely geometries
    indices : sequence or array of int, optional
        Geometries to repair (default: every invalid geometry).

    Returns
    -------
    list
        The geometries, with the repaired ones replaced.
    """
    out = list(geometries)
    for i in invalid_indices(out) if indices is None else indices:
        geometry = out[i]
        area = geometry.area
        parts = [p for p in _polygon_parts(shapely.make_valid(geometry)) if p.area > MIN_PART_FRACTION * area]
        if parts:
            out[i] = parts[0] if len(parts) == 1 else MultiPolygon(parts)
    return out


MAX_LISTED_ROWS = 5
"""Rows named in the message of an issue; the rest is counted."""


@dataclass(frozen=True)
class GeometryIssue:
    """One kind of problem in the input, with the rows it affects.

    Attributes
    ----------
    kind : str
        ``"invalid"``, ``"empty"``, ``"values"``, ``"repeated_vertices"``, ``"coverage"`` or ``"crs"``.
    severity : {"error", "warning", "info"}
        An error stops the cartogram; a warning is issued and the run goes on; information is only in the report.
    rows : tuple
        Index labels of the affected rows.
    message : str
        Description with the first rows, the reason and a hint for the repair.
    """

    kind: str
    severity: Literal["error", "warning", "info"]
    rows: tuple
    message: str


@dataclass(frozen=True)
class GeometryReport:
    """Result of :func:`validate_geometries`: the problems found in the input, none if it is fine."""

    issues: tuple[GeometryIssue, ...] = ()

    @property
    def errors(self) -> tuple[GeometryIssue, ...]:
        """Issues that stop a cartogram."""
        return tuple(i for i in self.issues if i.severity == "error")

    @property
    def warnings(self) -> tuple[GeometryIssue, ...]:
        """Issues that do not stop a cartogram."""
        return tuple(i for i in self.issues if i.severity == "warning")

    @property
    def info(self) -> tuple[GeometryIssue, ...]:
        """Findings that are neither errors nor warnings."""
        return tuple(i for i in self.issues if i.severity == "info")

    @property
    def ok(self) -> bool:
        """True if there is no error (warnings are allowed)."""
        return not self.errors

    def raise_for_errors(self) -> None:
        """Raise a ValueError that describes every error."""
        if self.errors:
            raise ValueError("invalid input: " + " ".join(i.message for i in self.errors))

    def warn(self, stacklevel: int = 2) -> None:
        """Issue a UserWarning for every warning."""
        for issue in self.warnings:
            warnings.warn(issue.message, UserWarning, stacklevel=stacklevel + 1)


def _rows_text(labels: list) -> str:
    shown = ", ".join(repr(x) for x in labels[:MAX_LISTED_ROWS])
    more = len(labels) - MAX_LISTED_ROWS
    return f"{shown}, and {more} more" if more > 0 else shown


def _issue(
    kind: str, severity: Literal["error", "warning", "info"], labels: list, text: str, hint: str = ""
) -> GeometryIssue:
    message = f"{text} in {len(labels)} row{'' if len(labels) == 1 else 's'}: {_rows_text(labels)}."
    return GeometryIssue(kind, severity, tuple(labels), f"{message} {hint}".strip())


def validate_geometries(
    gdf: Any,
    values: str | Sequence[float] | np.ndarray | None = None,
    *,
    coverage: bool = False,
    zero: Literal["error", "ok"] = "error",
) -> GeometryReport:
    """Check the input of a cartogram.

    Errors: null or empty geometries, invalid geometries (with the reason from
    :func:`shapely.explain_validity`), and values that are not finite, negative or (with ``zero="error"``) zero.
    Warnings: coordinates in a geographic CRS (longitude and latitude) or in a projection
    that is not equal-area over the extent of the regions, and, with ``coverage=True``, polygons that overlap or whose shared edges do not match
    (:func:`shapely.coverage_invalid_edges`). Information: repeated consecutive vertices, which do not affect a cartogram.

    Parameters
    ----------
    gdf : GeoDataFrame
        Input regions; the report names rows by index label.
    values : str or array-like, optional
        Column name or one value per row, for example the data column of a cartogram.
    coverage : bool, default=False
        Whether to check that the polygons form a valid coverage; for methods that need neighbors to touch.
    zero : {"error", "ok"}, default="error"
        Whether a value of zero is an error. With ``"ok"``, a polygon collapsed to a point (zero area) is also accepted.
    Returns
    -------
    GeometryReport
    """
    labels = np.asarray(gdf.index, dtype=object)
    geoms = np.asarray(gdf.geometry.values, dtype=object)
    issues: list[GeometryIssue] = []

    missing = shapely.is_missing(geoms) | shapely.is_empty(geoms)
    if missing.any():
        issues.append(
            _issue(
                "empty",
                "error",
                labels[missing].tolist(),
                "Null or empty geometry",
                "Drop these rows, e.g. gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].",
            )
        )
    present = ~missing

    # With zero="ok" a polygon collapsed to a point is a region without area, which is valid input.
    point = np.zeros(len(geoms), dtype=bool)
    if zero == "ok":
        point[collapsed_indices(geoms)] = True
    invalid = present & ~point & ~shapely.is_valid(geoms)
    if invalid.any():
        reasons = {labels[i]: shapely.is_valid_reason(geoms[i]) for i in np.flatnonzero(invalid)}
        first = next(iter(reasons))
        issues.append(
            _issue(
                "invalid",
                "error",
                list(reasons),
                f"Invalid geometry (first: {reasons[first]})",
                "Repair with shapely.make_valid or carto_flow.geo_utils.repair_polygons.",
            )
        )

    if isinstance(values, str) and values not in gdf.columns:
        issues.append(GeometryIssue("values", "error", (), f"column {values!r} not found in the GeoDataFrame."))
        values = None
    if values is not None:
        v = gdf[values] if isinstance(values, str) else values
        try:
            arr = np.asarray(v, dtype=float)
        except (TypeError, ValueError):
            issues.append(_issue("values", "error", labels.tolist(), "Value is not a number"))
        else:
            bad = ~np.isfinite(arr) | (arr < 0) | ((arr == 0) if zero == "error" else False)
            if bad.any():
                what = "missing, infinite, negative or zero" if zero == "error" else "missing, infinite or negative"
                issues.append(
                    _issue("values", "error", labels[bad].tolist(), f"Value is {what}", "Fix or drop these rows.")
                )

    crs = getattr(gdf, "crs", None)
    if crs is not None and crs.is_geographic:
        issues.append(
            GeometryIssue(
                "crs",
                "warning",
                (),
                f"The coordinates are longitude and latitude ({crs.to_string()}), so areas are in square degrees and "
                "distorted. Project the data first, for example with gdf.to_crs(...) to an equal-area projection.",
            )
        )
    elif crs is not None and crs.is_projected:
        distortion = area_distortion(geoms[present], crs)
        if distortion > _AREA_DISTORTION_WARNING:
            issues.append(
                GeometryIssue(
                    "crs",
                    "warning",
                    (),
                    f"The projection {crs.name!r} is not equal-area for these regions: the ratio of true area to "
                    f"planar area varies by {distortion:.0%} between them. Use an equal-area projection, for example "
                    "carto_flow.geo_utils.equal_area_crs(...).",
                )
            )

    ok = present & ~invalid & ~point
    if ok.any():
        sub = geoms[ok]
        counts = shapely.get_num_coordinates(sub)
        repeated = counts != shapely.get_num_coordinates(shapely.remove_repeated_points(sub, 0.0))
        if repeated.any():
            issues.append(
                _issue(
                    "repeated_vertices",
                    "info",
                    labels[ok][repeated].tolist(),
                    "Repeated consecutive vertices",
                    "Remove them with shapely.remove_repeated_points.",
                )
            )
        if coverage and np.isin(shapely.get_type_id(sub), (3, 6)).all():
            bad_edges = ~shapely.is_empty(shapely.coverage_invalid_edges(sub))
            if bad_edges.any():
                issues.append(
                    _issue(
                        "coverage",
                        "warning",
                        labels[ok][bad_edges].tolist(),
                        "Polygon overlaps a neighbor or shares an edge that does not match",
                        "Neighbors may be missed and the result may overlap; see shapely.coverage_invalid_edges.",
                    )
                )
    return GeometryReport(tuple(issues))


def check_input(
    gdf: Any,
    values: str | Sequence[float] | np.ndarray | None = None,
    *,
    coverage: bool = False,
    zero: Literal["error", "ok"] = "error",
    stacklevel: int = 2,
) -> None:
    """Run :func:`validate_geometries`, raise for errors and warn for the rest."""
    report = validate_geometries(gdf, values, coverage=coverage, zero=zero)
    report.raise_for_errors()
    report.warn(stacklevel + 1)
