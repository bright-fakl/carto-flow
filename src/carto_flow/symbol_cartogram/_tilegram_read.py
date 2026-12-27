"""Reading a tilegram document: the file, the validity rules of the format and the tiles of the lattice.

The rules are those of the format specification and hold for every producer. What a reader does not support
(for example a changed lattice in ``apply_tilegram``) is checked by the reader.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from numpy.typing import NDArray

from ..geo_utils.sphere import _unit_vectors

_TILEGRAM_VERSION = "1.0"  # version that carto-flow writes ("major.minor")
_MAX_PROBLEMS = 10  # problems listed in the error message of an invalid document
_ZERO = 1e-9  # relative size below which an area or a determinant counts as zero


def _listed(items: Sequence[str]) -> str:
    shown = ", ".join(items[:_MAX_PROBLEMS])
    return shown + (f", and {len(items) - _MAX_PROBLEMS} more" if len(items) > _MAX_PROBLEMS else "")


def _invalid(problems: list[str], advice: str = "") -> ValueError:
    lines = problems[:_MAX_PROBLEMS]
    if len(problems) > _MAX_PROBLEMS:
        lines = [*lines, f"and {len(problems) - _MAX_PROBLEMS} more problems"]
    message = "Invalid tilegram document:\n" + "\n".join(f"- {p}" for p in lines)
    return ValueError(f"{message}\n{advice}" if advice else message)


def _load(source: Any) -> Any:
    """The document: *source* itself if it is a dictionary, else the content of the file at that path."""
    if isinstance(source, dict):
        return source
    if isinstance(source, str | Path):
        with open(source, encoding="utf-8") as f:
            return json.load(f)
    raise TypeError("A tilegram document must be a dictionary or the path of a file.")


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float | np.number) and not isinstance(value, bool) and bool(np.isfinite(value))


def _is_whole(value: Any) -> bool:
    return _is_number(value) and float(value).is_integer()


def _is_text(value: Any) -> bool:
    return isinstance(value, str)


def _is_object(value: Any) -> bool:
    return isinstance(value, dict)


def _is_point(value: Any) -> bool:
    return isinstance(value, list | tuple) and len(value) == 2 and all(_is_number(x) for x in value)


def _is_ring(value: Any) -> bool:
    return isinstance(value, list | tuple) and len(value) >= 3 and all(_is_point(p) for p in value)


def _is_tile(value: Any) -> bool:
    return _is_ring(value) and _has_area(value)


def _has_area(ring: Any) -> bool:
    polygon = shapely.Polygon(ring)
    x0, y0, x1, y1 = polygon.bounds
    return bool(polygon.is_valid and polygon.area > _ZERO * max(x1 - x0, y1 - y0) ** 2)


def _fields(
    item: Any, where: str, problems: list[str], required: dict[str, Callable], optional: dict[str, Callable]
) -> bool:
    """Add a problem for every missing field and every field of the wrong type; False if there is one."""
    if not isinstance(item, dict):
        problems.append(f"{where} must be an object")
        return False
    found = len(problems)
    problems.extend(f"{where} has no field {key!r}" for key in required if key not in item)
    problems.extend(
        f"{where}: field {key!r} has a wrong value"
        for key, check in {**required, **optional}.items()
        if key in item and not check(item[key])
    )
    return len(problems) == found


def _items(document: dict[str, Any], key: str, problems: list[str]) -> list[Any]:
    value = document.get(key, [])
    if isinstance(value, list):
        return value
    problems.append(f"'{key}' must be a list")
    return []


# ---------------------------------------------------------------------------
# Lattice
# ---------------------------------------------------------------------------


def _is_offsets(value: Any) -> bool:
    return isinstance(value, list) and all(
        isinstance(x, list | tuple) and len(x) == 3 and all(_is_whole(v) for v in x) for x in value
    )


def _is_pairs(value: Any) -> bool:
    return isinstance(value, list) and all(
        isinstance(x, list | tuple) and len(x) == 2 and all(_is_whole(v) for v in x) for x in value
    )


def _is_runs(value: Any) -> bool:
    return isinstance(value, list) and all(
        isinstance(run, list | tuple) and len(run) == 4 and all(_is_whole(v) for v in run) for run in value
    )


def _check_periodic(lattice: dict[str, Any], problems: list[str]) -> None:
    if not _fields(
        lattice,
        "the lattice",
        problems,
        {
            "basis": lambda v: isinstance(v, list) and len(v) == 2 and all(_is_point(p) for p in v),
            "prototiles": lambda v: isinstance(v, list) and len(v) > 0,
        },
        {"canvas": _is_runs},
    ):
        return
    basis = np.asarray(lattice["basis"], dtype=float)
    if abs(np.linalg.det(basis)) <= _ZERO * np.prod(np.linalg.norm(basis, axis=1)):
        problems.append("the two vectors of 'basis' must be independent")
    prototiles = lattice["prototiles"]
    if any(not 0 <= k < len(prototiles) or first > last for _, k, first, last in lattice.get("canvas", [])):
        problems.append("'canvas' has a run of a prototile that does not exist or one that ends before it starts")
    ok = [
        _fields(
            p,
            f"prototile {k}",
            problems,
            {"polygon": _is_tile, "center": _is_point, "neighbors": _is_offsets},
            {"corner_neighbors": _is_offsets},
        )
        for k, p in enumerate(prototiles)
    ]
    if not all(ok):
        return
    for key in ("neighbors", "corner_neighbors"):
        table = [{tuple(int(v) for v in x) for x in p.get(key, [])} for p in prototiles]
        for a, offsets in enumerate(table):
            for di, dj, b in sorted(offsets):
                if not 0 <= b < len(prototiles):
                    problems.append(f"'{key}' of prototile {a} names a prototile that does not exist")
                elif (-di, -dj, a) not in table[b]:
                    problems.append(
                        f"'{key}' disagree: prototile {a} lists [{di}, {dj}, {b}], which does not list back"
                    )


def _is_lonlat(value: Any) -> bool:
    return _is_point(value) and -180 <= value[0] <= 180 and -90 <= value[1] <= 90


def sphere_tile_vectors(lattice: dict[str, Any]) -> tuple[NDArray[np.float64], list[NDArray[np.float64]]]:
    """The centers and corners of the tiles of a sphere lattice as unit vectors."""

    def vectors(points: Any) -> NDArray[np.float64]:
        lon, lat = np.asarray(points, dtype=float).T
        return _unit_vectors(lon, lat)

    tiles = lattice["tiles"]
    return vectors([t["center"] for t in tiles]), [vectors(t["corners"]) for t in tiles]


def gnomonic(center: NDArray[np.float64], corners: NDArray[np.float64]) -> NDArray[np.float64] | None:
    """The *corners* in the gnomonic projection centered on *center*, where great circles are straight lines.

    None if a corner is 90 degrees or more from the center. x points east and y north of the center (at a pole, in
    fixed perpendicular directions), so that a ring counterclockwise seen from outside the sphere has a positive area.
    """
    cosine = corners @ center
    if np.any(cosine <= _ZERO):
        return None
    east = np.cross([0.0, 0.0, 1.0], center)
    if np.linalg.norm(east) < _ZERO:
        east = np.cross([0.0, 1.0, 0.0], center)
    east /= np.linalg.norm(east)
    flat = corners / cosine[:, None]
    return np.column_stack([flat @ east, flat @ np.cross(center, east)])


def _check_pairs(lattice: dict[str, Any], problems: list[str]) -> None:
    n = len(lattice["tiles"])
    for key in ("edges", "corner_edges"):
        if any(not (0 <= a < n and 0 <= b < n) or a == b for a, b in lattice.get(key, [])):
            problems.append(f"'{key}' must hold pairs of two different tiles of the lattice")


def _check_sphere(lattice: dict[str, Any], problems: list[str]) -> None:
    if not _fields(
        lattice,
        "the lattice",
        problems,
        {"tiles": lambda v: isinstance(v, list) and len(v) > 0, "edges": _is_pairs},
        {"corner_edges": _is_pairs},
    ):
        return
    ok = [
        _fields(
            tile,
            f"tile {t}",
            problems,
            {
                "center": _is_lonlat,
                "corners": lambda v: isinstance(v, list | tuple) and len(v) >= 3 and all(map(_is_lonlat, v)),
            },
            {"id": _is_text},
        )
        for t, tile in enumerate(lattice["tiles"])
    ]
    if all(ok):
        for t, (center, corners) in enumerate(zip(*sphere_tile_vectors(lattice), strict=True)):
            ring = gnomonic(center, corners)
            if ring is None:
                problems.append(f"tile {t} has a corner 90 degrees or more from its center")
            elif not (_has_area(ring) and shapely.Polygon(ring).contains(shapely.Point(0.0, 0.0))):
                problems.append(f"the outline of tile {t} crosses itself, has no area or does not contain the center")
    _check_pairs(lattice, problems)


def _check_explicit(lattice: dict[str, Any], problems: list[str]) -> None:
    if not _fields(
        lattice,
        "the lattice",
        problems,
        {"tiles": lambda v: isinstance(v, list) and len(v) > 0, "edges": _is_pairs},
        {"corner_edges": _is_pairs},
    ):
        return
    for t, tile in enumerate(lattice["tiles"]):
        _fields(tile, f"tile {t}", problems, {"polygon": _is_tile, "center": _is_point}, {"id": _is_text})
    _check_pairs(lattice, problems)


def _reference(lattice: dict[str, Any], value: Any) -> tuple[int, ...] | None:
    """A tile reference as ``(i, j, k)`` or ``(tile,)``; None if it is not a tile of the lattice."""
    if lattice["type"] != "periodic":
        if _is_whole(value) and 0 <= value < len(lattice["tiles"]):
            return (int(value),)
        return None
    if isinstance(value, list | tuple) and len(value) == 3 and all(_is_whole(v) for v in value):
        i, j, k = (int(v) for v in value)
        if 0 <= k < len(lattice["prototiles"]):
            return (i, j, k)
    return None


def _tile_polygons(lattice: dict[str, Any], references: Sequence[tuple[int, ...]]) -> np.ndarray:
    """The polygons of the tiles of a valid lattice."""
    if lattice["type"] == "explicit":
        polygons = [shapely.Polygon(lattice["tiles"][t]["polygon"]) for (t,) in references]
    else:
        basis = np.asarray(lattice["basis"], dtype=float)
        rings = [np.asarray(p["polygon"], dtype=float) for p in lattice["prototiles"]]
        polygons = [shapely.Polygon(rings[k] + i * basis[0] + j * basis[1]) for i, j, k in references]
    return np.asarray(polygons, dtype=object)


# ---------------------------------------------------------------------------
# Document
# ---------------------------------------------------------------------------


def _unique(items: list[dict[str, Any]], kind: str, problems: list[str]) -> set[str]:
    ids = [item["id"] for item in items]
    duplicated = sorted({i for i in ids if ids.count(i) > 1})
    if duplicated:
        problems.append(f"duplicate {kind} ids: {_listed(duplicated)}")
    return set(ids)


def _check_references(references: list[Any], regions: set[str], groups: set[str], problems: list[str]) -> None:
    def is_polygons(value: Any) -> bool:
        return isinstance(value, list) and all(
            isinstance(p, list) and len(p) > 0 and all(_is_ring(r) for r in p) for p in value
        )

    unknown: set[str] = set()
    unknown_groups: set[str] = set()
    for n, reference in enumerate(references):
        optional = {"name": _is_text, "href": _is_text, "shapes": lambda v: isinstance(v, list)}
        if not _fields(reference, f"reference {n}", problems, {"id": _is_text}, optional):
            continue
        for shape in reference.get("shapes", []):
            if not _fields(
                shape,
                f"a shape of reference {n}",
                problems,
                {"polygons": is_polygons},
                {"region": _is_text, "group": _is_text},
            ):
                break
            if "region" in shape and shape["region"] not in regions:
                unknown.add(shape["region"])
            if "group" in shape and shape["group"] not in groups:
                unknown_groups.add(shape["group"])
    if unknown_groups:
        problems.append(f"reference shapes name groups that are not in 'groups': {_listed(sorted(unknown_groups))}")
    if unknown:
        problems.append(f"reference shapes name regions that are not in 'regions': {_listed(sorted(unknown))}")


def _validate(document: Any) -> None:
    """Raise ``ValueError`` that lists the problems unless *document* follows the rules of the format."""
    if not isinstance(document, dict):
        raise TypeError("A tilegram document must be a dictionary.")
    if document.get("format") != "tilegram":
        raise ValueError("Not a tilegram document: 'format' must be 'tilegram'.")
    version = document.get("version")
    if not isinstance(version, str) or not re.fullmatch(r"[0-9]+\.[0-9]+", version):
        raise ValueError(f"Invalid tilegram version {version!r}: it must be text of the form 'major.minor'.")
    major = _TILEGRAM_VERSION.split(".")[0]
    if int(version.split(".")[0]) != int(major):
        raise ValueError(f"Unsupported tilegram version {version!r}: this reader supports {major}.x.")

    problems: list[str] = []
    _fields(
        document,
        "the document",
        problems,
        {"lattice": _is_object, "regions": lambda v: isinstance(v, list), "assignment": lambda v: isinstance(v, list)},
        {
            "producer": lambda v: _is_object(v) and all(_is_text(v[k]) for k in ("name", "version") if k in v),
            "title": _is_text,
            "crs": lambda v: v is None or _is_text(v),
            "ext": lambda v: _is_object(v) and all(_is_object(x) for x in v.values()),
        },
    )
    if problems:
        raise _invalid(problems)

    lattice = document["lattice"]
    if lattice.get("type") == "periodic":
        _check_periodic(lattice, problems)
    elif lattice.get("type") == "explicit":
        _check_explicit(lattice, problems)
    elif lattice.get("type") == "sphere":
        _check_sphere(lattice, problems)
    else:
        problems.append("the lattice 'type' must be 'periodic', 'explicit' or 'sphere'")
    if problems:
        raise _invalid(problems)

    common = {"name": _is_text, "properties": _is_object, "ext": _is_object}
    groups = _items(document, "groups", problems)
    groups = [
        g
        for n, g in enumerate(groups)
        if _fields(
            g,
            f"group {n}",
            problems,
            {"id": _is_text},
            {**common, "contiguous": lambda v: isinstance(v, bool)},
        )
    ]
    group_ids = _unique(groups, "group", problems)
    regions = [
        r
        for n, r in enumerate(document["regions"])
        if _fields(
            r,
            f"region {n}",
            problems,
            {"id": _is_text},
            {**common, "tiles": lambda v: _is_whole(v) and v >= 0, "group": _is_text},
        )
    ]
    region_ids = _unique(regions, "region", problems)
    undeclared = sorted({r["group"] for r in regions if "group" in r} - group_ids)
    if undeclared:
        problems.append(f"regions name groups that are not in 'groups': {_listed(undeclared)}")

    unknown: set[str] = set()
    for n, relation in enumerate(_items(document, "relations", problems)):
        if _fields(
            relation,
            f"relation {n}",
            problems,
            {"a": _is_text, "b": _is_text},
            {"weight": lambda v: _is_number(v) and 0 <= v <= 1},
        ):
            unknown.update({relation["a"], relation["b"]} - region_ids)
    if unknown:
        problems.append(f"relations name regions that are not in 'regions': {_listed(sorted(unknown))}")
    _check_references(_items(document, "references", problems), region_ids, group_ids, problems)
    _check_assignment(document, region_ids, problems)
    if problems:
        raise _invalid(problems)


def _check_assignment(document: dict[str, Any], regions: set[str], problems: list[str]) -> None:
    lattice = document["lattice"]
    expected = "[[i, j, k], region id]" if lattice["type"] == "periodic" else "[tile, region id]"
    seen: dict[tuple[int, ...], str] = {}
    unknown: set[str] = set()
    outside: list[str] = []
    twice: list[str] = []
    for entry in document["assignment"]:
        if not (isinstance(entry, list | tuple) and len(entry) == 2 and _is_text(entry[1])):
            problems.append(f"malformed assignment entry {entry!r}: expected {expected}")
            continue
        value, region = entry
        reference = _reference(lattice, value)
        if region not in regions:
            unknown.add(region)
        if reference is None:
            outside.append(str(value))
        elif reference in seen:
            twice.append(f"{value} ({seen[reference]!r} and {region!r})")
        else:
            seen[reference] = region
    if unknown:
        problems.append(f"the assignment names regions that are not in 'regions': {_listed(sorted(unknown))}")
    if outside:
        problems.append(f"tile references that are not a tile of the lattice: {_listed(outside)}")
    if twice:
        problems.append(f"tiles used more than once: {_listed(twice)}")
