"""
Serialization utilities for cartogram results.

Export, save, and load utilities for Cartogram and CartogramWorkflow.

Functions
---------
save_cartogram
    Save a Cartogram to JSON format.
load_cartogram
    Load a Cartogram from JSON format.
save_workflow
    Serialize CartogramWorkflow state to file.
load_workflow
    Load CartogramWorkflow state from file.
export_history
    Export convergence history to CSV or JSON.

Examples
--------
>>> from carto_flow.flow_cartogram import create_flow_cartogram, MorphOptions
>>> from carto_flow.flow_cartogram.serialization import save_cartogram
>>>
>>> cartogram = create_flow_cartogram(gdf, 'population', options=MorphOptions.preset_fast())
>>> save_cartogram(cartogram, 'cartogram.json')
>>> cartogram.save('cartogram.gpkg')  # Or use the Cartogram.save() method
"""

import base64
import json
import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Any, Union

import pyproj

from .._result_io import frame_sets_data, frame_sets_from
from ..geo_utils.projection import Resolution

if TYPE_CHECKING:
    from .cartogram import Cartogram
    from .history import ConvergenceHistory, History
    from .workflow import CartogramWorkflow

__all__ = [
    "export_history",
    "load_cartogram",
    "load_workflow",
    "save_cartogram",
    "save_workflow",
]


def save_cartogram(
    cartogram: "Cartogram",
    path: str | Path,
) -> None:
    """Save a Cartogram to JSON format.

    Saves the returned state: the points and borders of the cartogram (encoded binary numbers, from which the
    geometries are built exactly), source data, landmarks, displacement
    coordinates, what ``get_landmarks(uniform=True)`` and ``get_coords(uniform=True)``
    need, error metrics, the convergence history and, for
    ``validity="repair-crossings"`` or ``"repair-quadtree"``, the vertex lineage.
    Other snapshots are not saved. Geometries, landmarks and coordinates are stored
    in the coordinates of the computation, together with the projection.

    Parameters
    ----------
    cartogram : Cartogram
        Cartogram instance to save
    path : str or Path
        Output file path (typically .json extension)

    Examples
    --------
    >>> save_cartogram(cartogram, 'result.json')
    >>> loaded = load_cartogram('result.json')
    """
    with open(Path(path), "w") as f:
        json.dump(_cartogram_data(cartogram), f, indent=2)


def _cartogram_data(cartogram: "Cartogram") -> dict:
    """The JSON values of a saved Cartogram."""
    data: dict = {
        "status": cartogram.status.value if hasattr(cartogram.status, "value") else str(cartogram.status),
        "niterations": cartogram.niterations,
        "best_iteration": cartogram.best_iteration,
        "duration": cartogram.duration,
        "target_density": cartogram.target_density,
        "projection": _resolution_data(cartogram._resolution),
    }

    # Grid with full bounds for reconstruction
    if cartogram.grid:
        data["grid"] = {
            "bounds": list(cartogram.grid.bounds),
            "sx": cartogram.grid.sx,
            "sy": cartogram.grid.sy,
        }

    # Options (numeric fields only — callables are not JSON-serializable)
    if cartogram.options:
        data["options"] = {
            "n_iter": cartogram.options.n_iter,
            "dt": cartogram.options.dt,
            "mean_tol": cartogram.options.mean_tol,
            "max_tol": cartogram.options.max_tol,
        }

    # Latest morphed geometries
    latest = cartogram.best
    if latest is not None:
        if latest._state is not None:
            data["state"] = _state_data(latest._state)
            # to lift geometries of earlier states on the sphere, the state that the run started from is needed
            if cartogram.vertex_lineage is not None and cartogram._start is not None and latest._state.on_sphere:
                data["start_state"] = _state_data(cartogram._start)
        given = latest.__dict__.get("_given")
        if given is not None:
            data["latest_geometries"] = [geom.__geo_interface__ for geom in given]
        if latest.density is not None:
            data["density"] = latest.density.tolist()
        data.update(_points_data(cartogram, latest))

    # Error metrics — scalars + per-geometry arrays
    errors = cartogram.get_errors()
    if errors is not None:
        data["errors"] = {
            "mean_log_error": errors.mean_log_error,
            "max_log_error": errors.max_log_error,
            "mean_error_pct": errors.mean_error_pct,
            "max_error_pct": errors.max_error_pct,
            "log_errors": errors.log_errors.tolist(),
            "errors_pct": errors.errors_pct.tolist(),
        }

    # Vertex lineage of validity="repair-*" runs
    if cartogram.vertex_lineage is not None:
        data["vertex_lineage"] = cartogram.vertex_lineage.to_dict()

    if cartogram.components is not None:
        data["components"] = cartogram.components.tolist()

    # Source GeoDataFrame — original geometries + attribute columns
    if cartogram._source_gdf is not None:
        src = cartogram._source_gdf
        if src.crs is not None:
            data["crs"] = src.crs.to_string()
        data["index"] = list(src.index)
        data["index_names"] = list(src.index.names)
        non_geom_cols = [c for c in src.columns if c != src.geometry.name]
        data["source_columns"] = non_geom_cols
        # Convert column values to Python scalars for JSON serialization
        records = src[non_geom_cols].to_dict(orient="records")
        data["source_records"] = [
            {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()} for row in records
        ]
        data["source_geometries"] = [geom.__geo_interface__ for geom in src.geometry]

    if cartogram._value_column is not None:
        data["value_column"] = cartogram._value_column

    # Convergence history (all iterations)
    if cartogram.convergence is not None and len(cartogram.convergence) > 0:
        data["convergence"] = {
            "iterations": cartogram.convergence.iterations.tolist(),
            "mean_log_errors": cartogram.convergence.mean_log_errors.tolist(),
            "max_log_errors": cartogram.convergence.max_log_errors.tolist(),
            "mean_errors_pct": cartogram.convergence.mean_errors_pct.tolist(),
            "max_errors_pct": cartogram.convergence.max_errors_pct.tolist(),
        }

    return data


def load_cartogram(path: str | Path) -> "Cartogram":
    """Load a Cartogram from JSON format.

    Restores a Cartogram saved by save_cartogram() / Cartogram.save(),
    including morphed geometries, source GeoDataFrame, landmarks, displacement
    coordinates, error metrics, and convergence history. A file written by a
    version that did not save landmarks or coordinates loads without them.

    Parameters
    ----------
    path : str or Path
        Path to saved JSON file

    Returns
    -------
    Cartogram
        Fully restored Cartogram with one snapshot (the final result).
        Supports to_geodataframe() and plot() immediately after loading.

    Raises
    ------
    ValueError
        If the file was saved without geometries (old metadata-only format).
    """
    with open(Path(path)) as f:
        return _cartogram_from(json.load(f))


def _cartogram_from(data: dict) -> "Cartogram":
    """The Cartogram of the JSON values of :func:`_cartogram_data`."""
    import numpy as np
    from shapely.geometry import shape

    from .cartogram import Cartogram
    from .errors import MorphErrors
    from .grid import Grid
    from .history import CartogramSnapshot, ConvergenceHistory, History
    from .options import MorphStatus

    if "latest_geometries" not in data and "state" not in data:
        raise ValueError(
            "This JSON contains metadata only and cannot be restored. "
            "Re-save the cartogram using Cartogram.save() with the current version."
        )

    # Morphed geometries: files of 2.x hold polygons, later ones the points and borders
    morphed_geoms = [shape(g) for g in data["latest_geometries"]] if "latest_geometries" in data else None
    state = _state_from(data.get("state"))

    # Error metrics
    errors = None
    if "errors" in data:
        e = data["errors"]
        errors = MorphErrors(
            log_errors=np.array(e["log_errors"]),
            mean_log_error=e["mean_log_error"],
            max_log_error=e["max_log_error"],
            errors_pct=np.array(e["errors_pct"]),
            mean_error_pct=e["mean_error_pct"],
            max_error_pct=e["max_error_pct"],
        )

    density = np.array(data["density"]) if "density" in data else None

    niterations = data.get("niterations", 0)
    snapshot = CartogramSnapshot(
        iteration=data.get("best_iteration") or niterations,
        geometry=morphed_geoms,
        _state=state,
        errors=errors,
        density=density,
        landmarks=_geometries_from(data.get("landmarks")),
        coords=_coords_from(data.get("coords")),
        landmark_area_scaling=_array_from(data.get("landmark_area_scaling")),
        coords_area_scaling=_array_from(data.get("coords_area_scaling")),
        probe_positions=_array_from(data.get("probe_positions")),
        probe_area_scaling=_array_from(data.get("probe_area_scaling")),
    )
    history: History[CartogramSnapshot] = History(best_iteration=snapshot.iteration)
    history.add_snapshot(snapshot)

    # Source GeoDataFrame
    source_gdf = None
    if "source_geometries" in data:
        import geopandas as gpd

        src_geoms = [shape(g) for g in data["source_geometries"]]
        records = data.get("source_records", [{} for _ in src_geoms])
        index = data.get("index", list(range(len(src_geoms))))
        source_gdf = gpd.GeoDataFrame(records, geometry=src_geoms, index=index)
        if "index_names" in data:
            source_gdf.index.names = data["index_names"]
        if "crs" in data:
            source_gdf = source_gdf.set_crs(data["crs"])

    # Convergence history
    conv = None
    if "convergence" in data:
        c = data["convergence"]
        conv = ConvergenceHistory()
        conv._iterations = np.array(c["iterations"], dtype=np.int64)
        conv._mean_log_errors = np.array(c["mean_log_errors"])
        conv._max_log_errors = np.array(c["max_log_errors"])
        conv._mean_errors_pct = np.array(c["mean_errors_pct"])
        conv._max_errors_pct = np.array(c["max_errors_pct"])
        conv._size = len(c["iterations"])

    # Grid
    grid = None
    if "grid" in data and "bounds" in data["grid"]:
        g = data["grid"]
        grid = Grid(bounds=tuple(g["bounds"]), size=(g["sx"], g["sy"]))

    # Status
    try:
        status = MorphStatus(data.get("status", "completed"))
    except ValueError:
        status = MorphStatus.COMPLETED

    vertex_lineage = None
    if "vertex_lineage" in data:
        from .validity import VertexLineage

        vertex_lineage = VertexLineage.from_dict(data["vertex_lineage"])

    return Cartogram(
        snapshots=history,
        convergence=conv,
        status=status,
        niterations=niterations,
        duration=data.get("duration", 0.0),
        target_density=data.get("target_density"),
        grid=grid,
        _source_gdf=source_gdf,
        _source_landmarks=frame_sets_from(data.get("source_landmarks")),
        _source_coords=_coords_from(data.get("source_coords")),
        _probe_region=_array_from(data.get("probe_region")),
        _value_column=data.get("value_column"),
        vertex_lineage=vertex_lineage,
        _start=_state_from(data.get("start_state")),
        components=np.array(data["components"], dtype=np.int32) if "components" in data else None,
        _resolution=_resolution_from(data.get("projection")),
    )


_LAYOUT_ARRAYS = ("vertex", "ring_offsets", "polygon_offsets", "region_offsets", "single", "reversed_rings")
_STATE_ARRAYS = ("points", "added_from", "added_to", "added_at", "ring_areas", "x0", "outline")


def _encoded(array: Any) -> dict:
    """An array as its little-endian bytes in base64, which keeps every number exactly."""
    import numpy as np

    array = np.asarray(array)
    if array.dtype.kind == "i" and (not array.size or np.abs(array).max() < 2**31):
        array = array.astype("<i4")
    array = np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<")))
    return {
        "dtype": array.dtype.str,
        "shape": list(array.shape),
        "data": base64.b64encode(array.tobytes()).decode("ascii"),
    }


def _decoded(data: dict) -> Any:
    import numpy as np

    array = np.frombuffer(base64.b64decode(data["data"]), dtype=np.dtype(data["dtype"])).reshape(data["shape"])
    return array.astype(np.int64 if array.dtype.kind == "i" else array.dtype.newbyteorder("="))


def _state_data(state: Any) -> dict:
    """The JSON values of a state: the rings, once, and the positions of the points."""
    data = {name: _encoded(getattr(state.layout, name)) for name in _LAYOUT_ARRAYS}
    for name in _STATE_ARRAYS:
        if (value := getattr(state, name)) is not None:
            data[name] = _encoded(value)
    return data


def _state_from(data: dict | None) -> Any:
    if data is None:
        return None
    from .._map.layout import Layout
    from ._state import State

    layout = Layout(**{name: _decoded(data[name]) for name in _LAYOUT_ARRAYS})
    return State(layout, **{name: _decoded(data[name]) for name in _STATE_ARRAYS if name in data})


def _points_data(cartogram: "Cartogram", snapshot: Any) -> dict:
    """The landmarks, displacement coordinates and probes of a cartogram as JSON values; absent ones are left out."""
    data: dict = {}
    if snapshot.landmarks is not None:
        data["landmarks"] = _geometries_data(snapshot.landmarks)
    if cartogram._source_landmarks is not None:
        data["source_landmarks"] = frame_sets_data(cartogram._source_landmarks)
    for key, coords in (("coords", snapshot.coords), ("source_coords", cartogram._source_coords)):
        if coords is not None:
            data[key] = _coords_data(coords)
    arrays = {
        "landmark_area_scaling": snapshot.landmark_area_scaling,
        "coords_area_scaling": snapshot.coords_area_scaling,
        "probe_positions": snapshot.probe_positions,
        "probe_area_scaling": snapshot.probe_area_scaling,
        "probe_region": cartogram._probe_region,
    }
    data.update({key: value.tolist() for key, value in arrays.items() if value is not None})
    return data


def _geometries_data(geometries: Any) -> list:
    if hasattr(geometries, "geometry"):
        geometries = geometries.geometry.values
    return [None if g is None else g.__geo_interface__ for g in geometries]


def _geometries_from(data: list | None) -> list | None:
    from shapely.geometry import shape

    return None if data is None else [None if g is None else shape(g) for g in data]


def _coords_data(coords: Any) -> dict:
    from .algorithm import _detect_coordinate_format, _normalize_coordinates

    fmt, size = _detect_coordinate_format(coords)
    return {"format": fmt, "size": size, "xy": _normalize_coordinates(coords, fmt).tolist()}


def _coords_from(data: dict | None) -> Any:
    if data is None:
        return None
    import numpy as np

    from .algorithm import _convert_coords_to_input_format

    size = data["size"]
    size = tuple(tuple(s) for s in size) if data["format"] == "grid" else tuple(size)
    return _convert_coords_to_input_format(np.array(data["xy"], dtype=float).reshape(-1, 2), data["format"], size)


def _array_from(data: list | None) -> Any:
    import numpy as np

    return None if data is None else np.array(data)


def _resolution_data(resolution: Resolution | None) -> dict | None:
    if resolution is None:
        return None
    return {
        "sphere": resolution.sphere,
        "crs": None if resolution.crs is None else resolution.crs.to_wkt(),
        "input_crs": None if resolution.input_crs is None else resolution.input_crs.to_wkt(),
    }


def _resolution_from(data: dict | None) -> Resolution | None:
    if data is None:
        return None
    crs, input_crs = (None if data[key] is None else pyproj.CRS.from_wkt(data[key]) for key in ("crs", "input_crs"))
    return Resolution(data["sphere"], crs, input_crs)


def save_workflow(
    workflow: "CartogramWorkflow",
    path: str | Path,
) -> None:
    """Serialize CartogramWorkflow state to a pickle file.

    Saves the complete state including original data, all results,
    and options for later resumption.

    Parameters
    ----------
    workflow : CartogramWorkflow
        CartogramWorkflow instance to save
    path : str or Path
        Output file path (typically .pkl extension)

    Examples
    --------
    >>> workflow = CartogramWorkflow(gdf, 'population')
    >>> _ = workflow.morph()
    >>> save_workflow(workflow, 'checkpoint.pkl')
    """
    path = Path(path)
    with open(path, "wb") as f:
        pickle.dump(workflow, f)


def load_workflow(path: str | Path) -> "CartogramWorkflow":
    """Load CartogramWorkflow state from a pickle file.

    Parameters
    ----------
    path : str or Path
        Path to saved state file

    Returns
    -------
    CartogramWorkflow
        Restored CartogramWorkflow instance with full state

    Examples
    --------
    >>> workflow = load_workflow('checkpoint.pkl')
    >>> _ = workflow.morph()  # Continue refinement
    """
    path = Path(path)
    with open(path, "rb") as f:
        return pickle.load(f)  # noqa: S301


def export_history(
    history: Union["History", "ConvergenceHistory"],
    path: str | Path,
    output_format: str = "csv",
) -> None:
    """Export convergence history to CSV or JSON format.

    Parameters
    ----------
    history : History or ConvergenceHistory
        History object containing iteration snapshots, OR
        ConvergenceHistory with scalar error metrics for all iterations.
    path : str or Path
        Output file path
    output_format : str, default='csv'
        Output format: 'csv' or 'json'

    Examples
    --------
    >>> export_history(cartogram.convergence, 'convergence.csv')
    >>> export_history(cartogram.snapshots, 'convergence.json', output_format='json')
    """
    from .history import ConvergenceHistory

    path = Path(path)

    # Extract data from history
    data = []

    # Handle ConvergenceHistory (preferred - has all iterations)
    if isinstance(history, ConvergenceHistory):
        for i in range(len(history)):
            data.append({
                "iteration": int(history.iterations[i]),
                "mean_log_error": float(history.mean_log_errors[i]),
                "max_log_error": float(history.max_log_errors[i]),
                "mean_error_pct": float(history.mean_errors_pct[i]),
                "max_error_pct": float(history.max_errors_pct[i]),
            })
    else:
        # Fall back to extracting from snapshots
        for snapshot in history.snapshots:
            row: dict[str, Any] = {"iteration": snapshot.iteration}

            # Extract error metrics from MorphErrors object
            if hasattr(snapshot, "errors") and snapshot.errors is not None:
                row["mean_log_error"] = snapshot.errors.mean_log_error
                row["max_log_error"] = snapshot.errors.max_log_error
                row["mean_error_pct"] = snapshot.errors.mean_error_pct
                row["max_error_pct"] = snapshot.errors.max_error_pct

            data.append(row)

    if output_format.lower() == "json":
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
    elif output_format.lower() == "csv":
        if not data:
            return
        # Write CSV manually to avoid pandas dependency
        with open(path, "w") as f:
            headers = list(data[0].keys())
            f.write(",".join(headers) + "\n")
            for row in data:
                values = [str(row.get(h, "")) for h in headers]
                f.write(",".join(values) + "\n")
    else:
        raise ValueError(f"Unsupported format: {output_format}. Use 'csv' or 'json'.")
