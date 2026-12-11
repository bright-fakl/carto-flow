"""JSON form of the index labels and column values that ``SymbolCartogram.save`` writes.

A value that JSON has no type for (a date, a duration, a period, a tuple, a missing time) is written as an object
with its type, so that :func:`_decode` returns it as it was.
"""

from __future__ import annotations

import datetime
from typing import Any

import numpy as np
import pandas as pd

_TYPE = "__carto_flow_type__"


def _encode(value: Any) -> Any:
    """*value* as something ``json.dump`` writes."""
    if isinstance(value, np.datetime64 | np.timedelta64):
        value = pd.Timestamp(value) if isinstance(value, np.datetime64) else pd.Timedelta(value)
    elif isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, tuple):
        return {_TYPE: "tuple", "value": [_encode(v) for v in value]}
    if value is pd.NaT:
        return {_TYPE: "NaT"}
    if value is pd.NA:
        return None
    if isinstance(value, pd.Timestamp):
        zone = None if value.tz is None else str(value.tz)
        return {_TYPE: "timestamp", "value": value.isoformat(), "tz": zone}
    if isinstance(value, datetime.datetime):
        return _encode(pd.Timestamp(value))
    if isinstance(value, datetime.date):
        return {_TYPE: "date", "value": value.isoformat()}
    if isinstance(value, datetime.timedelta):
        return {_TYPE: "timedelta", "value": pd.Timedelta(value).isoformat()}
    if isinstance(value, pd.Period):
        return {_TYPE: "period", "value": str(value), "freq": value.freqstr}
    return value


def _decode(value: Any) -> Any:
    """The value that :func:`_encode` wrote."""
    if not isinstance(value, dict) or _TYPE not in value:
        return value
    kind = value[_TYPE]
    if kind == "tuple":
        return tuple(_decode(v) for v in value["value"])
    if kind == "NaT":
        return pd.NaT
    if kind == "timestamp":
        stamp = pd.Timestamp(value["value"])
        return stamp if value["tz"] is None else stamp.tz_convert(value["tz"])
    if kind == "date":
        return datetime.date.fromisoformat(value["value"])
    if kind == "timedelta":
        return pd.Timedelta(value["value"])
    if kind == "period":
        return pd.Period(value["value"], freq=value["freq"])
    raise ValueError(f"Unknown value type in the saved file: {kind!r}")


def _encode_index(index: pd.Index) -> dict[str, Any]:
    """The labels of an index, its level names and whether it is a ``MultiIndex``."""
    return {
        "source_index": [_encode(label) for label in index],
        "source_index_names": [_encode(name) for name in index.names],
        "source_index_multi": isinstance(index, pd.MultiIndex),
    }


def _decode_index(data: dict[str, Any], n: int) -> pd.Index:
    """The index of a saved source table of *n* rows; files without names or flags load as before."""
    if "source_index" not in data:
        return pd.RangeIndex(n)
    labels = [_decode(label) for label in data["source_index"]]
    names = [_decode(name) for name in data.get("source_index_names", [None])]
    if data.get("source_index_multi"):
        return pd.MultiIndex.from_tuples(labels, names=names)
    return pd.Index(labels, name=names[0], tupleize_cols=False)
