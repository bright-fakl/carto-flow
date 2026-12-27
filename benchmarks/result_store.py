"""
The stored benchmark results (``docs/performance/benchmark_results.json``).

A run adds or replaces the results of the cases it ran and keeps all others. Every result names the run that
measured it, and ``runs`` holds the date, the machine and the commit of each run::

    {
      "format": 2,
      "runs": {run id: {"datetime": ..., "machine": {...}, "commit": {...}}},
      "benchmarks": [timing of one case, as pytest-benchmark reports it, with "run"],
      "memory": {case: {"peak_mb": ..., "process_peak_mb": ..., "run": run id}},
      "failures": {case: {"timing" or "memory": {"error": ..., "run": run id}}}
    }

A case is named by its pytest node id. Timing and memory are stored separately, so measuring one keeps the other. A
case that fails keeps its earlier result and is listed in ``failures`` until it succeeds.

Nothing that identifies a user or a computer (host name, paths) is stored.
"""

import datetime
import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Any

FORMAT = 2
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "docs" / "performance" / "benchmark_results.json"
KINDS = ("timing", "memory")


def empty() -> dict[str, Any]:
    return {"format": FORMAT, "runs": {}, "benchmarks": [], "memory": {}, "failures": {}}


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _machine(cpu: str, cores: Any, system: str, python: str, ram_gb: Any) -> dict[str, Any]:
    return {"cpu": cpu, "cores": cores, "system": system, "python": python, "ram_gb": ram_gb}


def _git(*args: str) -> str:
    try:
        done = subprocess.run(["git", *args], cwd=Path(__file__).parent, capture_output=True, text=True, check=True)  # noqa: S603, S607
    except (OSError, subprocess.CalledProcessError):
        return ""
    return done.stdout.strip()


def new_run() -> tuple[str, dict[str, Any]]:
    """The id and the description of a run that starts now on this machine."""
    now = datetime.datetime.now(datetime.timezone.utc)
    try:
        ram_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3)
    except (AttributeError, OSError, ValueError):
        ram_gb = None
    # the stored results change with every run, so they do not make the code "modified"
    changed = _git("status", "--porcelain", "--untracked-files=no", "--", ":/", ":(exclude,top)docs/performance")
    run = {
        "datetime": now.isoformat(timespec="seconds"),
        "machine": _machine(_cpu_name(), os.cpu_count(), platform.system(), platform.python_version(), ram_gb),
        "commit": {
            "id": _git("rev-parse", "HEAD"),
            "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(changed),
        },
    }
    return now.isoformat(), run


def _from_pytest_benchmark(data: dict[str, Any]) -> dict[str, Any]:
    """A file written by ``pytest --benchmark-json``, which holds one run."""
    machine, commit = data.get("machine_info", {}), data.get("commit_info", {})
    cpu = machine.get("cpu", {})
    run_id = data["datetime"]
    store = empty()
    store["runs"][run_id] = {
        "datetime": run_id,
        "machine": _machine(
            cpu.get("brand_raw", ""),
            cpu.get("count"),
            machine.get("system", ""),
            machine.get("python_version", ""),
            None,
        ),
        "commit": {key: commit.get(key) for key in ("id", "branch", "dirty")},
    }
    store["benchmarks"] = [{**bench, "run": run_id} for bench in data["benchmarks"]]
    return store


def load(path: Path) -> dict[str, Any]:
    """The stored results, empty when there is no file. A file that cannot be read raises, so it is not overwritten."""
    if not path.exists() or path.stat().st_size == 0:
        return empty()
    data = json.loads(path.read_text(encoding="utf-8"))
    if "format" not in data:
        return _from_pytest_benchmark(data)
    if data["format"] != FORMAT:
        raise ValueError(f"unknown format {data['format']} of the stored benchmark results")
    return {**empty(), **data}


def save(path: Path, store: dict[str, Any]) -> None:
    """Write the results, without the runs that no result names, in a way that never leaves half a file."""
    used = {bench["run"] for bench in store["benchmarks"]}
    used |= {entry["run"] for entry in store["memory"].values()}
    used |= {entry["run"] for kinds in store["failures"].values() for entry in kinds.values()}
    store = {
        "format": FORMAT,
        "runs": {key: store["runs"][key] for key in sorted(used)},
        "benchmarks": sorted(store["benchmarks"], key=lambda bench: bench["fullname"]),
        "memory": dict(sorted(store["memory"].items())),
        "failures": dict(sorted(store["failures"].items())),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(store, indent=4) + "\n", encoding="utf-8")
    temporary.replace(path)


def _succeeded(store: dict[str, Any], kind: str, case: str) -> None:
    kinds = store["failures"].get(case, {})
    kinds.pop(kind, None)
    if not kinds:
        store["failures"].pop(case, None)


def record_timing(path: Path, run_id: str, run: dict[str, Any], bench: dict[str, Any]) -> None:
    store = load(path)
    store["runs"][run_id] = run
    case = bench["fullname"]
    store["benchmarks"] = [b for b in store["benchmarks"] if b["fullname"] != case] + [{**bench, "run": run_id}]
    _succeeded(store, "timing", case)
    save(path, store)


def record_memory(path: Path, run_id: str, run: dict[str, Any], case: str, memory: dict[str, float]) -> None:
    store = load(path)
    store["runs"][run_id] = run
    store["memory"][case] = {**memory, "run": run_id}
    _succeeded(store, "memory", case)
    save(path, store)


def record_failure(path: Path, run_id: str, run: dict[str, Any], kind: str, case: str, error: str) -> None:
    """*error* is an exception type or how the process ended: messages can hold local paths."""
    store = load(path)
    store["runs"][run_id] = run
    store["failures"].setdefault(case, {})[kind] = {"error": error, "run": run_id}
    save(path, store)


def prune(path: Path, cases: dict[str, list[str]]) -> None:
    """Drop the results of cases that no longer exist. *cases* holds all cases of each benchmark file of a run."""

    def gone(case: str) -> bool:
        file = case.partition("::")[0]
        return file in cases and case not in cases[file]

    store = load(path)
    before = json.dumps(store, sort_keys=True)
    store["benchmarks"] = [b for b in store["benchmarks"] if not gone(b["fullname"])]
    for section in ("memory", "failures"):
        store[section] = {case: value for case, value in store[section].items() if not gone(case)}
    if json.dumps(store, sort_keys=True) != before:
        save(path, store)
