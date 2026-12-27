"""The tools of the benchmarks: the peak memory measurement and the stored results."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "benchmarks"))

import peak_memory
import result_store

_CASE_A = "benchmarks/test_a.py::test_x[1]"
_CASE_B = "benchmarks/test_a.py::test_x[2]"


def _bench(case, mean):
    return {"fullname": case, "stats": {"mean": mean}}


def _record(path, run_id, cpu, case, mean):
    result_store.record_timing(path, run_id, {"machine": {"cpu": cpu}}, _bench(case, mean))


@pytest.mark.skipif(not Path("/proc/self/clear_refs").exists(), reason="needs Linux")
def test_peak_memory_counts_a_freed_allocation():
    def allocate():
        return float(np.ones(200 * 1024 * 1024 // 8).sum())

    np.ones(400 * 1024 * 1024 // 8).sum()  # an earlier, larger allocation must not count
    try:
        _, memory = peak_memory.measure(allocate)
    except peak_memory.Unavailable:
        pytest.skip("the peak resident memory cannot be reset here")
    assert memory["peak_mb"] == pytest.approx(200, abs=20)


def test_partial_run_keeps_other_results(tmp_path):
    path = tmp_path / "results.json"
    _record(path, "run1", "one", _CASE_A, 1.0)
    _record(path, "run1", "one", _CASE_B, 2.0)
    result_store.record_memory(path, "run1", {}, _CASE_A, {"peak_mb": 5.0, "process_peak_mb": 50.0})
    _record(path, "run2", "two", _CASE_A, 3.0)

    store = result_store.load(path)
    assert [(b["stats"]["mean"], b["run"]) for b in store["benchmarks"]] == [(3.0, "run2"), (2.0, "run1")]
    assert store["memory"][_CASE_A]["run"] == "run1"
    assert set(store["runs"]) == {"run1", "run2"}


def test_failure_keeps_the_earlier_result_until_the_case_succeeds(tmp_path):
    path = tmp_path / "results.json"
    _record(path, "run1", "one", _CASE_A, 1.0)
    result_store.record_failure(path, "run2", {}, "timing", _CASE_A, "MemoryError")
    store = result_store.load(path)
    assert store["benchmarks"][0]["stats"]["mean"] == 1.0
    assert store["failures"][_CASE_A]["timing"]["error"] == "MemoryError"

    _record(path, "run3", "one", _CASE_A, 2.0)
    store = result_store.load(path)
    assert store["failures"] == {}
    assert set(store["runs"]) == {"run3"}


def test_prune_drops_cases_that_no_longer_exist(tmp_path):
    path = tmp_path / "results.json"
    other = "benchmarks/test_b.py::test_y"
    for case in (_CASE_A, _CASE_B, other):
        _record(path, "run1", "one", case, 1.0)
    result_store.prune(path, {"benchmarks/test_a.py": [_CASE_A]})
    assert [b["fullname"] for b in result_store.load(path)["benchmarks"]] == [_CASE_A, other]


def test_reads_a_pytest_benchmark_file_without_the_host_name(tmp_path):
    path = tmp_path / "results.json"
    data = {
        "datetime": "2026-01-01T00:00:00+00:00",
        "machine_info": {"node": "host", "system": "Linux", "python_version": "3.12", "cpu": {"brand_raw": "cpu"}},
        "commit_info": {"id": "abc", "branch": "main", "dirty": False},
        "benchmarks": [_bench(_CASE_A, 1.0)],
    }
    path.write_text(json.dumps(data))
    result_store.save(path, result_store.load(path))
    assert "host" not in path.read_text()
    assert result_store.load(path)["benchmarks"][0]["run"] == "2026-01-01T00:00:00+00:00"


def test_unreadable_results_are_not_overwritten(tmp_path):
    path = tmp_path / "results.json"
    path.write_text("{ half a file")
    with pytest.raises(json.JSONDecodeError):
        _record(path, "run1", "one", _CASE_A, 1.0)
    assert path.read_text() == "{ half a file"
