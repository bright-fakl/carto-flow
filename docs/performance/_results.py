"""Tables of the performance pages that come from the stored benchmark results (``benchmark_results.json``)."""

import json
import os

from IPython.display import Markdown, display


def _load():
    for folder in (os.getcwd(), os.path.join(os.getcwd(), "docs", "performance")):
        path = os.path.join(folder, "benchmark_results.json")
        if os.path.exists(path) and os.path.getsize(path) > 0:
            with open(path, encoding="utf-8") as file:
                return json.load(file)
    return {}


def _of(cases, module):
    """The entries of one benchmark file, from a mapping of pytest node ids."""
    return {case: value for case, value in cases.items() if case.partition("::")[0] == f"benchmarks/{module}.py"}


def _table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + " --- |" * len(headers)]
    lines += ["| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |" for row in rows]
    display(Markdown("\n".join(lines)))


def _case_name(case):
    name, _, config = case.partition("::")[2].partition("[")
    return name.removeprefix("test_").replace("_", " "), config.rstrip("]")


def memory_by_case(module):
    """The peak memory added by the call (MiB) of every case of one benchmark file, by pytest node id."""
    return {case: m["peak_mb"] for case, m in _of(_load().get("memory", {}), module).items()}


def show_memory(module):
    """The peak memory of every case of one benchmark file."""
    data = _load()
    memory = _of(data.get("memory", {}), module)
    if not memory:
        display(Markdown("*The stored benchmark results hold no memory measurements.*"))
        return
    rows = [
        (
            *_case_name(case),
            f"{m['peak_mb']:,.0f}",
            f"{m['process_peak_mb']:,.0f}",
            data["runs"][m["run"]]["datetime"][:10],
        )
        for case, m in memory.items()
    ]
    _table(["benchmark", "case", "added by the call (MiB)", "whole process (MiB)", "measured"], rows)


def show_runs(module):
    """When, where and from which commit the results of one benchmark file were measured, and the cases that failed."""
    data = _load()
    benchmarks = {b["fullname"]: b["run"] for b in data.get("benchmarks", [])}
    timed = list(_of(benchmarks, module).values())
    measured = [entry["run"] for entry in _of(data.get("memory", {}), module).values()]
    ids = sorted(set(timed) | set(measured))
    if not ids:
        display(Markdown("*No benchmark results are stored for this page.*"))
    else:
        runs = [data["runs"][run_id] for run_id in ids]
        if len({json.dumps(run["machine"], sort_keys=True) for run in runs}) > 1:
            display(Markdown("**These results come from different machines. Do not compare them with each other.**"))
        elif len(ids) > 1:
            display(Markdown("These results come from several runs on the same kind of machine."))
        rows = []
        for run_id, run in zip(ids, runs, strict=False):
            machine, commit = run["machine"], run["commit"]
            ram = f", {machine['ram_gb']} GiB" if machine.get("ram_gb") else ""
            rows.append((
                run["datetime"][:16].replace("T", " "),
                f"{machine['cpu']}, {machine['cores']} cores{ram}, {machine['system']}",
                machine["python"],
                (commit.get("id") or "")[:10] + (" (modified)" if commit.get("dirty") else ""),
                timed.count(run_id),
                measured.count(run_id),
            ))
        _table(["run (UTC)", "machine", "Python", "commit", "cases timed", "cases with memory"], rows)
    failures = _of(data.get("failures", {}), module)
    if failures:
        display(Markdown("Cases that failed when they last ran (a number shown for one is from an earlier run):"))
        _table(
            ["benchmark", "case", "measurement", "failure"],
            [
                (*_case_name(case), kind, entry["error"])
                for case, kinds in failures.items()
                for kind, entry in kinds.items()
            ],
        )
