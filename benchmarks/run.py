"""
Run benchmarks and add their run time and peak memory to the stored results.

    uv run python benchmarks/run.py                                      # all benchmarks
    uv run python benchmarks/run.py benchmarks/test_voronoi_cartogram.py  # one file
    uv run python benchmarks/run.py -k sphere                            # the cases that match, as for pytest -k
    uv run python benchmarks/run.py --no-timing                          # memory only (--no-memory: time only)

The cases that run replace their stored results; all other stored results stay (see ``result_store.py``). Every
result is stored as soon as its case ends, so a run that stops keeps what it has measured. The exit code is 1 when a
case failed.

The run time is measured with all cases of a file in one process. The peak memory is measured in a second pass with a
new process for every case, which calls the benchmarked function twice (the first call loads and compiles what it
needs) and reports the memory of the second call (see ``peak_memory.py``).
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import peak_memory
import result_store

BENCHMARKS = Path(__file__).resolve().parent
ROOT = BENCHMARKS.parent


def _pytest(args: list[str], env: dict[str, str] | None = None, capture: bool = False) -> subprocess.CompletedProcess:
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--rootdir", str(ROOT), *args]
    env = {**os.environ, **(env or {})}
    return subprocess.run(command, cwd=ROOT, env=env, capture_output=capture, text=True, check=False)  # noqa: S603


def _ending(returncode: int) -> str:
    return f"process killed by signal {-returncode}" if returncode < 0 else f"process ended with code {returncode}"


def collect(file: str, keyword: str | None) -> list[str] | None:
    """The cases of a file or node id, or None when pytest cannot collect it."""
    done = _pytest(["--collect-only", "-q", file, *(["-k", keyword] if keyword else [])], capture=True)
    if done.returncode not in (0, 5):  # 5: nothing matches
        print(done.stdout + done.stderr, file=sys.stderr)
        return None
    return [line for line in done.stdout.splitlines() if "::" in line and line.startswith("benchmarks/")]


def time_cases(cases: list[str], output: Path, run_id: str, run: dict) -> None:
    """Time the cases of one file. After a process that dies, the cases it did not reach run in a new one."""
    remaining = list(cases)
    with tempfile.TemporaryDirectory() as directory:
        current = Path(directory) / "current"
        env = {
            "BENCHMARK_STORE": str(output),
            "BENCHMARK_RUN": json.dumps([run_id, run]),
            "BENCHMARK_CURRENT": str(current),
        }
        while remaining:
            current.unlink(missing_ok=True)
            done = _pytest(
                [*remaining, "--benchmark-enable", "--benchmark-min-rounds=1", "--benchmark-max-time=600", "-q"], env
            )
            if done.returncode in (0, 1):  # every case ran; the failed ones are recorded
                return
            case = current.read_text() if current.exists() else None
            if case not in remaining:  # it died before the first case
                for case in remaining:
                    result_store.record_failure(output, run_id, run, "timing", case, _ending(done.returncode))
                return
            result_store.record_failure(output, run_id, run, "timing", case, _ending(done.returncode))
            remaining = remaining[remaining.index(case) + 1 :]


def measure_case(case: str, output: Path, run_id: str, run: dict) -> None:
    """Peak memory of one case, measured in a process of its own."""
    with tempfile.TemporaryDirectory() as directory:
        report = Path(directory) / "memory.json"
        env = {**peak_memory.MALLOC_ENV, "BENCHMARK_MEMORY_OUT": str(report)}
        done = _pytest([case, "--benchmark-disable", "-q"], env, capture=True)
        memory = json.loads(report.read_text()) if report.exists() else None
    if done.returncode == 0 and memory is not None:
        result_store.record_memory(output, run_id, run, case, memory)
        print(f"{case}: peak memory {memory['peak_mb']:.0f} MiB")
        return
    if done.returncode == 1:
        lines = [line for line in done.stdout.splitlines() if line.startswith("E ")]
        error = lines[0].split()[1].rstrip(":") if lines else "test failed"
        error = error if error.isidentifier() else "test failed"
    elif done.returncode == 0:
        error = "not measured"
    else:
        error = _ending(done.returncode)
    result_store.record_failure(output, run_id, run, "memory", case, error)
    print(f"{case}: peak memory failed ({error})")
    print(done.stdout[-4000:] + done.stderr[-4000:], file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("targets", nargs="*", help="benchmark files or node ids (default: all files)")
    parser.add_argument("-k", dest="keyword", help="only the cases that match, as for pytest -k")
    parser.add_argument("--no-timing", action="store_true", help="do not measure the run time")
    parser.add_argument("--no-memory", action="store_true", help="do not measure the peak memory")
    parser.add_argument("--output", type=Path, default=result_store.DEFAULT_PATH, help="the stored results")
    args = parser.parse_args(argv)
    if not args.no_memory and not Path("/proc/self/clear_refs").exists():
        print("Peak memory needs Linux and is not measured.", file=sys.stderr)
        args.no_memory = True

    output = args.output.resolve()
    result_store.load(output)  # stop before the run if the stored results cannot be read
    run_id, run = result_store.new_run()
    targets = args.targets or [f"benchmarks/{path.name}" for path in sorted(BENCHMARKS.glob("test_*.py"))]
    selected: dict[str, list[str]] = {}
    every: dict[str, list[str]] = {}
    not_collected = []
    for target in targets:
        path, separator, test = target.partition("::")
        file = Path(path).resolve().relative_to(ROOT).as_posix()
        cases = collect(file + separator + test, args.keyword)
        known = collect(file, None)
        if cases is None or known is None:
            not_collected.append(file)
            continue
        every[file] = known
        selected[file] = list(dict.fromkeys(selected.get(file, []) + cases))
    result_store.prune(output, every)

    if not args.no_timing:
        for cases in selected.values():
            if cases:
                time_cases(cases, output, run_id, run)
    if not args.no_memory:
        for cases in selected.values():
            for case in cases:
                measure_case(case, output, run_id, run)

    failures = result_store.load(output)["failures"]
    failed = [
        (case, kind, e["error"]) for case, kinds in failures.items() for kind, e in kinds.items() if e["run"] == run_id
    ]
    count = sum(len(cases) for cases in selected.values())
    print(f"\n{count} cases, {len(failed)} failed measurements. Results: {output}")
    for case, kind, error in failed:
        print(f"  {kind} failed: {case} ({error})")
    for file in not_collected:
        print(f"  not collected: {file}")
    return 1 if failed or not_collected else 0


if __name__ == "__main__":
    sys.exit(main())
