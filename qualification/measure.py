"""Collect Linux process-level metrics for one command and bound its runtime."""

import os
from pathlib import Path
import signal
import subprocess
import time


def measure(argv, log_path, timeout, env=None):
    """Return elapsed seconds and exact child rusage (Linux ru_maxrss uses KiB)."""
    started = time.perf_counter()
    with Path(log_path).open("wb") as log:
        with subprocess.Popen(
            list(map(str, argv)), stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, **(env or {})}, start_new_session=True,
        ) as proc:
            timed_out = False
            while True:
                pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
                if pid:
                    break
                if time.perf_counter() - started >= timeout:
                    timed_out = True
                    os.killpg(proc.pid, signal.SIGKILL)
                    _, status, usage = os.wait4(proc.pid, 0)
                    break
                time.sleep(0.001)
            proc.returncode = os.waitstatus_to_exitcode(status)
    wall = time.perf_counter() - started
    return {
        "exit_code": proc.returncode,
        "timed_out": timed_out,
        "wall_s": wall,
        "user_s": usage.ru_utime,
        "system_s": usage.ru_stime,
        "peak_rss_kib": usage.ru_maxrss,
        "cpu_pct": 100 * (usage.ru_utime + usage.ru_stime) / wall,
    }


if __name__ == "__main__":
    # A fresh standard-library process prevents the child accounting on some
    # Linux hosts from inheriting a large fixture generator's RSS high-water.
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Measure a child from a lean process")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--timeout", type=int, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("Supply a command after --")
    args.report.write_text(json.dumps(measure(command, args.log, args.timeout), indent=2) + "\n")
