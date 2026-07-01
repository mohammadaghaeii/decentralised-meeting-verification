#!/usr/bin/env python3
"""
run_parallel.py

Runs run_experiments.py on two meetings concurrently.

Usage:
    python run_parallel.py FOLDER1 FOLDER2 [--runs N]
"""

import argparse
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path


def check_memory_pressure():
    """Return free physical memory in GB on macOS, or None elsewhere."""
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
        page_size_bytes = 16384
        free_pages = 0
        for line in out.splitlines():
            if line.startswith("Pages free:"):
                free_pages = int(line.split(":")[1].strip().rstrip("."))
                break
        return free_pages * page_size_bytes / (1024 ** 3)
    except Exception:
        return None


def run_one_meeting(folder: str, runs: int, log_prefix: str):
    """Run run_experiments.py as a subprocess and stream prefixed output."""
    cmd = [sys.executable, "run_experiments.py", "--folder", folder, "--runs", str(runs)]
    print(f"[{log_prefix}] starting: {' '.join(cmd)}", flush=True)

    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    for line in proc.stdout:
        print(f"[{log_prefix}] {line.rstrip()}", flush=True)

    proc.wait()
    elapsed = time.time() - t0
    print(f"[{log_prefix}] FINISHED in {elapsed/60:.1f} min (exit code {proc.returncode})",
          flush=True)
    return proc.returncode


def main():
    parser = argparse.ArgumentParser(
        description="Run two meeting experiments in parallel."
    )
    parser.add_argument("folder1", help="First meeting audio folder")
    parser.add_argument("folder2", help="Second meeting audio folder")
    parser.add_argument("--runs", type=int, default=5,
                        help="Runs per condition")
    parser.add_argument("--force", action="store_true",
                        help="Skip memory pre-flight check")
    args = parser.parse_args()

    for f in (args.folder1, args.folder2):
        if not Path(f).is_dir():
            print(f"ERROR: folder does not exist: {f}", file=sys.stderr)
            sys.exit(1)

    free_gb = check_memory_pressure()
    if free_gb is not None:
        print(f"[parallel] Free physical memory: {free_gb:.1f} GB", flush=True)
        if free_gb < 6 and not args.force:
            print("[parallel] ABORTED: less than 6 GB free RAM. Use --force to override.",
                  file=sys.stderr)
            sys.exit(2)

    print(f"[parallel] Launching 2 meetings in parallel, {args.runs} runs each.")
    print(f"[parallel] Meeting A: {args.folder1}")
    print(f"[parallel] Meeting B: {args.folder2}")

    t0 = time.time()

    ctx = mp.get_context("spawn")
    p1 = ctx.Process(target=run_one_meeting, args=(args.folder1, args.runs, "A"))
    p2 = ctx.Process(target=run_one_meeting, args=(args.folder2, args.runs, "B"))

    p1.start()
    time.sleep(30)
    p2.start()

    p1.join()
    p2.join()

    total_elapsed = time.time() - t0
    print(f"\n[parallel] BOTH MEETINGS DONE in {total_elapsed/60:.1f} min total.",
          flush=True)

    if p1.exitcode != 0 or p2.exitcode != 0:
        print(f"[parallel] WARNING: meeting A exit={p1.exitcode}, "
              f"meeting B exit={p2.exitcode}", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
