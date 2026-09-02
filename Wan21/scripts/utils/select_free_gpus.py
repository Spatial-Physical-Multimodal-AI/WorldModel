#!/usr/bin/env python3
"""
Select the `num` most-idle GPUs and print their physical ids as a
comma-separated list, ready to be assigned to ``CUDA_VISIBLE_DEVICES``.

Idleness is measured primarily by memory usage (MiB) — smallest first — with GPU
utilization (%) used as a tiebreaker. Pass ``--metric util`` to sort by
utilization first instead.

Usage:
    # the 4 freest GPUs (comma-separated, no trailing newline)
    python Wan21/scripts/utils/select_free_gpus.py --num 4

    # keep some physical GPUs out of the pool (e.g. already busy with other jobs)
    python Wan21/scripts/utils/select_free_gpus.py --num 4 --exclude 0,2

    # sort by utilization instead of memory
    python Wan21/scripts/utils/select_free_gpus.py --num 4 --metric util
"""

import argparse
import subprocess
import sys


def query_gpus():
    """Return a list of (index, memory_used_mib, utilization_pct)."""
    out = subprocess.check_output(
        ["nvidia-smi",
         "--query-gpu=index,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"],
        text=True,
    )
    gpus = []
    for line in out.strip().splitlines():
        idx, mem, util = line.split(",")
        gpus.append((int(idx.strip()), int(mem.strip()), int(util.strip())))
    return gpus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, required=True,
                    help="number of GPUs to select")
    ap.add_argument("--exclude", type=str, default="",
                    help="comma-separated physical GPU ids to exclude")
    ap.add_argument("--metric", choices=["memory", "util"], default="memory",
                    help="sort by memory usage or GPU utilization")
    args = ap.parse_args()

    exclude = {int(x) for x in args.exclude.split(",") if x.strip()}
    gpus = [g for g in query_gpus() if g[0] not in exclude]

    if args.metric == "util":
        gpus.sort(key=lambda g: (g[2], g[1]))   # utilization, then memory
    else:
        gpus.sort(key=lambda g: (g[1], g[2]))   # memory, then utilization

    ids = ",".join(str(g[0]) for g in gpus[:args.num])
    sys.stdout.write(ids)


if __name__ == "__main__":
    main()
