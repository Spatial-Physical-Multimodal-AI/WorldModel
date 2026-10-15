#!/usr/bin/env python3
"""
Plot MAI-WM training curves from a local offline wandb run.

The training scripts run with WANDB_MODE=offline, so loss is written to
logs/<stage>/wandb/offline-run-*/run-*.wandb. This script parses that file directly and
prints a progress summary + saves a PNG loss curve. Safe to run WHILE training is
in progress (it reads the latest flushed records).

Usage:
    python Wan21/scripts/training/plot_offline_loss.py                 # latest run
    python Wan21/scripts/training/plot_offline_loss.py --run-dir logs/stage1/wandb/offline-run-xxx
    python Wan21/scripts/training/plot_offline_loss.py --out ./loss_curve.png --smooth 20
"""

import argparse, glob, os
from pathlib import Path
import numpy as np

from wandb.sdk.internal.datastore import DataStore
from wandb.proto import wandb_internal_pb2


def read_offline_run(wandb_file):
    """Return list of (step, {metric: value}) history records from a .wandb file."""
    ds = DataStore()
    ds.open_for_scan(wandb_file)
    records = []
    while True:
        data = ds.scan_data()
        if data is None:
            break
        rec = wandb_internal_pb2.Record()
        rec.ParseFromString(data)
        if rec.WhichOneof("record_type") != "history":
            continue
        h = rec.history
        item = {}
        for kv in h.item:
            key = "/".join(kv.nested_key) if kv.nested_key else kv.key
            item[key] = kv.value_json
        step = h.step.num if hasattr(h.step, "num") else int(getattr(h.step, "num", 0) or 0)
        records.append((step, item))
    ds.close()
    return records


def latest_run_dir():
    log_root = Path(__file__).resolve().parents[3] / "logs"
    runs = sorted(glob.glob(str(log_root / "*" / "wandb" / "offline-run-*")),
                  key=os.path.basename)
    if not runs:
        return None
    return runs[-1]


def ema_smooth(x, window):
    if window <= 1 or len(x) <= window:
        return x
    out = np.zeros_like(x, dtype=float)
    kernel = np.exp(-np.arange(window) / (window / 3.0))
    kernel /= kernel.sum()
    pad = window // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    for i in range(len(x)):
        out[i] = np.dot(kernel, xp[i:i + window])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=None,
                    help="offline run dir; defaults to latest logs/*/wandb/offline-run-*")
    ap.add_argument("--out", default="loss_curve.png", help="output PNG")
    ap.add_argument("--smooth", type=int, default=10,
                    help="EMA smoothing window for the plotted curve")
    ap.add_argument("--csv", default="", help="optional CSV dump of all metrics")
    args = ap.parse_args()

    run_dir = args.run_dir or latest_run_dir()
    if run_dir is None:
        print("No offline wandb run found under logs/*/wandb/. "
              "Use --run-dir for runs stored elsewhere.")
        return
    wfiles = glob.glob(os.path.join(run_dir, "run-*.wandb"))
    if not wfiles:
        print(f"No .wandb file in {run_dir}")
        return
    wfile = wfiles[0]

    records = read_offline_run(wfile)
    print(f"Reading {wfile}")
    print(f"Records: {len(records)}")

    # Build aligned arrays (only records that carry generator_loss)
    steps_arr, loss, gn, pit = [], [], [], []
    for step, item in records:
        if "generator_loss" not in item:
            continue
        steps_arr.append(step)
        loss.append(float(item["generator_loss"]))
        gn.append(float(item["generator_grad_norm"])
                  if "generator_grad_norm" in item else np.nan)
        pit.append(float(item["per iteration time"])
                   if "per iteration time" in item else np.nan)
    steps_arr = np.array(steps_arr)
    loss = np.array(loss)
    gn = np.array(gn)
    pit = np.array(pit)

    if len(loss) == 0:
        print("No generator_loss yet — training just started. Try again in a few minutes.")
        return

    # ---- console summary ----
    print(f"\n=== progress summary ===")
    print(f"current step      : {steps_arr[-1]}")
    print(f"loss  last/mean   : {loss[-1]:.4f} / {loss.mean():.4f}")
    if len(loss) > 1:
        half = max(1, len(loss) // 2)
        print(f"loss  early/late  : {loss[:half].mean():.4f} -> {loss[-half:].mean():.4f}")
    pit_clean = pit[~np.isnan(pit)]
    if len(pit_clean):
        per = pit_clean[-1]
        print(f"sec/step          : {per:.1f}")
        for ckpt_steps in (1000, 5000, 10000):
            print(f"  ETA to step {ckpt_steps:>6}: {per * (ckpt_steps - steps_arr[-1]) / 3600:.1f} h")
    gn_clean = gn[~np.isnan(gn)]
    if len(gn_clean):
        print(f"grad norm last    : {gn_clean[-1]:.4f}")

    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "generator_loss", "generator_grad_norm",
                        "per iteration time"])
            for i, s in enumerate(steps_arr):
                g = "" if np.isnan(gn[i]) else f"{gn[i]:.6g}"
                p = "" if np.isnan(pit[i]) else f"{pit[i]:.6g}"
                w.writerow([s, f"{loss[i]:.6g}", g, p])
        print(f"\nCSV saved to {args.csv}")

    # ---- plot ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
    ax = axes[0]
    ax.plot(steps_arr, loss, alpha=0.35, lw=1, label="raw")
    ax.plot(steps_arr, ema_smooth(loss, args.smooth), lw=2,
            label=f"smooth({args.smooth})")
    ax.set_ylabel("generator_loss")
    ax.legend(); ax.grid(alpha=0.3)
    ax.set_title("minWM Stage1 training (sekai) — offline wandb")

    ax = axes[1]
    if len(gn):
        ax.plot(steps_arr, gn, alpha=0.35, lw=1, label="raw")
        ax.plot(steps_arr, ema_smooth(gn, args.smooth), lw=2, label=f"smooth({args.smooth})")
    ax.set_ylabel("generator_grad_norm")
    ax.legend(); ax.grid(alpha=0.3)

    ax = axes[2]
    if len(pit):
        ax.plot(steps_arr, pit, alpha=0.35, lw=1, label="raw")
        ax.plot(steps_arr, ema_smooth(pit, args.smooth), lw=2, label=f"smooth({args.smooth})")
    ax.set_ylabel("sec / step")
    ax.set_xlabel("step")
    ax.legend(); ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f"\nPlot saved to {args.out}")


if __name__ == "__main__":
    main()
