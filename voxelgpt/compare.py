"""
Put several runs' loss curves on one chart.

    python -m voxelgpt.compare layers_16 columns_16 rows_16 --out compare.png

Left panel: the full curves. Right panel: the same curves on a log scale, which
stretches out the flat tail where the runs actually differ.
"""

import argparse
import csv
import os


def read_log(name):
    with open(os.path.join("runs", name, "log.csv")) as f:
        rows = list(csv.DictReader(f))
    steps = [int(r["step"]) for r in rows]
    val = [float(r["val_loss"]) for r in rows]
    mins = float(rows[-1]["seconds"]) / 60
    return steps, val, mins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run names inside runs/")
    ap.add_argument("--out", default="compare.png")
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    print(f"{'run':14s} {'final val loss':>15s} {'best val loss':>14s} {'minutes':>8s}")
    for name in args.runs:
        steps, val, mins = read_log(name)
        a.plot(steps, val, label=name)
        b.plot(steps[1:], val[1:], label=name)  # skip step 0 so the log scale is readable
        print(f"{name:14s} {val[-1]:15.4f} {min(val):14.4f} {mins:8.0f}")
    a.set_title("Validation loss")
    b.set_title("Same, log scale (zoom on the tail)")
    b.set_yscale("log")
    for ax in (a, b):
        ax.set_xlabel("step")
        ax.set_ylabel("val loss")
        ax.grid(alpha=0.3, which="both")
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
