"""
Build the training dataset: generate worlds, cut cubes, save them to disk.

    python -m voxelgpt.data --worlds 300 --size 16

Output: data/terrain_16.npz holding `train` and `val` arrays of shape
(count, size, size, size), one uint8 block id per voxel.

We keep the cubes 3D on disk and flatten them at training time, so the same data
can be read in any order (layers, columns, rows) without rebuilding.
"""

import argparse
import hashlib
import os

import numpy as np

from .blocks import BLOCKS, ID
from .terrain import crop_volumes, generate_world


def is_interesting(vol):
    """Drop cubes that are almost all air or almost all stone (see the proposal's
    cleaning steps). They teach the model very little."""
    n = vol.size
    air = (vol == ID["air"]).sum() / n
    stone = (vol == ID["stone"]).sum() / n
    return air < 0.9 and stone < 0.9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=300)
    ap.add_argument("--crops", type=int, default=20, help="cubes cut from each world")
    ap.add_argument("--size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    vols, seen = [], set()
    dropped_dupes = dropped_boring = 0
    for w in range(args.worlds):
        world, surface = generate_world(rng)
        for vol in crop_volumes(world, surface, args.size, args.crops, rng):
            h = hashlib.md5(vol.tobytes()).hexdigest()  # exact-duplicate check
            if h in seen:
                dropped_dupes += 1
                continue
            if not is_interesting(vol):
                dropped_boring += 1
                continue
            seen.add(h)
            vols.append(vol)
        if (w + 1) % 50 == 0:
            print(f"  {w + 1}/{args.worlds} worlds, {len(vols)} cubes")

    vols = np.stack(vols)
    rng.shuffle(vols)
    n_val = max(1, len(vols) // 20)  # hold out 5% to check for overfitting
    val, train = vols[:n_val], vols[n_val:]

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"terrain_{args.size}.npz")
    np.savez_compressed(path, train=train, val=val)

    print(f"\nSaved {path}: {len(train)} train cubes, {len(val)} val cubes")
    print(f"Dropped {dropped_dupes} duplicates and {dropped_boring} near-empty cubes")
    print(f"That's {train.size:,} training tokens.\n\nBlock frequencies (the 'air problem'):")
    counts = np.bincount(train.reshape(-1), minlength=len(BLOCKS)) / train.size
    for name, frac in sorted(zip(BLOCKS, counts), key=lambda t: -t[1]):
        print(f"  {name:10s} {frac:6.1%}  {'#' * int(frac * 60)}")


if __name__ == "__main__":
    main()
