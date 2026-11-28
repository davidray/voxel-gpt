"""
Draw voxel volumes as PNG images, so you can judge samples by eye.

    python -m voxelgpt.render data/terrain_16.npz --n 8 --out real.png
"""

import argparse

import numpy as np

from .blocks import BLOCKS, COLORS, ID


def draw(ax, vol, title=None):
    """Draw one [x, y, z] volume on a matplotlib 3D axis (y is up)."""
    # matplotlib's voxels() uses z as up, so swap y and z for display.
    v = vol.transpose(0, 2, 1)
    filled = v != ID["air"]
    colors = np.zeros(v.shape + (4,))
    for name, rgb in COLORS.items():
        alpha = 0.55 if name == "water" else 1.0
        colors[v == ID[name]] = (*rgb, alpha)
    ax.voxels(filled, facecolors=colors, edgecolor=(0, 0, 0, 0.08), linewidth=0.2)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=28, azim=-55)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=9)


def save_grid(vols, path, titles=None, cols=4):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(vols)
    rows = (n + cols - 1) // cols
    fig = plt.figure(figsize=(3 * cols, 3 * rows))
    for i, vol in enumerate(vols):
        ax = fig.add_subplot(rows, cols, i + 1, projection="3d")
        draw(ax, vol, titles[i] if titles else None)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help=".npz dataset or .npy samples")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default="preview.png")
    args = ap.parse_args()
    if args.path.endswith(".npz"):
        vols = np.load(args.path)[args.split][: args.n]
    else:
        vols = np.load(args.path)[: args.n]
    save_grid(list(vols), args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
