"""
Turning a 3D volume into a 1D sequence, and back.

A GPT reads a line of tokens, so we must pick an order to visit the voxels.
The order matters because the model predicts each block from the ones BEFORE it.

Simple orders (one pass over the whole cube):

  "layers"  y is the slowest axis: fill the whole bottom layer, then the next one
            up, like a 3D printer. The block directly below was placed
            size*size tokens earlier.
  "columns" y is the fastest axis: build one column bottom-to-top, then the next
            column. The block below is always the previous token.
  "rows"    plain x, y, z nesting with z fastest: the "obvious" order.

Tiled orders, written "tiled_<outer>_<inner>", e.g. "tiled_columns_rows":
  Cut the cube into 4x4x4 tiles. Visit the tiles in the <outer> order, and fill
  each tile completely, in the <inner> order, before moving to the next tile.
  Neighbors inside a tile stay close in the sequence in every direction.

Every order is just a fixed shuffle (a permutation) of the same voxels, so
flatten and unflatten are written once, for all of them.
"""

import numpy as np

TILE = 4

# For each simple order: the axis permutation that puts [x, y, z] into reading
# order. After transposing, the LAST axis is the one that changes fastest.
AXES = {
    "layers": (1, 0, 2),   # read as [y][x][z]: y slowest
    "columns": (0, 2, 1),  # read as [x][z][y]: y fastest
    "rows": (0, 1, 2),     # read as [x][y][z]
}

ORDERS = list(AXES) + [f"tiled_{o}_{i}" for o in AXES for i in AXES]


def _simple(vol, order):
    return vol.transpose(AXES[order]).reshape(-1)


def _tiled(vol, outer, inner, tile=TILE):
    s = vol.shape[0]
    n = s // tile
    # [X, x, Y, y, Z, z]: capital = which tile, small = position inside the tile.
    t = vol.reshape(n, tile, n, tile, n, tile)
    big = [0, 2, 4]    # axes X, Y, Z
    small = [1, 3, 5]  # axes x, y, z
    perm = [big[a] for a in AXES[outer]] + [small[a] for a in AXES[inner]]
    return t.transpose(perm).reshape(-1)


def visit_order(size, order):
    """For each step of the sequence, which voxel (as a flat [x, y, z] index) it
    visits. Computed by flattening a cube that holds its own index numbers."""
    ids = np.arange(size ** 3).reshape(size, size, size)
    if order in AXES:
        return _simple(ids, order)
    _, outer, inner = order.split("_")
    return _tiled(ids, outer, inner)


def flatten(volume, order="layers"):
    """3D array [x, y, z] -> 1D token sequence."""
    return volume.reshape(-1)[visit_order(volume.shape[0], order)]


def unflatten(seq, size, order="layers"):
    """1D token sequence -> 3D array [x, y, z]. Exact inverse of flatten."""
    out = np.empty(size ** 3, dtype=np.asarray(seq).dtype)
    out[visit_order(size, order)] = seq
    return out.reshape(size, size, size)
