"""
Turning a 3D volume into a 1D sequence, and back.

A GPT reads a line of tokens, so we must pick an order to visit the voxels.
The order matters because the model predicts each block from the ones BEFORE it.

  "layers"  (default) y is the slowest axis: fill the whole bottom layer, then the
            next layer up, like a 3D printer. When the model places a block, the
            block directly below it was placed exactly size*size tokens earlier.

  "columns" y is the fastest axis: build one column bottom-to-top, then move to the
            next column. The block below is always the previous token, which makes
            gravity easy to learn, but a horizontal neighbor can be far away.

  "rows"    plain x, y, z nesting with z fastest: the "obvious" order, for comparison.

Trying each one and comparing loss curves is a good first experiment.
"""

import numpy as np

# For each order: the axis permutation that puts the volume into reading order.
# Volumes are indexed [x, y, z]; the LAST axis after transposing changes fastest.
ORDERS = {
    "layers": (1, 0, 2),   # read as [y][x][z]: y slowest
    "columns": (0, 2, 1),  # read as [x][z][y]: y fastest
    "rows": (0, 1, 2),     # read as [x][y][z]
}


def flatten(volume, order="layers"):
    """3D array [x, y, z] -> 1D token sequence."""
    return np.ascontiguousarray(volume.transpose(ORDERS[order])).reshape(-1)


def unflatten(seq, size, order="layers"):
    """1D token sequence -> 3D array [x, y, z]. Exact inverse of flatten."""
    perm = ORDERS[order]
    shaped = np.asarray(seq).reshape(size, size, size)
    return shaped.transpose(np.argsort(perm))
