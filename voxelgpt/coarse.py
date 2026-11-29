"""
Coarse-to-fine: let the model draw a rough sketch before the details.

The cube is cut into 4x4x4 tiles (a 16^3 cube has 4x4x4 = 64 of them). Each tile
is summarized by ONE "sketch" token: what the tile mostly is.

The training sequence becomes:

    [BOS] [64 sketch tokens] [4,096 voxel tokens]

So when the model generates, it first decides the big picture ("leaves up here,
water in that corner, stone below") and only then places individual blocks, with
the whole sketch in view. Image models built like this are called "next-scale
prediction" models (VAR is a well-known one).

The sketch tokens use the same 12-block vocabulary. The model can tell sketch
from detail by position: positions 1-64 are always the sketch.
"""

import numpy as np

from .blocks import ID, VOCAB_SIZE
from .ordering import flatten, unflatten

TILE = 4
SKETCH_ORDER = "columns"


def sketch(vol, tile=TILE):
    """[s, s, s] voxels -> [s/tile]^3 sketch.

    Rule: if at least a quarter of the tile is non-air, the sketch token is its
    most common non-air block; otherwise the tile counts as air. (A plain
    majority vote would erase most trees, since a leafy tile is still mostly air.)
    """
    s = vol.shape[0]
    n = s // tile
    t = vol.reshape(n, tile, n, tile, n, tile).transpose(0, 2, 4, 1, 3, 5).reshape(n, n, n, -1)
    out = np.zeros((n, n, n), dtype=vol.dtype)
    for i in np.ndindex(n, n, n):
        cells = t[i]
        solid = cells[cells != ID["air"]]
        if len(solid) >= cells.size // 4:
            out[i] = np.bincount(solid, minlength=VOCAB_SIZE).argmax()
    return out


def sketch_tokens(vol):
    return flatten(sketch(vol), SKETCH_ORDER)


def n_sketch_tokens(size):
    return (size // TILE) ** 3


def sketch_to_volume(tokens, size):
    """Sketch tokens -> a full-size cube made of big 4x4x4 blocks (for pictures)."""
    n = size // TILE
    coarse = unflatten(np.asarray(tokens), n, SKETCH_ORDER)
    return coarse.repeat(TILE, 0).repeat(TILE, 1).repeat(TILE, 2)
