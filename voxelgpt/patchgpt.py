"""
Milestone 4a: 32x32x32 buildings with a two-level GPT (a "patch" model).

Why the old model can't just be made bigger
-------------------------------------------
A 32^3 cube is 32,768 voxels, 8x more than 16^3. If every voxel were a token,
attention would compare each token with every earlier one: 64x more work than
before (8x more tokens, each looking back 8x further). That would take days on
the Mac.

The fix: read the cube in 2x2x2 patches
---------------------------------------
Cut the cube into 2x2x2 patches. That's 16^3 = 4,096 patches, the same number
of tokens the 16^3 model already handled. Two models share the work:

  * the GLOBAL model (the big one) reads one token per patch. It sees the
    whole building so far and decides, roughly, what the next patch should be.
  * the LOCAL model (a tiny one) then writes the 8 blocks inside that patch,
    one at a time, using the global model's summary plus the blocks it has
    already written in this patch.

Nothing is thrown away: every voxel is still predicted, one by one, so the
loss means exactly what it did before. This design is called MEGABYTE (Meta,
2023), where it reads raw bytes in patches instead of using a tokenizer.

How a patch becomes one token: each of the 8 blocks in the patch has an
embedding that depends on what it is AND where it sits in the patch, and the
8 are added up. (Like a word made of letters, where each letter's position
in the word matters.)

Positions: x, y, z instead of "token number 2,731"
--------------------------------------------------
The 16^3 model learned one position vector per token, 4,096 of them, each
seen only once per cube. Here each patch gets x + y + z vectors (16 values
each). "Height 3" is the same vector everywhere, so the model learns what
height means once, not 256 times.

Fix for empty samples: the sketch is wired straight in
------------------------------------------------------
The v2 model drew a sensible sketch and then sometimes ignored it: the
blocks-pass had to work out on its own which sketch token lay under the
voxel it was about to place, and if it started the building late, it often
never started at all. Now, when the local model writes a patch, it is handed
the sketch token of the 4x4x4 tile that patch sits in, added straight into
its input. "The sketch says stone here" can't get lost any more.

Sequence layout for the global model:

    [BOS] [5 labels] [512 sketch tokens] [4,096 patches, minus the last]

The output at the position just before patch k is the summary the local
model uses to write patch k.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

from .model import Block, GPTConfig
from .ordering import visit_order

PATCH = 2        # patch edge, in voxels
TILE = 4         # sketch tile edge, in voxels
PATCH_VOXELS = PATCH ** 3
# Inside a patch, write the 8 blocks bottom-to-top first (y fastest), the same
# "columns" idea that worked best before: the block below is the previous one.
INNER_AXES = (0, 2, 1)  # [x][z][y]


@dataclass
class PatchConfig:
    vocab_size: int          # all token ids: blocks, label tokens, BOS
    n_blocks: int = 32       # block types (what a voxel can be)
    size: int = 32
    n_prefix: int = 518      # BOS + labels + sketch
    n_sketch: int = 512
    order: str = "columns"   # order the patches are visited in
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 192
    local_layer: int = 2
    local_head: int = 4
    local_embd: int = 128
    dropout: float = 0.0
    checkpoint: bool = False  # trade compute for memory while training (see run_global)


# ---------------------------------------------------------------------------
# Turning cubes into patches and sketches (fast, batched, works on GPU tensors)
# ---------------------------------------------------------------------------

def patch_grid_order(size, order):
    """For each patch in reading order: its flat index in the (size/2)^3 grid."""
    return torch.as_tensor(visit_order(size // PATCH, order))


def to_patches(vols, order):
    """(B, s, s, s) voxels -> (B, N, 8) patches in reading order."""
    B, s = vols.shape[0], vols.shape[1]
    n = s // PATCH
    t = vols.reshape(B, n, PATCH, n, PATCH, n, PATCH)
    # [B, X, Y, Z, x, z, y]: which patch, then position inside it (y fastest).
    t = t.permute(0, 1, 3, 5, 2, 6, 4).reshape(B, n ** 3, PATCH_VOXELS)
    return t[:, patch_grid_order(s, order).to(t.device)]


def from_patches(patches, size, order):
    """Exact inverse of to_patches."""
    B = patches.shape[0]
    n = size // PATCH
    grid = torch.empty_like(patches)
    grid[:, patch_grid_order(size, order).to(patches.device)] = patches
    t = grid.reshape(B, n, n, n, PATCH, PATCH, PATCH)  # [B, X, Y, Z, x, z, y]
    return t.permute(0, 1, 4, 2, 6, 3, 5).reshape(B, size, size, size)


def sketches(vols, n_blocks, air=0, tile=TILE):
    """Batched version of coarse.sketch: (B, s, s, s) -> (B, s/4, s/4, s/4).
    A tile with at least a quarter non-air is its most common non-air block."""
    B, s = vols.shape[0], vols.shape[1]
    n = s // tile
    t = vols.reshape(B, n, tile, n, tile, n, tile).permute(0, 1, 3, 5, 2, 4, 6)
    t = t.reshape(B, n, n, n, tile ** 3).long()
    counts = torch.zeros(B, n, n, n, n_blocks, dtype=torch.int32, device=vols.device)
    counts.scatter_add_(-1, t, torch.ones_like(t, dtype=torch.int32))
    solid = counts.clone()
    solid[..., air] = 0
    best = solid.argmax(-1)
    keep = solid.sum(-1) >= tile ** 3 // 4
    return torch.where(keep, best, torch.full_like(best, air))


def sketch_order(size):
    """Sketch tokens are read in columns order, like coarse.py."""
    return torch.as_tensor(visit_order(size // TILE, "columns"))


def tile_of_patch(size, order):
    """For each patch in reading order: which sketch token (0..511) covers it."""
    n = size // PATCH
    m = size // TILE
    per = TILE // PATCH
    ids = np.arange(n ** 3).reshape(n, n, n)
    X, Y, Z = np.unravel_index(ids.reshape(-1), (n, n, n))
    tile_flat = (X // per) * m * m + (Y // per) * m + (Z // per)
    # position of each tile in the sketch's reading order
    rank = np.empty(m ** 3, dtype=np.int64)
    rank[visit_order(m, "columns")] = np.arange(m ** 3)
    return torch.as_tensor(rank[tile_flat][visit_order(n, order)])


def patch_xyz(size, order):
    """(N, 3) patch coordinates in reading order."""
    n = size // PATCH
    flat = visit_order(n, order)
    return torch.as_tensor(np.stack(np.unravel_index(flat, (n, n, n)), axis=1))


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------

class PatchGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        C, n = cfg.n_embd, cfg.size // PATCH
        g = GPTConfig(n_head=cfg.n_head, n_embd=C, dropout=cfg.dropout)
        loc = GPTConfig(n_head=cfg.local_head, n_embd=cfg.local_embd, dropout=cfg.dropout)

        # Global model inputs
        self.tok_emb = nn.Embedding(cfg.vocab_size, C)           # BOS, labels, sketch
        self.prefix_pos = nn.Embedding(cfg.n_prefix, C)          # position in the prefix
        self.voxel_emb = nn.Embedding(PATCH_VOXELS * cfg.n_blocks, C)  # (slot, block) pairs
        self.px = nn.Embedding(n, C)
        self.py = nn.Embedding(n, C)
        self.pz = nn.Embedding(n, C)
        self.blocks = nn.ModuleList([Block(g) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(C)
        self.head = nn.Linear(C, cfg.vocab_size, bias=False)     # predicts sketch tokens

        # Local model
        L = cfg.local_embd
        self.to_local = nn.Linear(C, L)
        self.sketch_local = nn.Embedding(cfg.n_blocks, L)        # the sketch, wired in
        self.local_tok = nn.Embedding(cfg.n_blocks + 1, L)       # +1: "start of patch"
        self.local_slot = nn.Embedding(PATCH_VOXELS, L)
        self.local_blocks = nn.ModuleList([Block(loc) for _ in range(cfg.local_layer)])
        self.local_ln = nn.LayerNorm(L)
        self.local_head = nn.Linear(L, cfg.n_blocks, bias=False)

        self.register_buffer("xyz", patch_xyz(cfg.size, cfg.order), persistent=False)
        self.register_buffer("tile_idx", tile_of_patch(cfg.size, cfg.order), persistent=False)
        self.register_buffer("slot_offset", torch.arange(PATCH_VOXELS) * cfg.n_blocks,
                             persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    # -- pieces ---------------------------------------------------------------

    def patch_pos(self, k):
        """Position vector(s) for patch index k (tensor of indices)."""
        x, y, z = self.xyz[k].unbind(-1)
        return self.px(x) + self.py(y) + self.pz(z)

    def embed_patches(self, patches, k):
        """(B, T, 8) blocks -> (B, T, C). k: (T,) which patches these are."""
        e = self.voxel_emb(patches.long() + self.slot_offset).sum(-2)
        return e + self.patch_pos(k)

    def run_global(self, x, caches=None):
        """Activation checkpointing: normally every layer keeps its attention
        table (4,600 x 4,600 numbers per head per cube) in memory until the
        backward pass needs it. With checkpoint on, a layer forgets them and
        recomputes them during backward. About a third more compute, but only
        one layer's tables are alive at a time, so it fits in the Mac's memory."""
        for i, b in enumerate(self.blocks):
            if self.cfg.checkpoint and self.training and caches is None:
                x = torch.utils.checkpoint.checkpoint(b, x, use_reentrant=False)
            else:
                x = b(x, None if caches is None else caches[i])
        return self.ln_f(x)

    def local_context(self, h, k, sketch):
        """Global summary for patch k, plus the sketch tile under it and its
        position. h: (B, T, C), k: (T,), sketch: (B, 512) -> (B, T, L)"""
        tile = sketch.gather(1, self.tile_idx[k].expand(sketch.shape[0], -1))
        return self.to_local(h + self.patch_pos(k)) + self.sketch_local(tile)

    def run_local(self, ctx, inp):
        """ctx: (M, L), inp: (M, t) tokens so far in each patch (starting with
        the start token) -> logits (M, t, n_blocks)."""
        t = inp.shape[1]
        x = self.local_tok(inp) + self.local_slot.weight[:t] + ctx[:, None]
        for b in self.local_blocks:
            x = b(x)
        return self.local_head(self.local_ln(x))

    # -- training ---------------------------------------------------------------

    def forward(self, prefix, patches, prefix_targets):
        """prefix: (B, P) BOS + labels + sketch. patches: (B, N, 8) the cube.
        prefix_targets: (B, P-1) next-token targets for the prefix (-1 = not graded).

        Returns (sketch_loss_sum, voxel_loss_sum, n_sketch_graded, n_voxels):
        sums, so the caller can turn them into a loss per voxel."""
        cfg = self.cfg
        B, P = prefix.shape
        N = patches.shape[1]
        k = torch.arange(N, device=prefix.device)
        x = torch.cat([self.tok_emb(prefix) + self.prefix_pos.weight[:P],
                       self.embed_patches(patches[:, :-1], k[:-1])], dim=1)
        h = self.run_global(x)

        # 1) The sketch (and BOS->first label, which is masked out).
        logits = self.head(h[:, :P - 1])
        sk = F.cross_entropy(logits.reshape(-1, logits.size(-1)), prefix_targets.reshape(-1),
                             ignore_index=-1, reduction="sum")
        n_sk = (prefix_targets >= 0).sum()

        # 2) The voxels, patch by patch, through the local model.
        sketch = prefix[:, P - cfg.n_sketch:]
        ctx = self.local_context(h[:, P - 1:], k, sketch)          # (B, N, L)
        start = torch.full((B, N, 1), cfg.n_blocks, device=prefix.device, dtype=torch.long)
        inp = torch.cat([start, patches[..., :-1].long()], dim=-1)
        lg = self.run_local(ctx.reshape(B * N, -1), inp.reshape(B * N, -1))
        vx = F.cross_entropy(lg.reshape(-1, cfg.n_blocks), patches.reshape(-1).long(),
                             reduction="sum")
        return sk, vx, n_sk, patches.numel()

    # -- generation -------------------------------------------------------------

    @torch.no_grad()
    def generate(self, prompt, temperature=1.0, top_k=None, sketch=None):
        """prompt: (B, 1 + n_cond) BOS + labels. Draws the sketch first (unless
        one is given), then the voxels patch by patch. Returns (sketch, patches)."""
        cfg = self.cfg
        B, dev = prompt.shape[0], prompt.device

        def pick(logits, allowed):
            logits = logits[..., :allowed] / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[..., [-1]]] = -float("inf")
            return torch.multinomial(F.softmax(logits, -1), 1)

        caches = [{} for _ in self.blocks]
        P0 = prompt.shape[1]
        h = self.run_global(self.tok_emb(prompt) + self.prefix_pos.weight[:P0], caches)
        drawn = []
        for i in range(cfg.n_sketch):
            nxt = sketch[:, i:i + 1] if sketch is not None else pick(self.head(h[:, -1]), cfg.n_blocks)
            drawn.append(nxt)
            pos = P0 + i
            h = self.run_global(self.tok_emb(nxt) + self.prefix_pos.weight[pos], caches)
        sk = torch.cat(drawn, 1)

        N = (cfg.size // PATCH) ** 3
        out = torch.zeros(B, N, PATCH_VOXELS, dtype=torch.long, device=dev)
        for k in range(N):
            kk = torch.tensor([k], device=dev)
            ctx = self.local_context(h[:, -1:], kk, sk)[:, 0]          # (B, L)
            inp = torch.full((B, 1), cfg.n_blocks, dtype=torch.long, device=dev)
            for j in range(PATCH_VOXELS):
                v = pick(self.run_local(ctx, inp)[:, -1], cfg.n_blocks)
                out[:, k, j] = v[:, 0]
                inp = torch.cat([inp, v], 1)
            if k < N - 1:
                h = self.run_global(self.embed_patches(out[:, k:k + 1], kk), caches)
        return sk, out


def sketch_agreement(sketch, vols, n_blocks):
    """How well did the blocks follow the sketch? Re-sketch the finished cube
    and compare: the share of tiles the sketch called solid that really came
    out solid. Real buildings score 1.0 by definition. sketch: (B, 512) in
    reading order, vols: (B, s, s, s). Returns (B,) floats."""
    redo = sketches(vols, n_blocks).reshape(len(vols), -1)[:, sketch_order(vols.shape[1]).to(vols.device)]
    solid = sketch != 0
    hit = (solid & (redo != 0)).sum(1).float()
    return hit / solid.sum(1).clamp(min=1).float()
