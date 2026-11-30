"""
A minimal GPT, in the style of Andrej Karpathy's nanoGPT.

Nothing here is voxel-specific. The same code would train on text: it sees a
sequence of integer tokens and learns to predict the next one. That's the point
of the project: the exact recipe behind text LLMs, on blocks instead of words.

Shape notes: B = batch size, T = sequence length (time), C = embedding width.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 12
    block_size: int = 4096  # max sequence length = the "context length"
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.0


class SelfAttention(nn.Module):
    """Each token looks back at every earlier token and gathers what's useful.

    "Causal" means a token can only see the past, never the future. That is what
    makes the model a next-token predictor: at training time it can't cheat by
    peeking at the answer.
    """

    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.dropout = cfg.dropout

    def forward(self, x, cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # Split into heads: (B, n_head, T, head_size)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        causal = True
        if cache is not None:
            # During generation we remember every earlier token's keys and values
            # (the "KV cache"), so each new block costs one step, not a full re-read.
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
                causal = T > 1  # a single new token may look at everything before it
            cache["k"], cache["v"] = k, v
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=causal, dropout_p=self.dropout if self.training else 0.0
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    """A small two-layer network applied to each token on its own."""

    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """One transformer layer: attention (talk to other tokens), then MLP (think)."""

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = SelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x, cache=None):
        x = x + self.attn(self.ln1(x), cache)
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        # Token embedding: a learned vector for each block type.
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        # Position embedding: a learned vector for each position in the sequence.
        # Because our sequence is a flattened cube, position 0..4095 secretly
        # encodes an (x, y, z) location, and the model learns that mapping.
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        # Output head: turns each position's vector into one score per block type.
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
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

    def forward(self, idx, targets=None, caches=None, start_pos=0):
        """idx: (B, T) token ids. Returns logits (B, T, vocab) and the loss.

        The loss is cross-entropy: how surprised the model was by each true next
        block, averaged over every position. Lower is better.
        """
        B, T = idx.shape
        pos = torch.arange(start_pos, start_pos + T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for i, block in enumerate(self.blocks):
            x = block(x, None if caches is None else caches[i])
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            # Targets of -1 are skipped: used for tokens that are given, not predicted.
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                                   ignore_index=-1)
        return logits, loss

    @torch.no_grad()
    def generate(self, start, length, temperature=1.0, top_k=None):
        """Build a volume one block at a time, exactly like writing a sentence.

        start: (B, t) tokens to begin from (at least one).
        temperature: below 1 plays it safe (picks likely blocks), above 1 takes
        risks (more variety, more mistakes). Near 0 always picks the top choice.
        top_k: only ever choose among the k most likely blocks.
        """
        assert length <= self.cfg.block_size + 1  # the last block is sampled, never fed back
        caches = [{} for _ in self.blocks]
        idx = start
        logits, _ = self(idx, caches=caches)  # read the starting tokens once
        while idx.size(1) < length:
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)  # roll the dice
            idx = torch.cat([idx, nxt], dim=1)
            if idx.size(1) < length:
                logits, _ = self(nxt, caches=caches, start_pos=idx.size(1) - 1)
        return idx
