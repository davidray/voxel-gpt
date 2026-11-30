"""
Train the tiny voxel GPT.

    python -m voxelgpt.train --size 16 --steps 3000

Every `--eval_every` steps it measures the loss on held-out cubes the model never
trains on, logs both numbers to runs/<name>/log.csv, redraws loss.png, and saves
a checkpoint. Watch the two curves: when train keeps falling but val stops or
rises, the model has started memorizing (overfitting).
"""

import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch

from .blocks import VOCAB_SIZE
from .common import BOS, MODEL_VOCAB, pick_device
from .coarse import sketch_tokens
from .conditions import ANY, N_COND, N_COND_TOKENS, encode, labels_from_meta
from .model import GPT, GPTConfig
from .ordering import ORDERS, flatten


def load_sequences(path, split, order, coarse=False, cond=False, bos=BOS):
    """Load cubes and flatten each into a token sequence with BOS in front.
    With coarse=True, each sequence starts with its 64-token sketch (coarse.py).
    With cond=True, the building's 5 label tokens go right after BOS (conditions.py)."""
    data = np.load(path)
    vols = data[split]
    if coarse:
        seqs = np.stack([np.concatenate([sketch_tokens(v), flatten(v, order)]) for v in vols])
    else:
        seqs = np.stack([flatten(v, order) for v in vols])
    seqs = seqs.astype(np.int64)
    parts = [np.full((len(seqs), 1), bos, dtype=np.int64)]
    if cond:
        metas = data[f"meta_{split}"]
        parts.append(np.stack([encode(labels_from_meta(json.loads(m))) for m in metas]))
    return torch.from_numpy(np.concatenate(parts + [seqs], axis=1))


def get_batch(seqs, batch_size, device, n_cond=0, label_dropout=0.0):
    """Pick random cubes. x is the sequence, y is the same sequence shifted by one:
    at every position the target is simply 'the next block'.

    With labels (n_cond > 0): the label tokens are given, never predicted, so
    their targets become -1 (ignored by the loss). And each label is swapped for
    '<attr>:any' with probability label_dropout, so the model also learns to
    fill in whatever you leave unspecified."""
    ix = torch.randint(len(seqs), (batch_size,))
    s = seqs[ix].clone()
    if n_cond and label_dropout:
        drop = torch.rand(batch_size, n_cond) < label_dropout
        any_tok = torch.as_tensor(ANY).expand(batch_size, n_cond)
        s[:, 1:1 + n_cond] = torch.where(drop, any_tok, s[:, 1:1 + n_cond])
    x, y = s[:, :-1], s[:, 1:].clone()
    y[:, :n_cond] = -1
    return x.to(device), y.to(device)


def unigram_loss(seqs, n_cond=0):
    """The loss of a 'model' that knows only how common each block is and
    nothing about where blocks go. Our GPT has to beat this to have learned
    anything about structure."""
    counts = torch.bincount(seqs[:, 1 + n_cond:].reshape(-1), minlength=VOCAB_SIZE).float()
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * p.log()).sum())


@torch.no_grad()
def estimate_loss(model, seqs, batch_size, device, batches=10, n_cond=0):
    model.eval()
    losses = [model(*get_batch(seqs, batch_size, device, n_cond))[1].item()
              for _ in range(batches)]
    model.train()
    return sum(losses) / len(losses)


def lr_at(step, max_steps, max_lr, warmup):
    """Warm up for a few steps, then glide down a cosine curve to 10% of max.
    Big steps early would wreck the random starting weights; small steps late
    let the model settle into a good spot."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, max_steps - warmup)
    return max_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def plot(log_rows, baseline, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [r["step"] for r in log_rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps, [r["train_loss"] for r in log_rows], label="train")
    ax.plot(steps, [r["val_loss"] for r in log_rows], label="val (unseen cubes)")
    ax.axhline(baseline, color="gray", ls="--", lw=1, label="block-frequency baseline")
    ax.set_xlabel("step")
    ax.set_ylabel("loss (cross-entropy, nats per block)")
    ax.set_title("Voxel GPT loss curve")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=16)
    ap.add_argument("--data", default=None, help="defaults to data/terrain_<size>.npz")
    ap.add_argument("--order", default="layers", choices=ORDERS)
    ap.add_argument("--coarse", action="store_true",
                    help="draw a 4x4x4 sketch first, then the voxels (coarse.py)")
    ap.add_argument("--cond", action="store_true",
                    help="start each sequence with the building's labels (conditions.py)")
    ap.add_argument("--label_dropout", type=float, default=0.2)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--n_layer", type=int, default=4)
    ap.add_argument("--n_head", type=int, default=4)
    ap.add_argument("--n_embd", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--name", default=None, help="run name, defaults to <order>_<size>")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = args.device or pick_device()
    data = args.data or f"data/terrain_{args.size}.npz"
    name = args.name or f"{'coarse_' if args.coarse else ''}{args.order}_{args.size}"
    out = os.path.join("runs", name)
    os.makedirs(out, exist_ok=True)

    # With labels the vocabulary grows by the label tokens; BOS stays the last id.
    vocab = MODEL_VOCAB + (N_COND_TOKENS if args.cond else 0)
    bos = vocab - 1
    n_cond = N_COND if args.cond else 0
    train = load_sequences(data, "train", args.order, args.coarse, args.cond, bos)
    val = load_sequences(data, "val", args.order, args.coarse, args.cond, bos)
    seq_len = train.shape[1] - 1
    baseline = unigram_loss(train, n_cond)
    # Losses are reported per VOXEL so runs stay comparable. With a sketch there
    # are 64 extra tokens to predict, and their surprise counts too: the model had
    # to come up with the sketch, so it isn't free information.
    # Label tokens aren't predicted, so they don't count.
    per_voxel = (seq_len - n_cond) / args.size ** 3

    cfg = GPTConfig(
        vocab_size=vocab,
        block_size=seq_len,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPT(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)

    tokens_per_step = args.batch * seq_len
    print(f"device={device}  params={model.num_params():,}  order={args.order}")
    print(f"{len(train)} train cubes x {seq_len} tokens = {train.numel():,} tokens")
    print(f"{tokens_per_step:,} tokens per step; one pass over the data is "
          f"{len(train) * seq_len / tokens_per_step:.0f} steps")
    print(f"loss of a random guess:          {math.log(VOCAB_SIZE):.3f}")
    print(f"loss of block-frequency baseline: {baseline:.3f}\n")

    rows, t0 = [], time.time()
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            tr = estimate_loss(model, train, args.batch, device, n_cond=n_cond) * per_voxel
            va = estimate_loss(model, val, args.batch, device, n_cond=n_cond) * per_voxel
            rows.append({"step": step, "train_loss": tr, "val_loss": va,
                         "lr": lr_at(step, args.steps, args.lr, args.warmup),
                         "seconds": round(time.time() - t0, 1)})
            print(f"step {step:5d}  train {tr:.4f}  val {va:.4f}  "
                  f"({time.time() - t0:.0f}s)")
            with open(os.path.join(out, "log.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            plot(rows, baseline, os.path.join(out, "loss.png"))
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__,
                        "order": args.order, "size": args.size, "step": step,
                        "coarse": args.coarse, "data": data, "cond": args.cond},
                       os.path.join(out, "ckpt.pt"))
        if step == args.steps:
            break

        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.steps, args.lr, args.warmup)
        x, y = get_batch(train, args.batch, device, n_cond, args.label_dropout)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # guard against spikes
        opt.step()

    print(f"\nDone. Loss curve: {out}/loss.png   Checkpoint: {out}/ckpt.pt")


if __name__ == "__main__":
    main()
