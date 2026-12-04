"""
Generate new terrain from a trained model, look at it, and score it.

    python -m voxelgpt.sample runs/layers_16 --n 8 --temperature 1.0

Writes into the run folder:
  samples_t1.0.npy    the raw volumes
  samples_t1.0.png    a picture of them, next to real cubes for comparison
  minecraft/          a datapack you can drop into a Minecraft world (see README)
"""

import argparse
import json
import os

import numpy as np
import torch

from .blocks import BLOCKS, ID, MINECRAFT_NAMES
from .blocks import VOCAB_SIZE
from .coarse import n_sketch_tokens, sketch_to_volume
from .conditions import ATTRS, N_COND, describe, encode, parse
from .common import pick_device
from .model import GPT, GPTConfig
from .ordering import unflatten
from .render import save_grid

SOLID = [ID[b] for b in ("bedrock", "stone", "dirt", "grass", "sand", "gravel",
                         "coal_ore", "iron_ore")]


def physics_report(vols):
    """Simple automatic checks for 'believable ground'.

    floating: solid ground blocks with air directly underneath (should be ~0).
    buried grass: grass with a solid block on top (grass only grows in the open).
    upside-down: dirt or grass sitting directly under stone.
    These aren't perfect, but they turn "looks right" into numbers you can compare.
    """
    v = np.asarray(vols)
    below, above = v[:, :, :-1, :], v[:, :, 1:, :]
    solid_above = np.isin(above, SOLID)
    floating = (solid_above & (below == ID["air"])).sum() / max(1, solid_above.sum())
    grass = below == ID["grass"]
    buried = (grass & solid_above).sum() / max(1, grass.sum())
    soil = np.isin(below, [ID["dirt"], ID["grass"]])
    upside = (soil & (above == ID["stone"])).sum() / max(1, soil.sum())
    return {"floating": floating, "buried_grass": buried, "upside_down": upside}


def building_report(vols):
    """Checks for 'believable building'.

    unsupported: solid blocks not connected to the ground through other blocks
    (they would be hanging in mid-air). Real buildings: ~0.
    stairs_on_top: share of stair blocks with open air above them. Roof stairs
    should almost always be open to the sky (or to the next roof row).
    """
    from .castlegen import _supported
    unsup = solid_total = stairs = stairs_open = 0
    st = [ID["wood_stairs"], ID["stone_stairs"]]
    for v in np.asarray(vols):
        solid = ~np.isin(v, [ID["air"], ID["water"]])
        unsup += (solid & ~_supported(solid)).sum()
        solid_total += solid.sum()
        s = np.isin(v[:, :-1, :], st)
        stairs += s.sum()
        stairs_open += (s & (v[:, 1:, :] == ID["air"])).sum()
    return {"unsupported": unsup / max(1, solid_total),
            "stairs_on_top": stairs_open / max(1, stairs)}


# Minecraft directions: +x east, -x west, +z south, -z north.
DIRS = [(1, 0, "east"), (-1, 0, "west"), (0, 1, "south"), (0, -1, "north")]


def block_state(vol, x, y, z):
    """Our tokens have no orientation, so guess it back for Minecraft.

    Stairs: a roof rises toward its ridge, so the tall back of each stair should
    face the side where the roof continues one block higher (or, failing that,
    where there's a wall behind it). Doors: the bottom door block becomes the
    lower half, a door block above another door becomes the upper half.
    """
    tok = BLOCKS[vol[x, y, z]]
    name = MINECRAFT_NAMES[tok]
    s = vol.shape[0]

    def solid(a, b, c):
        return 0 <= a < s and 0 <= b < s and 0 <= c < s and vol[a, b, c] != ID["air"]

    if tok.endswith("_stairs"):
        best = max(DIRS, key=lambda d: 2 * solid(x + d[0], y + 1, z + d[1])
                   + solid(x + d[0], y, z + d[1]) - solid(x - d[0], y + 1, z - d[1]))
        return f"{name}[facing={best[2]}]"
    if tok == "door":
        lower = not (y > 0 and vol[x, y - 1, z] == ID["door"])
        return f"{name}[half={'lower' if lower else 'upper'}]"
    return name


def obedience_report(vols, labels):
    """Did the model build what we asked for? We can't check everything, but we
    can measure a few things per request and see if they move the right way:
    blocks (a ruin should have fewer), rubble (gravel, only in damaged builds),
    estimated floors, how often the roof comes out flat, and "floating": the
    share of blocks hanging in mid-air, our number for "messy"."""
    from .buildings import estimate_labels, trim
    from .castlegen import _supported
    groups = {}
    for v, l in zip(vols, labels):
        groups.setdefault(describe(l), []).append(v)
    print(f"\n{'asked for':40s} {'blocks':>7s} {'rubble':>7s} {'floors':>7s} {'flat roof':>9s}"
          f" {'floating':>8s}")
    for ask, vs in groups.items():
        est = [estimate_labels(t) for t in (trim(v) for v in vs) if t is not None]
        blocks = np.mean([(v != ID["air"]).sum() for v in vs])
        rubble = np.mean([(v == ID["gravel"]).sum() for v in vs])
        floors = np.mean([e["floors_est"] for e in est]) if est else 0
        flat = np.mean([e["roof_shape"] == "flat" for e in est]) if est else 0
        solids = [~np.isin(v, [ID["air"], ID["water"]]) for v in vs]
        floating = sum((s & ~_supported(s)).sum() for s in solids) / max(1, sum(s.sum() for s in solids))
        print(f"{ask[:40]:40s} {blocks:7.0f} {rubble:7.1f} {floors:7.1f} {flat:9.0%} {floating:8.1%}")


def write_datapack(vols, folder):
    """Turn each volume into a Minecraft function: a list of /setblock commands.

    In game: put the folder in <world>/datapacks/, run /reload, then stand
    somewhere open and run  /function voxelgpt:sample_0
    The build appears just in front of you (+2 blocks on x).
    """
    fn_dir = os.path.join(folder, "data", "voxelgpt", "function")
    os.makedirs(fn_dir, exist_ok=True)
    # Older Minecraft (before 1.21) looks in "functions"; write both to be safe.
    old_dir = os.path.join(folder, "data", "voxelgpt", "functions")
    os.makedirs(old_dir, exist_ok=True)
    # Minecraft checks a pack's format number against the game version.
    # This range works on 1.21.9 and newer (including 26.x).
    meta = {"pack": {
        "description": "voxel-gpt samples",
        "min_format": 82,
        "max_format": 200,
    }}
    with open(os.path.join(folder, "pack.mcmeta"), "w") as f:
        json.dump(meta, f, indent=2)
    for i, vol in enumerate(vols):
        s = vol.shape[0]
        lines = [f"fill ~2 ~ ~ ~{s + 1} ~{s - 1} ~{s - 1} minecraft:air"]
        for x, y, z in zip(*np.nonzero(vol != ID["air"])):
            block = block_state(vol, x, y, z)
            lines.append(f"setblock ~{x + 2} ~{y} ~{z} {block}")
        for d in (fn_dir, old_dir):
            with open(os.path.join(d, f"sample_{i}.mcfunction"), "w") as f:
                f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="run folder, e.g. runs/layers_16")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ask", default="",
                    help='label model only: what to build, e.g. "type=tower style=stone damage=3"')
    ap.add_argument("--sweep", default=None, choices=list(ATTRS),
                    help="label model only: try every value of one attribute, --n samples each")
    ap.add_argument("--min_agree", type=float, default=0.8,
                    help="patch model: share of the sketch's solid tiles the blocks must fill")
    ap.add_argument("--retries", type=int, default=3,
                    help="patch model: redraw samples whose blocks ignore their sketch")
    ap.add_argument("--chunk", type=int, default=16,
                    help="patch model: how many to draw at once")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = args.device or pick_device()
    ckpt = torch.load(os.path.join(args.run, "ckpt.pt"), map_location=device)
    if ckpt.get("patch"):
        from .patchgpt import PatchConfig, PatchGPT
        model = PatchGPT(PatchConfig(**ckpt["cfg"])).to(device).eval()
    else:
        model = GPT(GPTConfig(**ckpt["cfg"])).to(device).eval()
    # The start token is the last id in the model's vocabulary. Read it from the
    # checkpoint: Milestone 1 models had 12 blocks (start = 12), newer ones have 32.
    bos = ckpt["cfg"]["vocab_size"] - 1
    model.load_state_dict(ckpt["model"])
    size, order = ckpt["size"], ckpt["order"]
    coarse = ckpt.get("coarse", False)
    n_sketch = n_sketch_tokens(size) if coarse else 0
    print(f"Loaded step {ckpt['step']} ({order}{' + sketch' if coarse else ''}, {size}^3). "
          f"Sampling {args.n} volumes...")

    # The prompt: BOS, then (for a label model) the 5 label tokens you asked for.
    cond = ckpt.get("cond", False)
    if (args.ask or args.sweep) and not cond:
        raise SystemExit("This model was trained without labels (train.py --cond).")
    asks = [parse(args.ask)] if cond else [{}]
    if args.sweep:
        asks = [dict(asks[0], **{args.sweep: v}) for v in ATTRS[args.sweep]]
    if args.sweep:   # skip values this (older) model has no token for
        asks = [a for a in asks if (encode(a) < bos).all()]
    prompts = []
    for a in asks:
        if cond and (encode(a) >= bos).any():
            raise SystemExit(f"This model is older than one of the labels in {a}; "
                             "retrain or --init_from it to use them.")
        p = [bos] + (list(encode(a)) if cond else [])
        prompts += [p] * args.n
    n_cond = N_COND if cond else 0
    start = torch.tensor(prompts, dtype=torch.long, device=device)
    seqs = []
    if ckpt.get("patch"):
        # Two-level model: it returns the sketch and the patches separately.
        from .patchgpt import from_patches
        n_sketch = model.cfg.n_sketch
        from .patchgpt import sketch_agreement
        retried = 0
        for i, chunk in enumerate(start.split(args.chunk)):
            sk, patches = model.generate(chunk, args.temperature, args.top_k)
            vol = from_patches(patches, size, order)
            # Guard against "drew a building, then left it out": if the blocks
            # follow less than --min_agree of the sketch, draw the blocks again for
            # the same sketch (up to --retries times). Real buildings always
            # match their sketch, so this only throws away broken samples.
            for _ in range(args.retries):
                bad = sketch_agreement(sk, vol, VOCAB_SIZE) < args.min_agree
                if not bad.any():
                    break
                retried += int(bad.sum())
                _, again = model.generate(chunk[bad], args.temperature, args.top_k, sketch=sk[bad])
                vol[bad] = from_patches(again, size, order)
            # Store volumes "flattened" in rows order so the code below can stay shared.
            seqs.append(torch.cat([chunk.cpu(), sk.cpu(), vol.reshape(len(chunk), -1).cpu()], 1))
            print(f"  {min((i + 1) * args.chunk, len(start))}/{len(start)} done", flush=True)
        order = "rows"
        print(f"  redrew {retried} sample(s) that ignored their sketch")
    else:
        for chunk in start.split(8):  # 8 at a time keeps memory small
            seqs.append(model.generate(chunk, 1 + n_cond + n_sketch + size ** 3,
                                       args.temperature, args.top_k).cpu())
    seqs = torch.cat(seqs).numpy()
    labels = seqs[:, 1:1 + n_cond]
    seqs = seqs[:, 1 + n_cond:]  # drop BOS and labels
    seqs = np.minimum(seqs, VOCAB_SIZE - 1)  # only block ids can be voxels
    sketches, seqs = seqs[:, :n_sketch], seqs[:, n_sketch:]
    vols = np.stack([unflatten(s, size, order) for s in seqs]).astype(np.uint8)

    tag = f"t{args.temperature}"
    if args.ask or args.sweep:
        slug = "_".join(args.ask.replace("=", "-").split())
        tag += (f"_{slug}" if slug else "") + (f"_sweep-{args.sweep}" if args.sweep else "")
    np.save(os.path.join(args.run, f"samples_{tag}.npy"), vols)

    data = ckpt.get("data", f"data/terrain_{size}.npz")
    real = np.load(data)["val"][: args.n]
    if cond:
        # Label each picture with what was asked for.
        pics = list(vols)
        titles = [describe(l) for l in labels]
    elif coarse:
        # Show each sketch the model drew right next to the cube it then built.
        pics, titles = [], []
        for i, (sk, vol) in enumerate(zip(sketches, vols)):
            pics += [sketch_to_volume(sk, size).astype(np.uint8), vol]
            titles += [f"sketch {i}", f"sample {i}"]
    else:
        pics = list(vols) + list(real)
        titles = [f"sample {i}" for i in range(len(vols))] + [f"real {i}" for i in range(len(real))]
    png = os.path.join(args.run, f"samples_{tag}.png")
    save_grid(pics, png, titles)

    write_datapack(vols, os.path.join(args.run, "minecraft"))

    print(f"\nSaved {png}\n")
    print(f"{'check':14s} {'samples':>8s} {'real':>8s}")
    report = building_report if "building" in data else physics_report
    rs, rr = report(vols), report(real)
    for k in rs:
        print(f"{k:14s} {rs[k]:8.2%} {rr[k]:8.2%}")
    n_empty = int(((vols != ID["air"]).reshape(len(vols), -1).sum(1) < 20).sum())
    print(f"{'empty (<20)':14s} {n_empty:5d} of {len(vols)}")
    if cond:
        obedience_report(vols, labels)


if __name__ == "__main__":
    main()
