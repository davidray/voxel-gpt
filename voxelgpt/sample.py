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
from .coarse import n_sketch_tokens, sketch_to_volume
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
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = args.device or pick_device()
    ckpt = torch.load(os.path.join(args.run, "ckpt.pt"), map_location=device)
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

    start = torch.full((args.n, 1), bos, dtype=torch.long, device=device)
    seqs = model.generate(start, 1 + n_sketch + size ** 3, args.temperature, args.top_k)
    seqs = seqs[:, 1:].cpu().numpy()  # drop the BOS token
    seqs = np.minimum(seqs, bos - 1)  # BOS can't really appear, but be safe
    sketches, seqs = seqs[:, :n_sketch], seqs[:, n_sketch:]
    vols = np.stack([unflatten(s, size, order) for s in seqs]).astype(np.uint8)

    tag = f"t{args.temperature}"
    np.save(os.path.join(args.run, f"samples_{tag}.npy"), vols)

    data = ckpt.get("data", f"data/terrain_{size}.npz")
    real = np.load(data)["val"][: args.n]
    if coarse:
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


if __name__ == "__main__":
    main()
