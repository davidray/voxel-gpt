"""
Build the Milestone 2 dataset: medieval-ish buildings, each with labels.

    python -m voxelgpt.buildings --size 16

Three sources (see each file for its license note):
  craftassist  ~2,000 houses built by crowdworkers            craftassist.py
  vanilla      Minecraft's own village buildings, from your jar vanilla.py
  procedural   our generator, with exact labels and damage      castlegen.py

Steps, and why:
  1. Trim each building to its bounding box (drop empty space around it).
  2. Skip any that don't fit in size^3, and (curation) any made mostly of
     exotic blocks like gold or lapis. Cropping would teach the model that
     buildings are allowed to be cut off at the edge.
  3. Stand it on the floor (y=0), centered. Every building starts in the same
     place, so the model doesn't waste effort on "where in the cube is it?".
  4. Split train/val BY BUILDING, before augmenting. If a building's rotated copy
     landed in val while the original was in train, val loss would be a test the
     model has already seen the answers to.
  5. Augment: 4 rotations x mirror = 8 copies. A house turned 90 degrees is
     still a house, so this is free extra data (like flipping photos for an
     image model).
  6. Write labels for every volume. Milestone 3 will condition on these.

Output:
  data/buildings_16.npz      train / val volumes (same format as terrain_16.npz)
                             plus meta_train / meta_val (one JSON string each)
  data/buildings_16.jsonl    one line of labels per ORIGINAL building
"""

import argparse
import collections
import hashlib
import json
import os

import numpy as np

from .blocks import BLOCKS, ID
from .coarse import sketch


def trim(vol):
    solid = vol != ID["air"]
    if not solid.any():
        return None
    idx = [np.nonzero(solid.any(axis=tuple(a for a in range(3) if a != ax)))[0]
           for ax in range(3)]
    return vol[idx[0].min():idx[0].max() + 1,
               idx[1].min():idx[1].max() + 1,
               idx[2].min():idx[2].max() + 1]


def place(vol, size):
    """Put a trimmed building on the floor of an empty size^3 cube, centered."""
    out = np.zeros((size, size, size), np.uint8)
    sx, sy, sz = vol.shape
    x0, z0 = (size - sx) // 2, (size - sz) // 2
    out[x0:x0 + sx, :sy, z0:z0 + sz] = vol
    return out


def augment(vol):
    """8 copies: rotate around the vertical (y) axis, with and without a mirror.
    Rotation must use the x and z axes (0 and 2); y stays up."""
    out = []
    for m in (vol, vol[::-1]):
        for k in range(4):
            out.append(np.ascontiguousarray(np.rot90(m, k, axes=(0, 2))))
    return out


SOLID_EXCLUDE = {ID["air"], ID["plant"], ID["light"], ID["water"], ID["leaves"]}


def estimate_labels(vol):
    """Guess {floors, roof material, roof shape, size} from the blocks alone.
    These are rough! Procedural buildings keep their exact labels instead."""
    solid = ~np.isin(vol, list(SOLID_EXCLUDE))
    sx, sy, sz = vol.shape
    cols = solid.any(axis=1)                       # footprint, seen from above
    if not cols.any():                             # only plants/leaves/lights: no walls at all
        return {"floors_est": 1, "roof_material": "air", "roof_shape": "flat",
                "dims": [int(sx), int(sy), int(sz)]}
    area = max(1, cols.sum())
    # A "full layer" covers most of the footprint: a floor, a ceiling or a flat roof.
    cover = [(solid[:, y, :] & cols).sum() / area for y in range(sy)]
    full, last = [], -9
    for y, c in enumerate(cover):
        if c >= 0.6 and y - last >= 3:
            full.append(y)
            last = y
    floors = max(1, len(full) - 1) if len(full) >= 2 else 1
    # Roof = the topmost solid block of every column.
    tops, top_tok = [], []
    for x, z in zip(*np.nonzero(cols)):
        y = np.nonzero(solid[x, :, z])[0].max()
        tops.append(y)
        top_tok.append(vol[x, y, z])
    tops = np.array(tops)
    roof_tok = BLOCKS[np.bincount(top_tok, minlength=len(BLOCKS)).argmax()]
    shape = "flat" if np.ptp(tops) <= 1 or np.std(tops) < 0.8 else "pitched"
    return {"floors_est": int(floors), "roof_material": roof_tok, "roof_shape": shape,
            "dims": [int(sx), int(sy), int(sz)]}


def _grow(solid, reach):
    """Flood-fill from `reach` through solid blocks that touch by a face or an
    edge (a stair roof climbs diagonally, so edges must count)."""
    p = np.pad(solid, 1)
    while True:
        r = np.pad(reach, 1)
        grown = np.zeros_like(r)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if abs(dx) + abs(dy) + abs(dz) in (1, 2):
                        grown |= np.roll(r, (dx, dy, dz), axis=(0, 1, 2))
        grown = (grown & p)[1:-1, 1:-1, 1:-1] | reach
        if (grown == reach).all():
            return reach
        reach = grown


def keep_main_piece(vol):
    """Keep only the biggest connected piece of a build; drop everything else.

    Player builds often carry debris: a stray wool block hanging in the air, a
    torch left on the ground, a test platform off to the side. About 1 in 4
    CraftAssist houses has some. One label ("player") covers all of them, so
    the model learns "player style = scatter random blocks around". A building
    is one connected thing, so we keep the biggest piece. (Asking "is it
    connected to the ground?" instead would throw away whole houses that sit
    one block above a stray torch.) Returns (cleaned volume, share removed)."""
    solid = ~np.isin(vol, [ID["air"], ID["water"]])
    total = solid.sum()
    if not total:
        return vol, 0.0
    left, best = solid.copy(), None
    while left.any():
        seed = np.zeros_like(left)
        seed[np.unravel_index(np.argmax(left), left.shape)] = True
        piece = _grow(left, seed)
        if best is None or piece.sum() > best.sum():
            best = piece
        if best.sum() * 2 > total:   # can't be beaten any more
            break
        left &= ~piece
    out = vol.copy()
    out[solid & ~best] = ID["air"]
    return out, 1 - best.sum() / total


# Material families for splitting "player" builds. Doors, lights, furniture and
# other details don't say what a house is built from, so they don't vote.
# Glass and ground blocks don't vote either, but they do count toward the
# total, so a mostly-glass or mostly-dirt build ends up "player_mixed".
FAMILIES = {
    "player_wood": ["planks", "log", "wood_stairs", "wood_slab"],
    "player_stone": ["stone", "cobblestone", "stone_bricks", "stone_stairs", "stone_slab",
                     "gravel", "bedrock", "coal_ore", "iron_ore"],
    "player_brick": ["bricks"],
    "player_sand": ["sandstone", "sand"],
    "player_color": ["wool", "other", "snow"],   # wool, concrete, terracotta, quartz...
}


def player_substyle(vol, majority=0.5):
    """Which sub-style is this player build? The material family that makes up
    at least half of its structural blocks, else "player_mixed".

    Why: 1,800 houses under one "player" label range from log cabins to white
    concrete villas. Asked for "player", the model has to draw something that
    fits all of them at once, which comes out as a blurry average. Splitting
    the label gives each group its own, much narrower, target."""
    counts = np.bincount(vol.ravel(), minlength=len(BLOCKS))
    votes = {k: counts[[ID[b] for b in v]].sum() for k, v in FAMILIES.items()}
    total = sum(votes.values()) + counts[[ID["dirt"], ID["grass"], ID["leaves"], ID["glass"]]].sum()
    best = max(votes, key=votes.get)
    return best if total and votes[best] >= majority * total else "player_mixed"


def gather(sources, size, n_procedural, seed, jar=None, extra_styles=False, clean=True,
           split_player=False):
    rng = np.random.default_rng(seed)
    items, skipped = [], collections.Counter()
    for src in sources:
        if src == "craftassist":
            from .craftassist import load
            it = load()
        elif src == "vanilla":
            from .vanilla import load
            it = load(jar)
        elif src == "procedural":
            from .castlegen import generate
            it = ((v, dict(p, source="procedural", id=f"procedural/{i}",
                           license="original, generated by castlegen.py"))
                  for i, (v, p) in enumerate(generate(n_procedural, size, rng, extra_styles)))
        else:
            raise ValueError(src)
        n0 = len(items)
        for vol, lab in it:
            t = trim(vol)
            if t is not None and clean and src != "procedural":
                t, gone = keep_main_piece(t)
                if gone > 0.25:   # a pile of pieces, not one building
                    skipped[f"{src}: scattered pieces"] += 1
                    continue
                if gone > 0:
                    skipped[f"{src}: cleaned (kept, debris removed)"] += 1
                t = trim(t)
            if t is None:
                skipped[f"{src}: empty"] += 1
                continue
            if max(t.shape) > size:
                skipped[f"{src}: bigger than {size}"] += 1
                continue
            n_solid = (t != ID["air"]).sum()
            if n_solid < 20:
                skipped[f"{src}: under 20 blocks"] += 1
                continue
            # Curation: player builds made mostly of gold, lapis, obsidian, purpur...
            # (all "other" in our vocabulary) aren't the medieval look we want.
            if (t == ID["other"]).sum() > 0.2 * n_solid:
                skipped[f"{src}: exotic materials"] += 1
                continue
            placed = place(t, size)
            # A build so sparse that its 4x4x4 sketch is all air (a few posts and
            # fences) teaches "draw a building, then leave it out". Those caused
            # some of the empty samples, so skip them.
            if not sketch(placed).any():
                skipped[f"{src}: too sparse to sketch"] += 1
                continue
            lab = dict(lab)
            lab.update(estimate_labels(t))
            if split_player and lab.get("style") == "player":
                lab["style"], lab["style_parent"] = player_substyle(t), "player"
            items.append((placed, lab))
        print(f"  {src:12s} kept {len(items) - n0}")
    return items, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=16)
    ap.add_argument("--sources", default="craftassist,vanilla,procedural")
    ap.add_argument("--procedural", type=int, default=2000,
                    help="how many generated buildings to add. 2000 gives the rare labels "
                         "(towers, village styles) a few hundred examples each")
    ap.add_argument("--repeat_vanilla", type=int, default=3,
                    help="show each Minecraft village building this many times in training "
                         "(there are only ~30 per style). Repeats are exact copies, so too "
                         "many teaches the model to memorize them")
    ap.add_argument("--extra_styles", action="store_true",
                    help="add generated look-alikes of the outpost and trail_ruins styles "
                         "(the game has 1 and ~30 real ones)")
    ap.add_argument("--split_player", action="store_true",
                    help="label player builds by main material (player_wood, player_stone...) "
                         "instead of one 'player' style")
    ap.add_argument("--keep_debris", action="store_true",
                    help="don't remove stray pieces from real builds (datasets v1-v3)")
    ap.add_argument("--jar", default=None, help="Minecraft jar (found automatically)")
    ap.add_argument("--val_frac", type=float, default=0.08)
    ap.add_argument("--no_augment", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    print("Gathering buildings...")
    items, skipped = gather(args.sources.split(","), args.size, args.procedural,
                            args.seed, args.jar, args.extra_styles, not args.keep_debris,
                            args.split_player)

    # Exact duplicates (the same build uploaded twice) would leak across the split.
    seen, uniq = set(), []
    for vol, lab in items:
        h = hashlib.md5(vol.tobytes()).hexdigest()
        if h in seen:
            skipped["duplicate"] += 1
            continue
        seen.add(h)
        uniq.append((vol, lab))

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(uniq))
    n_val = max(1, int(len(uniq) * args.val_frac))
    splits = {"val": [uniq[i] for i in order[:n_val]],
              "train": [uniq[i] for i in order[n_val:]]}

    os.makedirs(args.out, exist_ok=True)
    arrays = {}
    for name, rows in splits.items():
        vols, metas = [], []
        for vol, lab in rows:
            copies = [vol] if args.no_augment else augment(vol)
            if name == "train" and lab["source"] == "vanilla":
                copies = copies * args.repeat_vanilla
            for k, c in enumerate(copies):
                vols.append(c)
                metas.append(json.dumps(dict(lab, aug=k)))
        perm = rng.permutation(len(vols))
        arrays[name] = np.stack(vols)[perm]
        arrays[f"meta_{name}"] = np.array(metas)[perm]
    path = os.path.join(args.out, f"buildings_{args.size}.npz")
    np.savez_compressed(path, **arrays)
    with open(os.path.join(args.out, f"buildings_{args.size}.jsonl"), "w") as f:
        for name, rows in splits.items():
            for _, lab in rows:
                f.write(json.dumps(dict(lab, split=name)) + "\n")

    train = arrays["train"]
    print(f"\nSaved {path}: {len(train)} train volumes, {len(arrays['val'])} val volumes "
          f"({len(uniq)} distinct buildings x {1 if args.no_augment else 8} orientations)")
    print("Skipped:", dict(skipped) or "nothing")
    by_src = collections.Counter(l["source"] for _, l in uniq)
    print("Buildings per source:", dict(by_src))
    by_style = collections.Counter(f'{l["style"]} ({l["source"]})' for _, l in uniq)
    print("Buildings per style:", dict(sorted(by_style.items())))
    print(f"That's {train.size:,} training tokens.\n\nBlock frequencies:")
    counts = np.bincount(train.reshape(-1), minlength=len(BLOCKS)) / train.size
    for name, frac in sorted(zip(BLOCKS, counts), key=lambda t: -t[1])[:16]:
        print(f"  {name:13s} {frac:6.1%}  {'#' * int(frac * 60)}")


if __name__ == "__main__":
    main()
