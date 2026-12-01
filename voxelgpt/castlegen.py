"""
A procedural medieval building generator, like terrain.py but for buildings.

Why write our own when real builds exist?
  * Perfect labels. Every building comes with exactly the attributes Milestone 3
    will condition on: {type, style, floors, roof, damage}. Real data only gives
    us guesses for these.
  * Damage on demand. Nobody uploads "a cottage after a dragon attack", but our
    end goal is dragons destroying villages. Here damage is just a parameter.
  * No license questions, and unlimited quantity.
The catch: a model trained only on this learns OUR rules, which are simpler
than what human builders do. So it's a supplement to real builds, not a
replacement. (The same tradeoff as synthetic text data for LLMs.)

    python -m voxelgpt.castlegen --n 8 --out castles.png    # look at some
"""

import numpy as np

from .blocks import ID

A = ID["air"]
TYPES = ["cottage", "house", "tower", "wall"]
STYLES = ["timber", "stone", "brick", "sandstone",
          # Imitations of Minecraft's village styles. Only ~30 real examples of each
          # exist, too few for the model to learn the label (Milestone 3 result).
          "plains", "taiga", "snowy", "desert", "savanna"]
ROOFS = ["gable", "hip", "flat"]
FLOOR_H = 4  # 3 blocks of headroom + 1 block of floor
TOWER_FLOOR_H = 3  # towers are cramped: 2 blocks of headroom, so they can be taller

# style -> (wall, frame, roof stairs, roof slab, floor)
MATERIALS = {
    "timber": (["planks", "wool"], "log", "wood_stairs", "wood_slab", "planks"),
    "stone": (["cobblestone", "stone_bricks"], "stone_bricks", "stone_stairs", "stone_slab", "planks"),
    "brick": (["bricks"], "log", "stone_stairs", "stone_slab", "planks"),
    "sandstone": (["sandstone"], "sandstone", "wood_stairs", "wood_slab", "sandstone"),
    # Village look-alikes, built from what the real village pieces are made of:
    "plains": (["planks"], "log", "wood_stairs", "wood_slab", "planks"),        # oak + cobble
    "taiga": (["log"], "log", "wood_stairs", "wood_slab", "planks"),            # log cabins
    "snowy": (["snow"], "log", "wood_stairs", "wood_slab", "planks"),           # snow-block walls
    "desert": (["sandstone"], "wool", "stone_stairs", "stone_slab", "sandstone"),  # terracotta trim
    "savanna": (["planks", "wool"], "log", "wood_stairs", "wood_slab", "planks"),  # acacia + clay
}
FOUNDATION = {"desert": "sandstone", "savanna": "wool", "snowy": "stone_bricks"}
VILLAGE = ["plains", "taiga", "snowy", "desert", "savanna"]

# Look-alikes of the two rarest real styles. The game has only ONE pillager
# outpost watchtower (plus an overgrown copy) and ~30 buried trail-ruin rooms,
# so the model saw "outpost" and "trail_ruins" almost never, and only ever as
# a tower / a ruined workshop. A few hundred generated examples teach the label
# in every combination (an outpost house, a trail_ruins tower with damage 0...),
# exactly as the village look-alikes did for plains/taiga/... in v2.
# Off by default so that older datasets can be rebuilt with the same random draws.
EXTRA = ["outpost", "trail_ruins"]
MATERIALS.update({
    # Dark-oak watchtower: plank walls on a cobblestone base, log posts every
    # 2 blocks, fence-filled windows, big overhanging wooden roof.
    "outpost": (["planks"], "log", "wood_stairs", "wood_slab", "planks"),
    # Mud bricks and bricks with bands of coloured terracotta; flat, broken tops.
    "trail_ruins": (["bricks"], "wool", "stone_stairs", "stone_slab", "bricks"),
})
FOUNDATION.update({"outpost": "cobblestone", "trail_ruins": "bricks"})


def pick_params(rng, size=16, extra=False):
    """Random labels. In a 32^3 cube there's room for more storeys: houses get
    2-3 floors, towers 4-8, walls 1-2. (At 16^3 the random draws are exactly as
    before, so the old dataset can be rebuilt unchanged.)"""
    big = size >= 32
    t = rng.choice(TYPES, p=[0.3, 0.3, 0.3, 0.1])
    # Half the generic styles, half village styles.
    style = rng.choice(STYLES, p=[0.2, 0.15, 0.08, 0.07] + [0.1] * 5)
    if t == "cottage":
        floors, roof = 1, rng.choice(["gable", "hip"])
    elif t == "house":
        floors = int(rng.integers(2, 4)) if big else 2
        roof = rng.choice(["gable", "hip"])
    elif t == "tower":
        floors = int(rng.integers(4, 9) if big else rng.integers(3, 5))
        roof = rng.choice(["hip", "flat"])
        if style in VILLAGE:
            style = rng.choice(["stone", "stone", "brick", style])  # towers are mostly masonry
    else:
        floors, roof = (int(rng.integers(1, 3)) if big else 1), "flat"
        style = rng.choice(["stone", "brick"])  # town walls are masonry
    if style in ("sandstone", "desert") and rng.random() < 0.7:
        roof = "flat"  # desert houses mostly have flat roofs
    damage = int(rng.choice(4, p=[0.4, 0.2, 0.2, 0.2]))
    # Only draws extra random numbers when asked, so extra=False reproduces the
    # old datasets exactly.
    if extra and t != "wall" and rng.random() < 0.2:
        style = str(rng.choice(EXTRA))
        if style == "outpost":
            roof = rng.choice(["hip", "gable"])  # the real one has a wide pitched roof
        else:
            roof = "flat"                        # ruins have lost their roofs
            damage = int(rng.choice(4, p=[0.15, 0.15, 0.3, 0.4]))
    return {"type": str(t), "style": str(style), "floors": floors, "roof": str(roof),
            "damage": damage}


def footprint(t, rng, size=16):
    """Width and depth in blocks. Blocks keep their real Minecraft size (a door
    is always 2 high), so a bigger cube means bigger buildings, not zoomed ones."""
    if size >= 32:
        if t == "cottage":
            return int(rng.integers(6, 13)), int(rng.integers(5, 10))
        if t == "house":
            return int(rng.integers(9, 19)), int(rng.integers(7, 13))
        if t == "tower":
            s = int(rng.integers(5, 10))
            return s, s
        return int(rng.integers(14, 29)), 3
    if t == "cottage":
        return int(rng.integers(5, 10)), int(rng.integers(5, 8))
    if t == "house":
        return int(rng.integers(7, 12)), int(rng.integers(6, 9))
    if t == "tower":
        s = int(rng.integers(4, 7))  # narrow, so a tower reads as tall
        return s, s
    return int(rng.integers(9, 15)), 3  # wall segment


def roof_height(roof, w, d):
    if roof == "flat":
        return 1
    if roof == "gable":
        return (d + 2 + 1) // 2  # slopes along the short side, with 1 overhang each side
    return (min(w, d) + 2 + 1) // 2


def build(params, size, rng):
    """Returns a [size, size, size] volume (x, y, z; y up) and the final params
    (floors may be lowered so the building fits)."""
    p = dict(params)
    t = p["type"]
    w, d = footprint(t, rng, size)
    w, d = min(w, size - 2), min(d, size - 2)
    fh = TOWER_FLOOR_H if t == "tower" else FLOOR_H
    while 1 + p["floors"] * fh + roof_height(p["roof"], w, d) > size and p["floors"] > 1:
        p["floors"] -= 1
    if 1 + p["floors"] * fh + roof_height(p["roof"], w, d) > size:
        p["roof"] = "flat"

    walls, frame, stairs, slab, floor = MATERIALS[p["style"]]
    wall = ID[str(rng.choice(walls))]
    frame, stairs, slab, floor = ID[frame], ID[stairs], ID[slab], ID[floor]
    v = np.zeros((size, size, size), np.uint8)
    x0, z0 = (size - w) // 2, (size - d) // 2   # center the footprint
    x1, z1 = x0 + w - 1, z0 + d - 1
    top = p["floors"] * fh                  # y of the ceiling

    # Foundation, then hollow walls, floors and ceiling.
    v[x0:x1 + 1, 0, z0:z1 + 1] = ID[FOUNDATION.get(p["style"], "cobblestone")]
    v[x0:x1 + 1, 1:top + 1, z0:z1 + 1] = wall
    v[x0 + 1:x1, 1:top, z0 + 1:z1] = A
    for k in range(1, p["floors"] + 1):
        y = k * fh
        v[x0 + 1:x1, y, z0 + 1:z1] = floor
        if p["style"] == "timber" or t == "tower":
            v[x0:x1 + 1, y, z0:z1 + 1] = np.where(
                v[x0:x1 + 1, y, z0:z1 + 1] == wall, frame, v[x0:x1 + 1, y, z0:z1 + 1])
    # Corner posts and (timber) wall posts every few blocks.
    step = {"timber": 3, "outpost": 2}.get(p["style"], 99)
    for x in range(x0, x1 + 1):
        for z in (z0, z1):
            if x in (x0, x1) or (x - x0) % step == 0:
                v[x, 1:top + 1, z] = frame
    for z in range(z0, z1 + 1):
        for x in (x0, x1):
            if z in (z0, z1) or (z - z0) % step == 0:
                v[x, 1:top + 1, z] = frame

    if p["style"] == "outpost":   # cobblestone lower storey, like the real watchtower
        base = v[x0:x1 + 1, 1:3, z0:z1 + 1]
        base[base == wall] = ID["cobblestone"]
    if p["style"] == "trail_ruins":  # terracotta bands every third row
        for y in range(3, top + 1, 3):
            layer = v[x0:x1 + 1, y, z0:z1 + 1]
            layer[layer == wall] = ID["wool"]
    window = {"outpost": ID["fence"], "trail_ruins": A}.get(p["style"], ID["glass"])

    # Windows: glass on every floor, between posts. Towers get narrow slits.
    for k in range(p["floors"] if t != "wall" else 0):
        yb = k * fh + 2
        tall = t != "tower" and rng.random() < 0.4
        every = 4 if t == "tower" else 2
        for x in range(x0 + 2, x1 - 1, every):
            for z in (z0, z1):
                if v[x, yb, z] == wall:
                    v[x, yb:yb + 1 + tall, z] = window
        for z in range(z0 + 2, z1 - 1, every):
            for x in (x0, x1):
                if v[x, yb, z] == wall:
                    v[x, yb:yb + 1 + tall, z] = window

    # Door in the middle of the front wall (walls don't need one).
    if t != "wall":
        xd = (x0 + x1) // 2
        v[xd, 1:3, z0] = ID["door"]
        if z0 > 0:
            v[xd, 0, z0 - 1] = ID["stone_slab"]  # a step

    # A little life inside: lights, furniture, and a ladder between floors.
    for k in range(p["floors"]):
        y = k * fh + 1
        if w > 2 and d > 2:
            for _ in range(int(rng.integers(0, 3))):
                v[int(rng.integers(x0 + 1, x1)), y, z1 - 1] = ID["furniture"]
            if rng.random() < 0.7:
                v[x0 + 1, y + 1, int(rng.integers(z0 + 1, z1))] = ID["light"]
        if p["floors"] > 1 and w > 2 and d > 2:
            v[x1 - 1, y:y + fh, z1 - 1] = ID["ladder"]

    # Roof.
    if p["roof"] == "flat":
        if t == "tower" and top + 1 < size:
            # Corbelled parapet: the top ring sticks out one block all round.
            xa, xb = max(x0 - 1, 0), min(x1 + 1, size - 1)
            za, zb = max(z0 - 1, 0), min(z1 + 1, size - 1)
            ring = np.zeros((size, size), bool)
            ring[xa:xb + 1, za:zb + 1] = True
            ring[x0:x1 + 1, z0:z1 + 1] = False
            v[:, top, :][ring] = frame
            x0, x1, z0, z1 = xa, xb, za, zb  # battlements go on the wider ring
        if p["style"] == "trail_ruins":
            pass                                            # no battlements on a ruin
        elif t in ("tower", "wall") or rng.random() < 0.5:   # battlements
            for x in range(x0, x1 + 1):
                for z in range(z0, z1 + 1):
                    edge = x in (x0, x1) or z in (z0, z1)
                    if edge and (x + z) % 2 == 0 and top + 1 < size:
                        v[x, top + 1, z] = wall if t != "wall" else frame
    else:
        _pitched(v, p["roof"], x0 - 1, x1 + 1, z0 - 1, z1 + 1, top + 1, stairs, slab, wall)
        if t == "cottage" and rng.random() < 0.5:           # chimney
            cx, cz = x1 - 1, z0 + 1
            h = min(size - 1, top + roof_height(p["roof"], w, d) + 1)
            v[cx, top + 1:h + 1, cz] = ID["bricks"] if p["style"] != "brick" else ID["cobblestone"]

    v = damage(v, p["damage"], rng)
    return v, p


def _pitched(v, roof, xa, xb, za, zb, y, stairs, slab, gable_fill):
    """Rings of stairs that shrink as they go up. A gable roof shrinks only along
    z (two sloped sides, flat triangular ends); a hip roof shrinks on all four sides."""
    size = v.shape[0]
    xa, za = max(xa, 0), max(za, 0)
    xb, zb = min(xb, size - 1), min(zb, size - 1)
    i = 0
    while za + i <= zb - i and y + i < size:
        ya = y + i
        lx, hx = (xa + i, xb - i) if roof == "hip" else (xa, xb)
        lz, hz = za + i, zb - i
        if lx > hx:
            break
        if lz == hz or (roof == "hip" and lx == hx):
            v[lx:hx + 1, ya, lz:hz + 1] = slab                     # ridge
            break
        v[lx:hx + 1, ya, lz] = stairs
        v[lx:hx + 1, ya, hz] = stairs
        if roof == "hip":
            v[lx, ya, lz:hz + 1] = stairs
            v[hx, ya, lz:hz + 1] = stairs
        elif lz + 1 <= hz - 1:                                     # gable ends
            v[xa + 1, ya, lz + 1:hz] = gable_fill
            v[xb - 1, ya, lz + 1:hz] = gable_fill
        i += 1


def _supported(solid):
    """Which solid blocks connect to the ground (y=0) through other solid blocks?
    Anything else would be floating in mid-air after the damage, so it falls.
    Blocks that touch only along an edge count as connected, because a stair
    roof is built exactly like that: each row sits diagonally above the last."""
    reach = np.zeros_like(solid)
    reach[:, 0, :] = solid[:, 0, :]
    p = np.pad(solid, 1)
    while True:
        r = np.pad(reach, 1)
        grown = np.zeros_like(r)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if abs(dx) + abs(dy) + abs(dz) in (1, 2):  # faces and edges
                        grown |= np.roll(r, (dx, dy, dz), axis=(0, 1, 2))
        grown = (grown & p)[1:-1, 1:-1, 1:-1] | reach
        if (grown == reach).all():
            return reach
        reach = grown


def damage(v, level, rng):
    """0 intact, 1 a few holes and broken windows, 2 big bites taken out of the
    top, 3 a ruin. Removed blocks partly fall straight down as rubble."""
    if level == 0:
        return v
    v = v.copy()
    size = v.shape[0]
    solid = v != A
    if not solid.any():
        return v
    ys = np.nonzero(solid.any(axis=(0, 2)))[0]
    h = ys.max() + 1
    xs, zs = np.nonzero(solid.any(axis=1))
    removed = np.zeros_like(solid)
    g = np.indices(v.shape)
    # Taller buildings take more bites, so damage looks the same at any size.
    n_bites = round({1: 3, 2: 4, 3: 6}[level] * max(1.0, h / 12))
    radius = {1: (1.0, 1.8), 2: (2.0, 3.5), 3: (2.5, 4.5)}[level]
    for _ in range(n_bites):
        c = (rng.integers(xs.min(), xs.max() + 1),
             rng.integers(h // 2 if level < 3 else 1, h + 1),
             rng.integers(zs.min(), zs.max() + 1))
        r = rng.uniform(*radius)
        removed |= ((g[0] - c[0]) ** 2 + (g[1] - c[1]) ** 2 + (g[2] - c[2]) ** 2) <= r * r
    if level >= 1:
        removed |= (v == ID["glass"]) & (rng.random(v.shape) < 0.3 * level)
    if level == 3:  # ragged cut-off: everything above a noisy height is gone
        cut = rng.integers(max(2, h // 4), max(3, h // 2 + 1), size=(size, size))
        removed |= g[1] > cut[:, None, :]
    removed[:, 0, :] = False  # keep the foundation
    removed &= solid
    gone = v.copy()
    v[removed] = A
    # Unsupported blocks fall too.
    floating = (v != A) & ~_supported(v != A)
    gone_mask = removed | floating
    v[floating] = A
    # Rubble: some fallen blocks land on whatever is below them.
    for x, y, z in zip(*np.nonzero(gone_mask)):
        if rng.random() > 0.35:
            continue
        yy = y
        while yy > 0 and v[x, yy - 1, z] == A:
            yy -= 1
        if yy < size:
            src = gone[x, y, z]
            v[x, yy, z] = src if src in (ID["planks"], ID["cobblestone"], ID["log"]) \
                else (ID["gravel"] if rng.random() < 0.5 else ID["cobblestone"])
    return v


def generate(n, size, rng, extra=False):
    """Yields (volume, labels) pairs. extra=True adds the outpost and trail_ruins
    look-alikes (about 1 in 5 non-wall buildings)."""
    for _ in range(n):
        vol, p = build(pick_params(rng, size, extra), size, rng)
        yield vol, p


if __name__ == "__main__":
    import argparse

    from .render import save_grid

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="castles.png")
    ap.add_argument("--extra", action="store_true", help="include outpost/trail_ruins look-alikes")
    ap.add_argument("--style", default=None, help="only show this style")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    if args.style:
        items = [it for it in generate(args.n * 40, args.size, rng, args.extra)
                 if it[1]["style"] == args.style][:args.n]
    else:
        items = list(generate(args.n, args.size, rng, args.extra))
    titles = [f"{p['style']} {p['type']}, {p['floors']}F, {p['roof']}, dmg {p['damage']}"
              for _, p in items]
    save_grid([v for v, _ in items], args.out, titles)
    print(f"Saved {args.out}")
