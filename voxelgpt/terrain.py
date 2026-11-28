"""
A small Minecraft-style terrain generator.

Why this exists: the proposal's Milestone 1 data is chunks from Minecraft worlds.
Reading real worlds needs Minecraft Java installed, so to get the whole training
pipeline working today we generate look-alike terrain with the same rules Minecraft
uses: bedrock at the bottom, stone, a few layers of dirt, grass on top, sand and
water at sea level, ore specks underground, and trees that grow straight up.

The model never sees these rules. It has to discover them from examples, exactly
like a text model discovers grammar from sentences. Swapping in real Minecraft
chunks later changes only where the arrays come from, not the rest of the code.

Coordinates: arrays are indexed [x, y, z] with y pointing UP (Minecraft's convention).
"""

import numpy as np

from .blocks import ID


def smooth_noise(rng, size, scale):
    """2D 'value noise': random values on a coarse grid, smoothly interpolated.

    Adding a few of these at different scales gives rolling hills.
    """
    cells = size // scale + 2
    grid = rng.random((cells, cells))
    xs = np.arange(size) / scale
    x0 = xs.astype(int)
    t = xs - x0
    t = t * t * (3 - 2 * t)  # smoothstep, so hills have no sharp creases

    # Interpolate along x, then along z.
    a = grid[x0][:, x0]
    b = grid[x0 + 1][:, x0]
    c = grid[x0][:, x0 + 1]
    d = grid[x0 + 1][:, x0 + 1]
    tx = t[:, None]
    tz = t[None, :]
    top = a * (1 - tx) + b * tx
    bottom = c * (1 - tx) + d * tx
    return top * (1 - tz) + bottom * tz


def generate_world(rng, width=64, height=48, sea_level=None):
    """Generate one width x height x width block of terrain."""
    if sea_level is None:
        sea_level = int(height * rng.uniform(0.35, 0.5))

    # Height map: sum of noise at three scales ("octaves").
    hills = (
        smooth_noise(rng, width, 32) * 1.0
        + smooth_noise(rng, width, 16) * 0.5
        + smooth_noise(rng, width, 8) * 0.25
    ) / 1.75
    roughness = rng.uniform(0.3, 0.7)
    base = height * rng.uniform(0.45, 0.6)
    surface = (base + (hills - 0.5) * height * roughness).astype(int)
    surface = np.clip(surface, 3, height - 10)

    world = np.zeros((width, height, width), dtype=np.uint8)  # all air
    dirt_depth = rng.integers(2, 5)

    for x in range(width):
        for z in range(width):
            s = surface[x, z]
            world[x, 0, z] = ID["bedrock"]
            world[x, 1:s - dirt_depth, z] = ID["stone"]
            near_water = s <= sea_level + 1
            if near_water:
                world[x, s - dirt_depth:s + 1, z] = ID["sand"]
                if s < sea_level - 2 and rng.random() < 0.5:
                    world[x, s, z] = ID["gravel"]
            else:
                world[x, s - dirt_depth:s, z] = ID["dirt"]
                world[x, s, z] = ID["grass"]
            # Water fills everything below sea level that is still air.
            if s < sea_level:
                world[x, s + 1:sea_level + 1, z] = ID["water"]

    # Ore specks inside stone. Coal is common, iron is rarer and deeper.
    stone = world == ID["stone"]
    ys = np.arange(height)[None, :, None]
    coal = stone & (rng.random(world.shape) < 0.012)
    iron = stone & (rng.random(world.shape) < 0.008) & (ys < height * 0.4)
    world[coal] = ID["coal_ore"]
    world[iron] = ID["iron_ore"]

    # Trees: only on grass, a trunk going straight up, a blob of leaves on top.
    tree_density = rng.uniform(0.005, 0.03)
    for x in range(2, width - 2):
        for z in range(2, width - 2):
            s = surface[x, z]
            if world[x, s, z] != ID["grass"] or rng.random() > tree_density:
                continue
            trunk = rng.integers(4, 7)
            if s + trunk + 2 >= height:
                continue
            top = s + trunk
            # Leaves: a rough 5x5 blob for two layers, 3x3 for the top two.
            for dy, r in ((-1, 2), (0, 2), (1, 1), (2, 1)):
                y = top + dy
                for dx in range(-r, r + 1):
                    for dz in range(-r, r + 1):
                        corner = abs(dx) == r and abs(dz) == r
                        if corner and rng.random() < 0.6:
                            continue
                        if world[x + dx, y, z + dz] == ID["air"]:
                            world[x + dx, y, z + dz] = ID["leaves"]
            world[x, s + 1:top + 1, z] = ID["log"]
            world[x, s, z] = ID["dirt"]  # grass under a trunk turns to dirt

    return world, surface


def crop_volumes(world, surface, size, count, rng):
    """Cut size^3 cubes out of a world, centered vertically near the surface.

    A cube from deep underground is all stone, and one from the sky is all air.
    Neither teaches much, so we center each crop on the ground line.
    """
    width, height, _ = world.shape
    crops = []
    for _ in range(count):
        x = rng.integers(0, width - size + 1)
        z = rng.integers(0, width - size + 1)
        mid = int(surface[x:x + size, z:z + size].mean())
        y = mid - size // 2 + rng.integers(-size // 4, size // 4 + 1)
        y = int(np.clip(y, 0, height - size))
        crops.append(world[x:x + size, y:y + size, z:z + size].copy())
    return crops
