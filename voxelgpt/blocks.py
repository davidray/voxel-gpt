"""
The block vocabulary: our version of a tokenizer's word list.

A text LLM has a vocabulary of ~50,000 word pieces, and every piece gets an
integer id. Here every *block type* gets an integer id, and one voxel = one token.

Minecraft has ~1,000 block types (and many more "states", like which way a
stair faces). We merge them into a small set, which keeps the model small and
the loss easy to read.

Milestone 1 (terrain) used ids 0-11. Milestone 2 (buildings) APPENDS ids 12-31
for building materials. Appending, instead of reordering, means every old id
keeps its meaning: old terrain data and old checkpoints still work, and a
terrain model and a building model speak the same "language". Text LLMs do the
same when they add new special tokens to an existing tokenizer.

What we throw away: orientation (which way a stair or door faces), wood type
(oak vs spruce planks), and color (red vs white wool). sample.py guesses stair
and door orientation back when exporting to Minecraft. See blockmap.py for how
real Minecraft blocks are sorted into these 32 bins.
"""

# Order matters: the position in this list IS the token id.
BLOCKS = [
    "air",       # 0  - empty space. Usually the most common token by far.
    "bedrock",   # 1
    "stone",     # 2
    "dirt",      # 3
    "grass",     # 4  - grass_block: dirt with a green top
    "sand",      # 5
    "gravel",    # 6
    "water",     # 7
    "log",       # 8  - tree trunk (oak_log)
    "leaves",    # 9
    "coal_ore",  # 10
    "iron_ore",  # 11
    # --- building vocabulary (Milestone 2) ---
    "cobblestone",   # 12 - also mossy cobblestone
    "stone_bricks",  # 13 - also cracked/mossy/chiseled, polished stone
    "bricks",        # 14 - clay bricks, nether bricks, mud bricks
    "planks",        # 15 - every wood type
    "glass",         # 16 - glass blocks and panes, any color
    "wood_stairs",   # 17
    "stone_stairs",  # 18 - cobblestone, stone brick, brick, sandstone... stairs
    "wood_slab",     # 19
    "stone_slab",    # 20
    "fence",         # 21 - wooden fences, gates, stone walls
    "door",          # 22 - doors and trapdoors
    "light",         # 23 - torches, lanterns, glowstone, campfires
    "furniture",     # 24 - beds, chests, tables, furnaces, bookshelves, barrels
    "plant",         # 25 - flowers, crops, saplings, vines, potted plants
    "ladder",        # 26
    "wool",          # 27 - wool, carpet, terracotta, concrete (colored blocks)
    "sandstone",     # 28 - sandstone and red sandstone (desert style)
    "iron",          # 29 - iron bars, chains, metal blocks
    "snow",          # 30 - snow, ice (snowy style)
    "other",         # 31 - any other solid block
]

VOCAB_SIZE = len(BLOCKS)
ID = {name: i for i, name in enumerate(BLOCKS)}

# Colors (r, g, b) for the preview renderer.
COLORS = {
    "bedrock": (0.20, 0.20, 0.20),
    "stone": (0.50, 0.50, 0.50),
    "dirt": (0.55, 0.38, 0.24),
    "grass": (0.36, 0.66, 0.25),
    "sand": (0.86, 0.81, 0.58),
    "gravel": (0.60, 0.57, 0.55),
    "water": (0.20, 0.40, 0.85),
    "log": (0.40, 0.29, 0.16),
    "leaves": (0.18, 0.45, 0.15),
    "coal_ore": (0.25, 0.25, 0.25),
    "iron_ore": (0.75, 0.62, 0.52),
    "cobblestone": (0.42, 0.42, 0.42),
    "stone_bricks": (0.58, 0.58, 0.60),
    "bricks": (0.62, 0.30, 0.24),
    "planks": (0.72, 0.56, 0.34),
    "glass": (0.70, 0.88, 0.95),
    "wood_stairs": (0.62, 0.46, 0.26),
    "stone_stairs": (0.48, 0.48, 0.50),
    "wood_slab": (0.80, 0.64, 0.40),
    "stone_slab": (0.66, 0.66, 0.66),
    "fence": (0.45, 0.33, 0.18),
    "door": (0.50, 0.30, 0.10),
    "light": (1.00, 0.85, 0.20),
    "furniture": (0.55, 0.20, 0.55),
    "plant": (0.85, 0.30, 0.35),
    "ladder": (0.70, 0.52, 0.28),
    "wool": (0.92, 0.92, 0.88),
    "sandstone": (0.90, 0.84, 0.62),
    "iron": (0.30, 0.32, 0.36),
    "snow": (0.95, 0.97, 1.00),
    "other": (0.80, 0.20, 0.80),
}

# How each token maps to a real Minecraft block, for exporting samples.
MINECRAFT_NAMES = {
    "air": "minecraft:air",
    "bedrock": "minecraft:bedrock",
    "stone": "minecraft:stone",
    "dirt": "minecraft:dirt",
    "grass": "minecraft:grass_block",
    "sand": "minecraft:sand",
    "gravel": "minecraft:gravel",
    "water": "minecraft:water",
    "log": "minecraft:oak_log",
    "leaves": "minecraft:oak_leaves",
    "coal_ore": "minecraft:coal_ore",
    "iron_ore": "minecraft:iron_ore",
    "cobblestone": "minecraft:cobblestone",
    "stone_bricks": "minecraft:stone_bricks",
    "bricks": "minecraft:bricks",
    "planks": "minecraft:oak_planks",
    "glass": "minecraft:glass_pane",
    "wood_stairs": "minecraft:spruce_stairs",       # facing added by sample.py
    "stone_stairs": "minecraft:cobblestone_stairs",  # facing added by sample.py
    "wood_slab": "minecraft:oak_slab",
    "stone_slab": "minecraft:stone_brick_slab",
    "fence": "minecraft:oak_fence",
    "door": "minecraft:oak_door",                   # halves added by sample.py
    "light": "minecraft:lantern",
    "furniture": "minecraft:barrel",
    "plant": "minecraft:poppy",
    "ladder": "minecraft:ladder",
    "wool": "minecraft:white_wool",
    "sandstone": "minecraft:cut_sandstone",
    "iron": "minecraft:iron_bars",
    "snow": "minecraft:snow_block",
    "other": "minecraft:polished_andesite",
}

# The first 12 ids were the whole vocabulary in Milestone 1.
TERRAIN_VOCAB_SIZE = 12
