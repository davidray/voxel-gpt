"""
The block vocabulary: our version of a tokenizer's word list.

A text LLM has a vocabulary of ~50,000 word pieces, and every piece gets an
integer id. Here every *block type* gets an integer id, and one voxel = one token.

Minecraft has ~1,000 block states. For Milestone 1 we merge them into a tiny set,
which keeps the model small and the loss easy to read. Later, real Minecraft
chunks get mapped into this same list (see MINECRAFT_NAMES below).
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
}
