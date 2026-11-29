"""
Sorting real Minecraft blocks into our 32-token vocabulary (blocks.py).

This is the voxel version of a text tokenizer's "normalization" step (lowercase
everything, strip accents...). Minecraft has over 1,000 block types; we keep
only the distinction that matters for the SHAPE and STYLE of a building:
stone vs wood, wall vs window, stair vs slab. Oak vs spruce, or red vs blue
wool, gets merged.

Two kinds of input:
  * modern names like "minecraft:spruce_stairs" (structure .nbt files, any
    Minecraft from 1.13 on). Handled by `from_name`.
  * old numeric ids like 53 (= oak stairs) from before 1.13 (2018), which the
    CraftAssist house dataset uses. Handled by `from_legacy_id`.
"""

from .blocks import ID

# Blocks that occupy space but should be treated as empty when learning shapes:
# technical blocks used by Minecraft's structure system, and things like cobwebs.
AIR_NAMES = {
    "air", "cave_air", "void_air", "structure_void", "jigsaw", "structure_block",
    "barrier", "light", "cobweb", "moving_piston", "piston_head", "fire", "soul_fire",
    "tripwire", "redstone_wire", "rail", "powered_rail", "detector_rail",
    "activator_rail", "lever", "string", "snow",  # "snow" = the thin snow layer
}

# Checked in order: the first rule whose substring appears in the name wins.
# Order matters, e.g. "stone_brick_stairs" must hit "stairs" before "stone_brick".
NAME_RULES = [
    ("water", "water"), ("bubble_column", "water"), ("kelp", "water"), ("seagrass", "water"),
    ("lava", "other"),
    ("bedrock", "bedrock"),        # before "bed"
    ("torch", "light"), ("lantern", "light"), ("glowstone", "light"),
    ("campfire", "light"), ("sea_lantern", "light"), ("redstone_lamp", "light"),
    ("candle", "light"), ("shroomlight", "light"), ("froglight", "light"),
    ("door", "door"),              # door, trapdoor
    ("ladder", "ladder"),
    ("_stairs", None),             # decided below: wood or stone
    ("_slab", None),               # decided below: wood or stone
    ("fence", "fence"), ("_wall", "fence"),  # fence, fence_gate, cobblestone_wall
    ("iron_bars", "iron"), ("chain", "iron"), ("iron_block", "iron"), ("anvil", "iron"),
    ("glass", "glass"),            # glass, glass_pane, stained glass
    ("bed", "furniture"), ("chest", "furniture"), ("crafting_table", "furniture"),
    ("furnace", "furniture"), ("smoker", "furniture"), ("bookshelf", "furniture"),
    ("barrel", "furniture"), ("cauldron", "furniture"), ("lectern", "furniture"),
    ("loom", "furniture"), ("table", "furniture"), ("grindstone", "furniture"),
    ("stonecutter", "furniture"), ("composter", "furniture"), ("brewing_stand", "furniture"),
    ("bell", "furniture"), ("jukebox", "furniture"), ("note_block", "furniture"),
    ("hay_block", "furniture"), ("pot", "plant"),
    ("leaves", "leaves"),
    ("_log", "log"), ("_wood", "log"), ("_stem", "log"), ("_hyphae", "log"),
    ("bamboo_block", "log"),
    ("planks", "planks"), ("bamboo_mosaic", "planks"),
    ("mossy_cobblestone", "cobblestone"), ("cobblestone", "cobblestone"),
    ("stone_bricks", "stone_bricks"), ("polished_", "stone_bricks"),
    ("chiseled_stone", "stone_bricks"), ("smooth_stone", "stone_bricks"),
    ("tuff_bricks", "stone_bricks"), ("deepslate_bricks", "stone_bricks"),
    ("deepslate_tiles", "stone_bricks"),
    ("bricks", "bricks"),          # bricks, nether_bricks, mud_bricks
    ("sandstone", "sandstone"),
    ("wool", "wool"), ("carpet", "wool"), ("terracotta", "wool"), ("concrete", "wool"),
    ("snow_block", "snow"), ("ice", "snow"), ("powder_snow", "snow"),
    ("grass_block", "grass"), ("dirt_path", "grass"), ("podzol", "grass"),
    ("mycelium", "grass"), ("moss_block", "grass"),
    ("dirt", "dirt"), ("farmland", "dirt"), ("mud", "dirt"), ("clay", "dirt"),
    ("gravel", "gravel"), ("sand", "sand"),
    ("coal_ore", "coal_ore"), ("iron_ore", "iron_ore"),
    ("flower", "plant"), ("tulip", "plant"), ("poppy", "plant"), ("dandelion", "plant"),
    ("orchid", "plant"), ("allium", "plant"), ("bluet", "plant"), ("daisy", "plant"),
    ("cornflower", "plant"), ("lily", "plant"), ("rose", "plant"), ("peony", "plant"),
    ("lilac", "plant"), ("sapling", "plant"), ("fern", "plant"), ("short_grass", "plant"),
    ("tall_grass", "plant"), ("vine", "plant"), ("wheat", "plant"), ("carrots", "plant"),
    ("potatoes", "plant"), ("beetroots", "plant"), ("melon", "plant"), ("pumpkin", "plant"),
    ("cactus", "plant"), ("sugar_cane", "plant"), ("bush", "plant"), ("mushroom", "plant"),
    ("berry", "plant"), ("azalea", "plant"), ("dripleaf", "plant"), ("dead_bush", "plant"),
    ("stone", "stone"), ("andesite", "stone"), ("diorite", "stone"), ("granite", "stone"),
    ("tuff", "stone"), ("deepslate", "stone"), ("calcite", "stone"),
]

WOOD_WORDS = ("oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "mangrove",
              "cherry", "bamboo", "crimson", "warped", "pale_oak", "petrified")


def from_name(name):
    """'minecraft:spruce_stairs' -> token id. Unknown solid blocks become 'other'."""
    n = name.split(":")[-1]
    if n in AIR_NAMES or n.endswith("_button") or n.endswith("pressure_plate") \
            or n.endswith("_sign") or n.endswith("_banner") or n.endswith("_head") \
            or n.endswith("_skull") or n.endswith("item_frame"):
        return ID["air"]
    for key, tok in NAME_RULES:
        if key in n:
            if tok is None:  # stairs or slab: wood or stone?
                wood = any(n.startswith(w) for w in WOOD_WORDS)
                kind = "stairs" if key == "_stairs" else "slab"
                tok = f"{'wood' if wood else 'stone'}_{kind}"
            return ID[tok]
    return ID["other"]


# Pre-1.13 numeric block ids (the "Anvil" era). Only the ones that show up in
# player-built houses are listed; everything else falls through to 'other'.
_LEGACY = {
    0: "air", 1: "stone", 2: "grass", 3: "dirt", 4: "cobblestone", 5: "planks",
    6: "plant", 7: "bedrock", 8: "water", 9: "water", 10: "other", 11: "other",
    12: "sand", 13: "gravel", 14: "other", 15: "iron_ore", 16: "coal_ore", 17: "log",
    18: "leaves", 19: "other", 20: "glass", 21: "other", 22: "other", 23: "other",
    24: "sandstone", 25: "furniture", 26: "furniture", 27: "air", 28: "air",
    29: "other", 30: "air", 31: "plant", 32: "plant", 33: "other", 34: "air",
    35: "wool", 37: "plant", 38: "plant", 39: "plant", 40: "plant", 41: "other",
    42: "iron", 43: "stone_slab", 44: "stone_slab", 45: "bricks", 46: "other",
    47: "furniture", 48: "cobblestone", 49: "other", 50: "light", 51: "air",
    52: "iron", 53: "wood_stairs", 54: "furniture", 55: "air", 56: "other",
    57: "other", 58: "furniture", 59: "plant", 60: "dirt", 61: "furniture",
    62: "furniture", 63: "air", 64: "door", 65: "ladder", 66: "air",
    67: "stone_stairs", 68: "air", 69: "air", 70: "air", 71: "door", 72: "air",
    73: "other", 74: "other", 75: "light", 76: "light", 77: "air", 78: "air",
    79: "snow", 80: "snow", 81: "plant", 82: "dirt", 83: "plant", 84: "furniture",
    85: "fence", 86: "plant", 87: "other", 88: "other", 89: "light", 90: "air",
    91: "light", 92: "furniture", 93: "air", 94: "air", 95: "glass", 96: "door",
    97: "stone", 98: "stone_bricks", 99: "other", 100: "other", 101: "iron",
    102: "glass", 103: "plant", 104: "plant", 105: "plant", 106: "plant",
    107: "fence", 108: "stone_stairs", 109: "stone_stairs", 110: "grass",
    111: "plant", 112: "bricks", 113: "fence", 114: "stone_stairs", 115: "plant",
    116: "furniture", 117: "furniture", 118: "furniture", 121: "stone",
    123: "light", 124: "light", 125: "planks", 126: "wood_slab", 127: "plant",
    128: "stone_stairs", 130: "furniture", 131: "air", 132: "air", 133: "other",
    134: "wood_stairs", 135: "wood_stairs", 136: "wood_stairs", 138: "light",
    139: "fence", 140: "plant", 141: "plant", 142: "plant", 143: "air", 144: "air",
    145: "iron", 146: "furniture", 147: "air", 148: "air", 151: "other",
    152: "other", 155: "stone_bricks", 156: "stone_stairs", 159: "wool",
    160: "glass", 161: "leaves", 162: "log", 163: "wood_stairs", 164: "wood_stairs",
    165: "other", 166: "air", 167: "door", 168: "stone_bricks", 169: "light",
    170: "furniture", 171: "wool", 172: "wool", 173: "other", 174: "snow",
    175: "plant", 176: "air", 177: "air", 179: "sandstone", 180: "stone_stairs",
    181: "stone_slab", 182: "stone_slab", 183: "fence", 184: "fence", 185: "fence",
    186: "fence", 187: "fence", 188: "fence", 189: "fence", 190: "fence",
    191: "fence", 192: "fence", 193: "door", 194: "door", 195: "door", 196: "door",
    197: "door", 198: "light", 201: "other", 202: "other", 203: "stone_stairs",
    204: "stone_slab", 205: "stone_slab", 206: "stone_bricks", 208: "grass",
    213: "other", 215: "bricks", 216: "other", 251: "wool", 252: "sand",
}
_LEGACY.update({i: "wool" for i in range(235, 251)})  # glazed terracotta

LEGACY_TABLE = [ID[_LEGACY.get(i, "other")] for i in range(256)]


def from_legacy_id(i):
    return LEGACY_TABLE[int(i)]
