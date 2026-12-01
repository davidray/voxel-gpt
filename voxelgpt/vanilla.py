"""
Read Minecraft's own village buildings straight out of your copy of the game.

Every Minecraft village is assembled from hand-built pieces stored inside the
game's .jar file as structure files, e.g.
    data/minecraft/structure/village/plains/houses/plains_small_house_3.nbt
The folder and file names are free labels:
    biome  -> style   (plains, taiga, snowy, desert, savanna)
    name   -> type    (small_house, library, temple, butcher_shop, ...)
    zombie -> damage  (abandoned "zombie village" versions of the same houses)

LICENSE NOTE: these files belong to Mojang. The Minecraft EULA lets you use
the game you bought, but not redistribute its content ("give copies of our game
software or content to anyone else"). So this script reads YOUR local jar on
YOUR machine, and the result stays in data/, which git ignores. Never commit
the extracted volumes or upload them anywhere.
"""

import glob
import os
import re
import zipfile

import numpy as np

from . import nbt
from .blockmap import from_name

DEFAULT_GLOBS = [
    "~/Library/Application Support/minecraft/versions/*/*.jar",   # Mac
    "~/.minecraft/versions/*/*.jar",                              # Linux
    "~/AppData/Roaming/.minecraft/versions/*/*.jar",              # Windows
]

# Pieces that are buildings. Skipped: farms, animal pens, lamp posts ("accessory"),
# streets, wells/meeting points: not what we want the model to learn.
SKIP_WORDS = ("farm", "animal_pen", "accessory", "meeting_point", "street", "decor",
              "road", "terminator", "town_center", "villager", "animals", "common", "decays",
              "plate", "feature")

TYPE_WORDS = [  # filename fragment -> coarse building type
    ("small_house", "cottage"), ("medium_house", "house"), ("big_house", "house"),
    ("house", "house"), ("cottage", "cottage"), ("hut", "cottage"),
    ("temple", "temple"), ("library", "library"), ("tower", "tower"),
    ("watchtower", "tower"), ("stable", "stable"),
]


def find_jar():
    jars = []
    for pattern in DEFAULT_GLOBS:
        jars += [j for j in glob.glob(os.path.expanduser(pattern))
                 if re.search(r"/\d+\.\d+(\.\d+)?\.jar$", j)]  # release versions only
    if not jars:
        raise FileNotFoundError("No Minecraft .jar found. Launch the game once, "
                                "or pass --jar /path/to/version.jar")
    return sorted(jars)[-1]


# Trail ruins are stored BURIED: about half of every piece is the gravel it lies
# under (the game later turns some of it into suspicious gravel to dig up).
# Kept as-is, a "trail_ruins building" is a solid lump of gravel and brick, and
# that's what the model learned to draw. Strip the fill to keep the walls.
BURIAL_FILL = ("minecraft:gravel", "minecraft:suspicious_gravel",
               "minecraft:sand", "minecraft:suspicious_sand")


def structure_to_volume(tree, strip=()):
    """Parsed .nbt structure -> [x, y, z] uint8 volume in our vocabulary.
    Blocks named in `strip` become air."""
    sx, sy, sz = tree["size"]
    palette = tree["palette"] if "palette" in tree else tree["palettes"][0]
    # Older game versions call the block name "Name"; 26.x calls it "id".
    names = [p.get("Name") or p.get("id") for p in palette]
    lut = np.array([0 if n in strip else from_name(n) for n in names], dtype=np.uint8)
    vol = np.zeros((sx, sy, sz), dtype=np.uint8)
    for b in tree["blocks"]:
        x, y, z = b["pos"]
        vol[x, y, z] = lut[b["state"]]
    return vol


def labels_for(path):
    parts = path.split("/")
    name = os.path.splitext(parts[-1])[0]
    if "village" in parts:
        style = parts[parts.index("village") + 1]
    elif "pillager_outpost" in parts:
        style = "outpost"
    else:
        style = parts[3]
    damage = 1 if "zombie" in parts else (3 if "ruins" in path else 0)
    core = re.sub(r"_\d+$", "", name)
    core = re.sub(r"^(plains|taiga|snowy|desert|savanna)_", "", core)
    btype = "workshop"  # butcher_shop, armorer_house, tannery, fletcher... are workplaces
    for word, t in TYPE_WORDS:
        if word in core:
            btype = t
            break
    if "trail_ruins" in parts:
        btype = None  # rooms of a buried town; we can't tell what they were, so "any"
    elif any(w in core for w in ("shop", "smith", "tannery", "fletcher", "cartographer",
                               "mason", "shepherd", "fisher", "armorer", "butcher")):
        btype = "workshop"
    return {"type": btype, "style": style, "damage": damage, "name": core,
            "id": path.split("structure/")[-1]}


def load(jar=None):
    """Yields (volume, labels) for every building piece in the jar."""
    jar = jar or find_jar()
    with zipfile.ZipFile(jar) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".nbt") and (
            "/structure/village/" in n or "/structure/pillager_outpost/" in n
            or "/structure/trail_ruins/buildings/" in n))
        for n in names:
            if any(w in n.split("/")[-1] or f"/{w}" in n for w in SKIP_WORDS):
                continue
            strip = BURIAL_FILL if "/trail_ruins/" in n else ()
            vol = structure_to_volume(nbt.load(z.read(n)), strip)
            lab = labels_for(n)
            lab.update(source="vanilla", license="Mojang (local use only, do not share)",
                       jar=os.path.basename(jar))
            yield vol, lab
