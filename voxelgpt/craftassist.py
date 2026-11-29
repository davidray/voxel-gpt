"""
Houses built by people: the CraftAssist house dataset (Facebook AI, 2019).

Crowdworkers were each given 30 minutes in creative mode to "build a house".
Facebook released 2,586 of them, and 2,050 come with per-block part labels
(wall, roof, window, door, floor...) drawn by other crowdworkers. That makes it
one of the few collections of player builds with a clear research release.

LICENSE NOTE: the CraftAssist code is MIT licensed. The README doesn't name a
separate license for the house data, and the houses are made of Minecraft
blocks ("Minecraft features: (c) Mojang Synergies AB included courtesy of
Mojang AB"). Treat it as research data: fine for training our own models,
don't re-host it. It downloads to data/raw/, which git ignores.

SECURITY NOTE: the data comes as Python pickle files. Loading a pickle can run
arbitrary code, so we never call pickle.load() on it directly. SafeUnpickler
below refuses everything except the three numpy pieces needed to rebuild arrays.
"""

import os
import pickle
import tarfile
import urllib.request

import numpy as np

from .blockmap import LEGACY_TABLE

URL = "https://craftassist.s3-us-west-2.amazonaws.com/pubr/instance_segmentation_data.tar.gz"


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("numpy", "ndarray"):
            return np.ndarray
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        if name == "_reconstruct" and module in ("numpy.core.multiarray",
                                                 "numpy._core.multiarray"):
            from numpy._core.multiarray import _reconstruct
            return _reconstruct
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def download(raw_dir="data/raw"):
    folder = os.path.join(raw_dir, "instance_segmentation_data")
    if not os.path.isdir(folder):
        os.makedirs(raw_dir, exist_ok=True)
        tgz = os.path.join(raw_dir, "craftassist_seg.tar.gz")
        print(f"Downloading {URL} (2 MB)...")
        urllib.request.urlretrieve(URL, tgz)
        with tarfile.open(tgz) as t:
            t.extractall(raw_dir, filter="data")  # "data" filter blocks path tricks
    return folder


LUT = np.array(LEGACY_TABLE, dtype=np.uint8)


def load(raw_dir="data/raw"):
    """Yields (volume, labels). Arrays are stored [x, y, z] with y up (checked:
    roof-labelled blocks sit ~30% of the height above floor-labelled ones)."""
    folder = download(raw_dir)
    for split in ("training_data", "validation_data"):
        with open(os.path.join(folder, f"{split}.pkl"), "rb") as f:
            houses = SafeUnpickler(f, encoding="latin1").load()
        for schematic, parts, part_names, house_name in houses:
            vol = LUT[np.asarray(schematic, dtype=np.uint8)]
            # Which of our tokens did the annotators call "roof"?
            roof_ids = [i + 1 for i, n in enumerate(part_names) if "roof" in str(n).lower()]
            roof_blocks = vol[np.isin(parts, roof_ids)] if roof_ids else np.array([], np.uint8)
            names = sorted({str(n).lower() for n in part_names} - {"nothing", "none"})
            yield vol, {
                "source": "craftassist", "type": "house", "style": "player",
                "damage": 0, "id": f"craftassist/{house_name}",
                "parts": names[:30],
                "roof_tokens": np.bincount(roof_blocks, minlength=32).tolist()
                if len(roof_blocks) else None,
                "license": "CraftAssist research release (MIT code; data license unstated)",
            }
