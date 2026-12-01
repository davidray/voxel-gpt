"""
Milestone 3: asking for a specific building, e.g. "a ruined stone tower".

How a text LLM follows an instruction: the instruction is just more tokens at
the start of the sequence, and the model learns to continue in a way that fits
them. We do exactly that. Every training sequence now starts with 5 "label"
tokens, one per attribute, before the sketch and the voxels:

    [BOS] [type:tower] [style:stone] [floors:3] [roof:flat] [damage:3] [sketch...] [voxels...]

Two details make this work:

1. The model is never graded on the label tokens. They're given, not
   predicted, so their targets are masked out of the loss (target -1). The
   model only learns "given these labels, what comes next".

2. Label dropout. During training each label is replaced by "<attr>:any" 20% of
   the time. So the model also learns what a building looks like when, say,
   the style isn't specified, and you can ask for just "damage=3" and let it
   pick the rest. (Image models call this the unconditional branch of
   classifier-free guidance.)

The label tokens get ids right after the 32 block ids, and BOS stays last.
"""

import numpy as np

from .blocks import VOCAB_SIZE

ATTRS = {
    "type": ["cottage", "house", "tower", "wall", "temple", "library", "workshop", "stable"],
    "style": ["timber", "stone", "brick", "sandstone", "player",
              "plains", "taiga", "snowy", "desert", "savanna", "outpost", "trail_ruins",
              # "player" split by what the house is mostly made of (buildings.py)
              "player_wood", "player_stone", "player_brick", "player_sand",
              "player_color", "player_mixed"],
    "floors": ["1", "2", "3", "4", "5", "6", "7", "8"],
    "roof": ["gable", "hip", "flat", "pitched"],
    "damage": ["0", "1", "2", "3"],
}
SLOTS = list(ATTRS)
N_COND = len(SLOTS)

# Token ids: for each slot, "any" first, then its values. Floors 5-8 arrived
# with the 32^3 buildings, the player sub-styles after that; their ids go at
# the very end (in that order) so that the ids of everything else (and so older
# checkpoints) stay the same. Text LLMs add new special tokens the same way.
PLAYER_SUBSTYLES = ["player_wood", "player_stone", "player_brick", "player_sand",
                    "player_color", "player_mixed"]
LATE = [("floors", v) for v in ["5", "6", "7", "8"]] + [("style", v) for v in PLAYER_SUBSTYLES]
TOKENS = {}
_next = VOCAB_SIZE
for _slot in SLOTS:
    for _v in ["any"] + ATTRS[_slot]:
        if (_slot, _v) not in LATE:
            TOKENS[(_slot, _v)] = _next
            _next += 1
for _sv in LATE:
    TOKENS[_sv] = _next
    _next += 1
N_COND_TOKENS = len(TOKENS)
NAMES = {i: f"{s}:{v}" for (s, v), i in TOKENS.items()}
ANY = np.array([TOKENS[(s, "any")] for s in SLOTS])

# Every sub-style also stands for its parent: during training a player_wood
# house is sometimes labelled just "player" (see train.py), so asking for
# "player" still works and means "any kind of player build".
PARENT = {TOKENS[("style", v)]: TOKENS[("style", "player")] for v in PLAYER_SUBSTYLES}


def labels_from_meta(meta):
    """A building's metadata (from buildings.py) -> {slot: value}. Uses the exact
    labels where we have them (generated buildings) and the estimates otherwise."""
    floors = meta.get("floors") or meta.get("floors_est") or 1
    roof = meta.get("roof") or meta.get("roof_shape")
    out = {
        "type": meta.get("type"),
        "style": meta.get("style"),
        "floors": str(min(int(floors), 8)),
        "roof": roof,
        "damage": str(meta.get("damage", 0)),
    }
    return {s: (v if v in ATTRS[s] else "any") for s, v in out.items()}


def encode(labels):
    """{slot: value} (missing slots = any) -> array of N_COND token ids."""
    return np.array([TOKENS[(s, str(labels.get(s, "any")))] for s in SLOTS])


def parse(text):
    """'type=tower style=stone damage=3' -> {slot: value}, with helpful errors."""
    labels = {}
    for part in text.replace(",", " ").split():
        slot, _, value = part.partition("=")
        if slot not in ATTRS:
            raise ValueError(f"unknown attribute {slot!r}; choose from {SLOTS}")
        if value not in ATTRS[slot] + ["any"]:
            raise ValueError(f"{slot} must be one of {ATTRS[slot]}, not {value!r}")
        labels[slot] = value
    return labels


def describe(tokens):
    return " ".join(NAMES[int(t)] for t in tokens if NAMES[int(t)].split(":")[1] != "any") \
        or "anything"
