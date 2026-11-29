"""
A tiny reader for NBT, Minecraft's binary file format, about 50 lines.

NBT ("Named Binary Tag") is like a binary JSON: every value has a one-byte type
tag, then a name, then the payload. Structure files (.nbt) are gzipped NBT.
We only need to READ it, so this is the whole thing; no library required.

A structure file looks like this once parsed:
    {"size": [7, 6, 9],
     "palette": [{"Name": "minecraft:oak_planks"}, {"Name": "minecraft:oak_stairs",
                  "Properties": {"facing": "east", ...}}, ...],
     "blocks": [{"pos": [0, 0, 0], "state": 0}, ...]}   # state = index into palette
Positions that aren't listed are left untouched when the game places the
structure, which for us means air.
"""

import gzip
import io
import struct


def _read(f, fmt):
    return struct.unpack(">" + fmt, f.read(struct.calcsize(">" + fmt)))[0]  # big-endian


def _string(f):
    n = _read(f, "H")
    return f.read(n).decode("utf-8", errors="replace")


def _payload(f, tag):
    if tag == 1: return _read(f, "b")
    if tag == 2: return _read(f, "h")
    if tag == 3: return _read(f, "i")
    if tag == 4: return _read(f, "q")
    if tag == 5: return _read(f, "f")
    if tag == 6: return _read(f, "d")
    if tag == 7: return f.read(_read(f, "i"))                                   # byte array
    if tag == 8: return _string(f)
    if tag == 9:                                                                # list
        item, n = _read(f, "b"), _read(f, "i")
        return [_payload(f, item) for _ in range(n)]
    if tag == 10:                                                               # compound
        out = {}
        while (t := _read(f, "b")) != 0:
            key = _string(f)  # NOT out[_string(f)] = ...: Python evaluates the
            out[key] = _payload(f, t)  # right-hand side first, reading out of order
        return out
    if tag == 11: return [_read(f, "i") for _ in range(_read(f, "i"))]          # int array
    if tag == 12: return [_read(f, "q") for _ in range(_read(f, "i"))]          # long array
    raise ValueError(f"unknown NBT tag {tag}")


def load(data):
    """bytes (gzipped or not) -> the root compound as a Python dict."""
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    f = io.BytesIO(data)
    tag = _read(f, "b")
    _string(f)  # root name, usually empty
    return _payload(f, tag)
