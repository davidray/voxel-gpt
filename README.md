# voxel-gpt

A tiny GPT that learns to build Minecraft-style terrain one block at a time.
This is Milestone 1 of the Dragon Diorama Generator project: learn the whole
LLM training loop (tokenize, batch, train, watch the loss, sample) on voxels
instead of words.

New to the ideas? Read [CONCEPTS.md](CONCEPTS.md) first. It explains tokens,
sequence order, loss curves and temperature using this code.

## Setup (Mac)

```bash
cd ~/code/voxel-gpt
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On an Apple Silicon Mac, PyTorch uses the built-in GPU automatically (it prints
`device=mps`). No cloud GPU needed for this milestone.

## The four steps

```bash
# 1. Make a dataset: 300 generated worlds, cut into 16x16x16 cubes (~5 seconds)
python -m voxelgpt.data --worlds 300 --size 16

#    Look at some real cubes, so you know what "good" looks like
python -m voxelgpt.render data/terrain_16.npz --out real.png

# 2. Train. Watch the train and val numbers; open runs/layers_16/loss.png any time.
python -m voxelgpt.train --size 16 --steps 3000

# 3. Sample new terrain and compare it with real cubes
python -m voxelgpt.sample runs/layers_16 --temperature 1.0
python -m voxelgpt.sample runs/layers_16 --temperature 0.7

# 4. Walk around in it (see "Load into Minecraft" below)
```

Want a fast first run before the real one? Use 8x8x8 cubes. It trains in about
15 minutes even on a CPU:

```bash
python -m voxelgpt.data --worlds 300 --size 8 --crops 30
python -m voxelgpt.train --size 8 --steps 1500 --batch 32
python -m voxelgpt.sample runs/layers_8
```

## Load into Minecraft (Java Edition)

`sample.py` writes a datapack to `runs/<run>/minecraft/`.

1. Requires Minecraft Java 1.21.9 or newer. Copy that folder into your world's `datapacks` folder and rename it
   `voxelgpt` (on a Mac, worlds live in
   `~/Library/Application Support/minecraft/saves/<world>/datapacks/`).
2. In the world (cheats on), run `/reload`.
3. Stand somewhere open and run `/function voxelgpt:sample_0` (or `sample_1`, ...).
   The build appears two blocks in front of you along the x axis.

## Experiments to try

Each changes one thing. Compare the loss curves (`runs/*/loss.png`) and samples.

| Try | Command | Question it answers |
|---|---|---|
| Sequence order | `--order columns`, `--order rows` | Does the order we read 3D space in change how fast it learns? |
| Tiled order | `--order tiled_columns_rows` | Visit 4×4×4 tiles in one order and fill each tile in another |
| Sketch first | `--coarse --order columns` | Draw a 4×4×4 rough sketch, then the details (see `coarse.py`) |
| Compare runs | `python -m voxelgpt.compare layers_16 columns_16` | Overlay loss curves from several runs |
| Temperature | `sample.py --temperature 0.3 / 1.0 / 1.5` | Safe and boring vs. varied and messy |
| Bigger model | `--n_layer 6 --n_embd 192` | Does more capacity help, or just overfit? |
| Less data | `data.py --worlds 20` | When does val loss start rising (overfitting)? |
| Learning rate | `--lr 3e-3` or `--lr 1e-4` | Too high: spiky or stuck curve. Too low: slow |

Give each run its own `--name` so they don't overwrite each other.

## Files

| File | What it does |
|---|---|
| `voxelgpt/blocks.py` | The vocabulary: 12 block types, each one a token id |
| `voxelgpt/terrain.py` | Generates Minecraft-style worlds and cuts them into cubes |
| `voxelgpt/ordering.py` | Flattens a 3D cube into a 1D sequence and back |
| `voxelgpt/data.py` | Builds the dataset, drops duplicates and boring cubes |
| `voxelgpt/model.py` | The GPT itself (about 150 lines) |
| `voxelgpt/train.py` | The training loop, loss logging and plotting |
| `voxelgpt/sample.py` | Generates new terrain, scores it, exports to Minecraft |
| `voxelgpt/render.py` | Draws cubes as images |
| `voxelgpt/buildings.py` | Milestone 2: gathers buildings, splits, augments, labels |
| `voxelgpt/blockmap.py` | Sorts real Minecraft blocks (names and old numeric ids) into our 32 tokens |
| `voxelgpt/nbt.py` | Reads Minecraft's binary NBT format |
| `voxelgpt/vanilla.py` | Extracts village buildings from your Minecraft jar |
| `voxelgpt/craftassist.py` | Downloads and safely loads the CraftAssist houses |
| `voxelgpt/castlegen.py` | Generates labeled medieval buildings, with damage |
| `voxelgpt/conditions.py` | Milestone 3: turns labels into prompt tokens |
| `voxelgpt/patchgpt.py` | 32³ buildings: a two-level GPT that reads 2×2×2 patches |

## Milestone 2: buildings

The vocabulary now has 32 block types (`blocks.py`): the 12 terrain blocks plus
building materials like planks, glass, stairs, doors and torches. Old terrain
data and checkpoints still work, because the new ids were added at the end.

```bash
# 1. Gather ~2,000 buildings from three sources into data/buildings_16.npz (~5 s)
python -m voxelgpt.buildings --size 16

#    Look at some generated ones, with their labels
python -m voxelgpt.castlegen --n 12 --out castles.png

# 2. Train on them (same model and loop as terrain)
python -m voxelgpt.train --size 16 --data data/buildings_16.npz --coarse --order columns \
    --steps 3000 --name buildings_coarse_columns

# 3. Sample. Stairs and doors get their facing guessed back for Minecraft.
python -m voxelgpt.sample runs/buildings_coarse_columns --temperature 0.8
```

| Source | What | How many fit 16³ | License |
|---|---|---|---|
| `craftassist.py` | Houses built by crowdworkers for Facebook's CraftAssist project (2019), with per-block part labels | ~840 of 2,050 | Research release; code MIT, data license unstated. Downloaded locally, never re-hosted |
| `vanilla.py` | Minecraft's own village houses (plains, taiga, snowy, desert, savanna, plus abandoned versions) and trail ruins, read from your game jar | ~180 | Mojang's. Local use only: stays in `data/` (git-ignored) |
| `castlegen.py` | Our generator: cottages, houses, towers, walls, with exact {type, style, floors, roof, damage} | as many as you ask for (default 1,000) | Ours |

Skipped on purpose: schematic sites like Planet Minecraft (each build belongs to its
author, no license to train on, and scraping is against their terms) and scraped
schematic dumps with no license.

Every building gets labels in `data/buildings_16.jsonl` (and `meta_train`/`meta_val`
in the .npz): source, type, style, damage, plus estimates of floors, roof material
and roof shape for real builds. Milestone 3 conditions on these.

## Milestone 3: ask for a building

Same data, but each training sequence now starts with the building's labels:
`[BOS] [type] [style] [floors] [roof] [damage] [sketch] [voxels]`. The model is
never graded on the labels (they're given, not predicted), and each label is
hidden ("any") 20% of the time so you can leave things unspecified. Details in
`conditions.py`.

```bash
python -m voxelgpt.train --size 16 --data data/buildings_16.npz --coarse --order columns \
    --cond --steps 3000 --name buildings_cond

# Ask for something specific
python -m voxelgpt.sample runs/buildings_cond --ask "type=tower style=stone damage=3"

# Or change one thing at a time: same request, damage 0, 1, 2, 3
python -m voxelgpt.sample runs/buildings_cond --ask "type=house style=timber" --sweep damage --n 4
```

| Attribute | Values |
|---|---|
| type | cottage, house, tower, wall, temple, library, workshop, stable |
| style | timber, stone, brick, sandstone (generated); plains, taiga, snowy, desert, savanna, outpost, trail_ruins (Minecraft villages); player (CraftAssist) |
| floors | 1, 2, 3, 4 |
| roof | gable, hip, flat (generated); pitched, flat (estimated for real builds) |
| damage | 0 intact, 1 holes, 2 big bites, 3 ruin |

Labels need examples. The first label model ignored "tower" and the village styles,
which had only ~30-150 examples each, so `castlegen.py` now also makes narrow
3-4 floor towers and imitations of the five village styles, and `buildings.py`
shows each real village building 3 times (`--repeat_vanilla`).

`sample.py` prints an "obedience" table: for each request, the average block
count, rubble, estimated floors and how often the roof is flat. If the labels
work, those numbers move with what you asked for.

## 32³ buildings: room for real towers

16³ capped towers at about 4 short floors. A 32³ cube fits 8-floor towers,
3-floor houses and 28-block town walls, and it's the scale dioramas need.

```bash
# 1. Same three sources, bigger cube: ~5,000 buildings (~1 min)
python -m voxelgpt.buildings --size 32 --procedural 3000 --out data/v3

# 2. Train the two-level model (about 2 s/step on an M5 Pro with these settings)
python -m voxelgpt.train --patch --cond --checkpoint --data data/v3/buildings_32.npz \
    --order columns --steps 4000 --batch 8 --eval_every 250 --name buildings32

# 3. Ask for something tall
python -m voxelgpt.sample runs/buildings32 --ask "type=tower style=stone floors=7" --n 4 --temperature 0.8
```

What changed, and why (details in `patchgpt.py`):

* **Bigger buildings, same block size.** `castlegen.py` makes bigger footprints
  and more storeys when `--size 32`. A door is still 2 blocks high; the cube
  just holds more. Floors now go up to 8.
* **Patches.** One token per voxel would be 32,768 tokens, and attention cost
  grows with the square of that: 64x the 16³ model. So a big "global" model
  reads one token per 2×2×2 patch (4,096 of them, like before), and a tiny
  "local" model writes the 8 blocks inside each patch. Every voxel is still
  predicted, so the loss means the same thing. (This is the MEGABYTE design.)
* **x, y, z positions.** Each patch gets an x, a y and a z vector instead of
  one learned vector per position, so "height 10" means the same everywhere.
* **The sketch is wired in.** The 16³ model sometimes drew a good sketch, then
  began placing blocks late and never caught up, leaving an empty cube. Now
  every patch is handed the sketch tile it sits in. Builds so sparse that
  their sketch is all air are also dropped from the data.
* **Memory.** Attention keeps a 4,600 × 4,600 table per head per cube. At batch
  16 that's more than the Mac's 48 GB, so this run uses batch 8 and
  `--checkpoint` (activation checkpointing: forget those tables after the
  forward pass and recompute them during backward, ~35% slower, half the memory).

`sample.py` now also prints how many samples came out empty, and redraws
samples whose blocks fill less than 80% of their own sketch (`--min_agree`,
`--retries`). That's a sampling-time guard, not a cure: the first 32³ model
often draws only part of the building along x (the slowest reading axis), even
with the sketch wired in. With the guard, about 1 in 16 still comes out empty.

Training longer fixed most of that. Continuing the same run for 8,000 more steps
(`--init_from runs/buildings32 --steps 8000 --lr 5e-4`, ~4.4 h) lowered val loss from
0.015 to 0.010, and without the guard only 1 of 16 towers came out empty (it was 4).
The towers are complete and square, with battlements, and `floors` now sets their
height: 14-21 blocks for floors 1-2, 26-31 for floors 7-8.

### Cleaning up the real-build styles

After the longer run, the styles that come only from real builds (`player`,
`outpost`, `trail_ruins`) still came out messy while the generated styles were
clean. Looking at the training examples for each label (not at the model)
turned up three separate data problems:

| style | what the data looked like | fix |
|---|---|---|
| `trail_ruins` | The game stores these pieces **buried**: about half of every piece is the gravel it lies under. So each "building" was a solid lump of gravel and brick, and the model learned to draw a red cube. All 30 were also labelled `workshop`, damage 3. | `vanilla.py` strips the burial gravel/sand, leaving the walls; type becomes "any". |
| `outpost` | The game has exactly **one** pillager watchtower (plus an overgrown copy): 48 of 39,616 training cubes, always a tower. A label can't be learned from one example, and an "outpost house" was never seen. | `castlegen.py --extra_styles` adds generated look-alikes of both rare styles (~275 outposts, ~250 trail ruins), the same trick that fixed the village styles in v2. |
| `player` | Not rare (1,864 houses), but 1 in 4 carries stray blocks: a wool block in mid-air, a torch on the ground, a test platform. One label covers them all, so "player" came to mean "scatter blocks around". | `buildings.py` keeps each real build's biggest connected piece (659 houses cleaned) and drops builds that are mostly scattered pieces (28). `--keep_debris` turns this off. |

```bash
python -m voxelgpt.buildings --size 32 --procedural 3000 --extra_styles --out data/v4
python -m voxelgpt.train --patch --cond --checkpoint --data data/v4/buildings_32.npz \
    --order columns --steps 4000 --batch 8 --lr 5e-4 --eval_every 250 \
    --init_from runs/buildings32_long --name buildings32_styles
```

`sample.py` now prints a **floating** column: the share of blocks not connected
to the ground, our number for "messy". Same prompts and seeds, before and after
(`--ask "type=house damage=0" --sweep style --n 4 --temperature 0.8`):

| asked for | floating before | floating after |
|---|---|---|
| house, player | 52.9% | 8.3% |
| house, outpost | 7.9% | 0.5% |
| house, trail_ruins | 0.0% (but a solid lump) | 0.0% (walls with terracotta bands) |
| generated styles | 0-0.6% | 0-1.1% |

Nothing else broke: stone-tower rubble for damage 0-3 is 0/1.5/3.2/34 (was
0/1.8/3.2/28.8), and towers asked for 1-2 floors are 14-18 tall vs 23-27 for 7-8.

Caveats: `outpost` and `trail_ruins` now mostly look like *our generator's*
version of them, because that's where most of their examples come from.
`player` floats far less but is still the weakest style: one label covers
1,800 very different houses, so the model draws a blurry average of them. A
next step would be to split it into sub-styles (for example by main material).

### Splitting the player style

`buildings.py --split_player` labels each CraftAssist house by the material
family that makes up at least half of its walls and roof: `player_wood` (704),
`player_stone` (388), `player_color` (wool, concrete, terracotta: 214),
`player_sand` (66), `player_brick` (38), else `player_mixed` (437). Plain
`player` still works: in training a sub-style is swapped for `player` a quarter
of the time, so `player` means "any player build".

New labels mean new tokens. `train.py --init_from` grows the old model's token
table: every old row keeps its id, BOS moves to the new last id, and each new
sub-style row starts as a copy of `player`, then learns how it differs (the
same way new tokens are added to a pretrained text LLM). Older checkpoints
still sample as before; asking them for a label they predate gives a clear error.

```bash
python -m voxelgpt.buildings --size 32 --procedural 3000 --extra_styles --split_player --out data/v5
python -m voxelgpt.train --patch --cond --checkpoint --data data/v5/buildings_32.npz \
    --order columns --steps 4000 --batch 8 --lr 5e-4 --eval_every 250 \
    --init_from runs/buildings32_styles --name buildings32_player
```

Result (4,000 steps, val 0.0096; same buildings as v4, only the labels changed):
**the material label works, the shapes don't improve.** Each sub-style comes out
in its own material (brown wood, grey stone, white concrete, tan sandstone, red
brick), so you can now choose what a player-style house is made of. But the
shapes are still boxy and lumpy, and the floating share went up for some
sub-styles (wood 39%, sand 51%, brick 58%, on 4 samples each, so noisy). The
rarest groups (66 sandstone and 38 brick houses) are the worst.

Lesson: the blur in "player" was mostly about *shape*, not material. Material
is easy to separate with a label; 1,800 hand-built house shapes, each one
different, are a lot to learn for a 1.3M-parameter model. Ideas from here: a
bigger model, more real player builds, or labelling shape features (roof type,
footprint) instead of material.

## Where the data comes from

For now the terrain comes from our own generator (`terrain.py`), which follows
Minecraft's rules: bedrock, stone, dirt, grass, sand at the shore, ore, upright
trees. That lets the whole pipeline work without Minecraft installed. The next
step is to read chunks from real Minecraft worlds you generate and map them
into the same 12-block vocabulary. Only `data.py` changes; the model, training
and sampling stay the same.
