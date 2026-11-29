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

## Where the data comes from

For now the terrain comes from our own generator (`terrain.py`), which follows
Minecraft's rules: bedrock, stone, dirt, grass, sand at the shore, ore, upright
trees. That lets the whole pipeline work without Minecraft installed. The next
step is to read chunks from real Minecraft worlds you generate and map them
into the same 12-block vocabulary. Only `data.py` changes; the model, training
and sampling stay the same.
