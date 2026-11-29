# The ideas behind voxel-gpt

Each section maps one idea from text LLMs onto this project and points at the
code that implements it. Read it once before your first run, then again after,
when the numbers mean something.

## 1. Tokens: one voxel = one token

A text model never sees letters. A tokenizer chops text into pieces from a fixed
list (the vocabulary), and each piece becomes an integer. "The cat" might be
`[464, 3797]`.

Here the tokenizer is almost trivially simple: every voxel already *is* a
discrete thing, a block type. `blocks.py` lists 12 of them, and a block's
position in that list is its token id. Air is 0, stone is 2, grass is 4.

```
BLOCKS = ["air", "bedrock", "stone", "dirt", "grass", ...]
           0       1          2        3       4
```

Real Minecraft has about 1,000 block states. We merge them into 12 on purpose:
a small vocabulary means a small output layer, a fast model, and a loss number
that's easy to read. It's a choice you'll revisit later (the proposal's open
question about full list vs. merged set).

There's one extra token, `BOS` ("beginning of sequence", `common.py`). Every
sequence starts with it, so the model has something to predict the very first
block from. Chat models do exactly the same thing.

## 2. Sequence order: flattening 3D into a line

A GPT reads a line. A cube is 3D. So we pick an order to visit the voxels, and
that choice matters more than it looks, because **the model predicts each block
only from the blocks that came before it.**

`ordering.py` offers three orders for a 16×16×16 cube (4,096 tokens):

- **layers** (default): the whole bottom layer, then the next one up, like a 3D
  printer. The block directly *below* the current one was placed exactly 256
  tokens ago (16 × 16). The block to its left was placed 1 token ago.
- **columns**: one vertical column bottom to top, then the next column. The
  block below is always the previous token, which should make "gravity" and
  layering easy. But the neighbor in the next column is 16 tokens back, and the
  one in the next row is 256 back.
- **rows**: x, then y, then z. The "obvious" order, for comparison.

All three contain the same information; only what's *nearby in the sequence*
changes. Attention can look back across the whole 4,096-token context, so the
model can in principle learn any of them. The question is which one it learns
*fastest and best*. That's an experiment you can run: train each with
`--order` and compare the loss curves.

Two more families of orders, added after the first experiment:

- **Tiled** (`tiled_<outer>_<inner>`): cut the cube into 4×4×4 tiles, visit the
  tiles in one order, and fill each tile completely in another. Neighbors inside
  a tile are close in the sequence in every direction.
- **Sketch first** (`--coarse`): before any voxel, the model generates 64
  "sketch" tokens, one per 4×4×4 tile, saying what that tile mostly is. Then it
  fills in the voxels with the whole sketch in view. It plans the big picture
  before the details. Losses are reported per voxel and include the sketch
  tokens, because the model had to invent the sketch too.

Also note what the model has to learn about position. Token #300 in the layers
order is always the voxel at height y=1, x=2, z=12. The position embedding
(`model.py`, `pos_emb`) is a learned vector for each slot, and over training it
comes to encode "this slot is near the bottom" or "this slot is on the edge".

## 3. Next-token prediction and the loss

Training is one idea repeated millions of times: show the model a sequence,
and at every position ask "what comes next?"

`train.py: get_batch` builds the pairs. `x` is the sequence, `y` is the same
sequence shifted one step left. At every position the model outputs a score for
each of the 12 block types, which turn into probabilities.

The **loss** (cross-entropy) measures surprise: for each position, take the
probability the model gave to the block that actually came next, and compute
`-log(probability)`. Then average over all positions.

- Certain and right (probability 1.0): loss 0.
- 50/50 between two blocks: loss 0.69.
- Totally clueless among 12 blocks: loss `log(12)` = 2.48.

So the loss is in "nats per block". Lower means less surprised, which means it
understands the terrain better.

`train.py` prints two reference numbers when it starts:

- **Random guess** (2.48): the loss before any learning. Step 0 sits right here.
- **Block-frequency baseline** (about 1.7): the loss of a model that knows only
  *how common* each block is ("36% air, 34% stone...") and nothing about
  *where* blocks go. Beating this line means the model learned structure: air
  above ground, stone below, grass on the surface.

## 4. Reading a loss curve

`runs/<name>/loss.png` plots two lines:

- **train**: loss on cubes the model is training on.
- **val**: loss on cubes it never trains on (5% held out by `data.py`).

What to look for:

1. **A steep early drop.** The first few hundred steps learn the easy things:
   "air is common, especially at the top".
2. **A long slow slope.** The harder things: tree shapes, where water sits,
   the exact dirt depth.
3. **Train and val together.** The model is learning general rules. With
   endless generated terrain, this is what you'll mostly see.
4. **Train keeps falling, val flattens or rises.** Overfitting: the model is
   memorizing its training cubes instead of learning rules. Try it on purpose
   with `data.py --worlds 20` to see what it looks like.
5. **Spiky or rising curves.** The learning rate is too high.

The learning rate also has a schedule (`train.py: lr_at`): a short warmup from
zero, then a cosine glide down. Big steps early would wreck the random starting
weights; small steps late let the model settle.

The loss never reaches 0, and shouldn't. Where a tree goes or where the ore
specks are is genuinely random. The best possible loss is the leftover
randomness in the data itself.

## 5. Sampling and temperature

To *generate*, start with just `[BOS]`, ask the model for probabilities of the
first block, roll weighted dice, append the result, and repeat 4,096 times
(`model.py: generate`). Then un-flatten the line back into a cube.

**Temperature** reshapes the probabilities before the dice roll:

- **Low (0.3 to 0.7)**: exaggerates the favorite. Safe, smooth, repetitive
  terrain; trees become rare because "tree here" is never the top choice.
- **1.0**: the model's honest probabilities. The most "natural" mix.
- **High (1.3+)**: flattens the odds. Variety, but also nonsense like stone in
  the sky.

Because each block depends on the ones before it, one bad roll can echo: a
random grass block in the air may get a tree on top of it. Watching *how*
mistakes spread teaches a lot about autoregressive models.

`top_k` is a cruder knob: only ever choose among the k likeliest blocks.

The **KV cache** in `generate` is a speed trick: each new block's attention
needs every earlier block's "keys" and "values", so we keep them instead of
recomputing them for all 4,096 tokens every time.

## 6. Judging the samples

Eyes first: `samples_t1.0.png` puts samples next to real cubes. Then numbers:
`sample.py` prints three simple checks for samples vs. real data.

- **floating**: ground blocks with air underneath. Real terrain: ~0%.
- **buried grass**: grass with something solid on top.
- **upside-down**: dirt or grass directly under stone.

Turning "looks right" into a number is a big theme later. Milestone 5 needs it
to count dragon legs.

## 7. The air problem (preview)

About a third of our blocks are air. With cubes centered on the ground line
that's fine. In Milestone 2, buildings in 32³ space will be 80 to 95% air, and
a lazy model can score well by predicting "air" everywhere. The proposal lists
fixes: crop tightly, weight non-air blocks higher in the loss, or encode runs
of air as one token.
