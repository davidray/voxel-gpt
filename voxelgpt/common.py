"""Small helpers shared by training and sampling."""

import torch

from .blocks import VOCAB_SIZE

# A special "start of volume" token, one past the last block id. Every sequence
# begins with it, so the model has something to predict the very first block from.
# Text models use the same trick (often called BOS, "beginning of sequence").
BOS = VOCAB_SIZE
MODEL_VOCAB = VOCAB_SIZE + 1


def pick_device():
    """Use the fastest hardware available: NVIDIA GPU, Apple GPU, else CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"  # Apple Silicon Macs
    return "cpu"
