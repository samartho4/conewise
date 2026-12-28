"""The contenders, one file per library.

All of them get the same loaded Hugging Face model and the same token ids, and all return the same numbers:
the logit difference at the last position for every cell of the sweep and every prompt, ``[cells, prompts]``.
The corrupt prompts are run and activations recorded on the clean prompts are patched in.
"""

from __future__ import annotations

import importlib
import time
from dataclasses import dataclass

import torch
from torch import Tensor

REGISTRY = {
    "hf-hooks": ("hf_hooks", "OneByOne"),
    "hf-hooks-batched": ("hf_hooks", "Batched"),
    "transformer_lens": ("tl_bridge", "TransformerLens"),
    "nnsight": ("nnsight_traces", "NNsight"),
    "pyvene": ("pyvene_interventions", "Pyvene"),
    "conewise": ("conewise_patch", "Conewise"),
}


@dataclass
class Data:
    model: str  # Hugging Face id
    clean: Tensor  # [prompts, tokens]
    corrupt: Tensor
    answer: Tensor  # [prompts]
    foil: Tensor

    def logit_diff(self, logits: Tensor) -> Tensor:
        """``[cells * prompts, tokens, vocab]`` logits to ``[cells, prompts]`` answer-minus-foil differences."""
        last = logits[:, -1]
        n = len(last) // len(self.answer)
        row = torch.arange(len(last), device=last.device)
        return (last[row, self.answer.repeat(n)] - last[row, self.foil.repeat(n)]).view(n, -1)


class Clock:
    """Lets a contender say when its one-off work is done, so that extrapolation scales only the rest."""

    def __init__(self, wait=None):
        self.wait = wait  # until the GPU has done all that was asked of it
        self.start, self.fixed = self.now(), 0.0

    def now(self) -> float:
        if self.wait:
            self.wait()
        return time.perf_counter()

    def recorded(self) -> None:
        self.fixed = self.now() - self.start


class Contender:
    packages: tuple = ("transformers",)  # whose versions are recorded, besides torch
    always_full = False  # True: one call that is never cut short by the time budget

    def __init__(self, hf, tokenizer, data: Data):
        self.hf, self.data = hf, data
        self.n_layers, self.n_heads = hf.config.num_hidden_layers, hf.config.num_attention_heads

    def variants(self, batch_sizes) -> dict:
        """Ways to run a sweep, as ``name -> f(work, clock)``.  The harness times them and keeps the fastest."""
        raise NotImplementedError


def batches(items: list, size: int):
    return (items[i : i + size] for i in range(0, len(items), size))


def write(x: Tensor, source: Tensor, head, position, n_heads: int, rows=slice(None)) -> None:
    """Patch one cell in place.  A head is an equal slice of the last axis of the output projection's input."""
    where = slice(None) if position is None else position
    if head is None:
        x[rows, where] = source[:, where]
    else:
        width = x.shape[-1] // n_heads
        columns = slice(head * width, (head + 1) * width)
        x[rows, where, columns] = source[:, where, columns]


def create(name: str, hf, tokenizer, data: Data) -> Contender:
    module, cls = REGISTRY[name]
    return getattr(importlib.import_module(f"contenders.{module}"), cls)(hf, tokenizer, data)
