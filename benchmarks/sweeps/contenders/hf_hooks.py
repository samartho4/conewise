"""Plain Hugging Face model with PyTorch forward hooks: what you would write without any library.

``logits_to_keep=1`` skips the unembedding of all positions but the last, and hooks edit in place, so nothing
is copied that does not have to be.  Every cell is still a complete forward pass.
"""

from __future__ import annotations

from collections import defaultdict
from functools import partial

import torch

from . import Contender, batches, write


class OneByOne(Contender):
    """One forward pass per cell.  The reference that all other results are compared with."""

    def __init__(self, hf, tokenizer, data):
        super().__init__(hf, tokenizer, data)
        self.blocks = hf.transformer.h if hasattr(hf, "transformer") else hf.model.layers

    def hook(self, site: str, layer: int, fn):
        """Call ``fn`` on the activation whenever the model computes it."""
        block = self.blocks[layer]
        if site == "mlp_out":
            return block.mlp.register_forward_hook(lambda _module, _args, out: fn(out))
        if site == "z":
            block = block.attn.c_proj if hasattr(block, "attn") else block.self_attn.o_proj
        return block.register_forward_pre_hook(lambda _module, args: fn(args[0]))

    def forward(self, ids):
        return self.data.logit_diff(self.hf(input_ids=ids, use_cache=False, logits_to_keep=1).logits)

    def record(self, site: str) -> dict:
        kept: dict = {}
        handles = [self.hook(site, layer, partial(kept.__setitem__, layer)) for layer in range(self.n_layers)]
        self.forward(self.data.clean)
        for h in handles:
            h.remove()
        return kept

    def variants(self, batch_sizes):
        return {"one forward pass per cell": self.sweep}

    @torch.inference_mode()
    def sweep(self, work, clock):
        source = self.record(work.site)
        clock.recorded()
        values = []
        for layer, head, position in work.cells():
            edit = partial(write, source=source[layer], head=head, position=position, n_heads=self.n_heads)
            handle = self.hook(work.site, layer, edit)
            values.append(self.forward(self.data.corrupt))
            handle.remove()
        return torch.cat(values)


class Batched(OneByOne):
    """Several cells per forward pass: the prompts are repeated and every copy gets its own patch."""

    def variants(self, batch_sizes):
        return {f"{k} cells per forward pass": partial(self.sweep, cells_per_batch=k) for k in batch_sizes}

    @torch.inference_mode()
    def sweep(self, work, clock, cells_per_batch):
        source = self.record(work.site)
        clock.recorded()
        prompts, values = len(self.data.corrupt), []
        for batch in batches(work.cells(), cells_per_batch):
            by_layer = defaultdict(list)
            for i, (layer, head, position) in enumerate(batch):
                by_layer[layer].append((head, position, slice(i * prompts, (i + 1) * prompts)))

            def edit(x, layer):
                for head, position, rows in by_layer[layer]:
                    write(x, source[layer], head, position, self.n_heads, rows)

            handles = [self.hook(work.site, layer, partial(edit, layer=layer)) for layer in by_layer]
            values.append(self.forward(self.data.corrupt.repeat(len(batch), 1)))
            for h in handles:
                h.remove()
        return torch.cat(values)
