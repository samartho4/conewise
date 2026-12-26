"""nnsight 0.8: ``TransformersModel`` traces, as in its docs on activation patching and per-head attention.

Two variants, both from ``docs/patterns/activation-patching.md`` and ``docs/patterns/ablation.md``:
* one trace per cell;
* many cells per trace, one ``tracer.invoke`` each, which nnsight joins into a single batched forward pass.

Forward keywords go straight to the model, so ``logits_to_keep=1`` applies here too.  Traces run under
``torch.no_grad()``, as the nnsight docs advise when no gradients are needed.
"""

from __future__ import annotations

from functools import partial

import nnsight
import torch
from nnsight.modeling.transformers import TransformersModel

from . import Contender, batches, write

FORWARD = {"use_cache": False, "logits_to_keep": 1}


class NNsight(Contender):
    packages = ("nnsight", "transformers")

    def __init__(self, hf, tokenizer, data):
        super().__init__(hf, tokenizer, data)
        self.model = TransformersModel(hf, tokenizer=tokenizer, task="text-generation", dispatch=True)
        self.is_gpt2 = hasattr(hf, "transformer")
        self.blocks = self.model.transformer.h if self.is_gpt2 else self.model.model.layers

    def activation(self, site: str, layer: int):
        """The live activation.  Only valid inside a trace."""
        block = self.blocks[layer]
        if site == "resid_pre":
            return block.input
        if site == "mlp_out":
            return block.mlp.output
        return block.attn.c_proj.input if self.is_gpt2 else block.self_attn.o_proj.input

    def variants(self, batch_sizes):
        return {"one trace per cell": self.traces} | {
            f"{k} invokes per trace": partial(self.invokes, invokes_per_trace=k) for k in batch_sizes
        }

    def record(self, site: str) -> list:
        with self.model.trace(self.data.clean, **FORWARD):
            source = nnsight.save([self.activation(site, layer) for layer in range(self.n_layers)])
        return source

    @torch.no_grad()
    def traces(self, work, clock):
        source = self.record(work.site)
        clock.recorded()
        values = []
        for layer, head, position in work.cells():
            with self.model.trace(self.data.corrupt, **FORWARD):
                write(self.activation(work.site, layer), source[layer], head, position, self.n_heads)
                logits = self.model.lm_head.output.save()
            values.append(self.data.logit_diff(logits))
        return torch.cat(values)

    @torch.no_grad()
    def invokes(self, work, clock, invokes_per_trace):
        source = self.record(work.site)
        clock.recorded()
        values = []
        for batch in batches(work.cells(), invokes_per_trace):
            with self.model.trace(**FORWARD) as tracer:
                logits = nnsight.save({})
                for i, (layer, head, position) in enumerate(batch):
                    with tracer.invoke(self.data.corrupt):
                        write(self.activation(work.site, layer), source[layer], head, position, self.n_heads)
                        logits[i] = self.model.lm_head.output
            values += [self.data.logit_diff(logits[i]) for i in range(len(batch))]
        return torch.cat(values)
