"""pyvene 0.1.8: interchange interventions, one ``IntervenableModel`` per layer as in its tutorials.

Three variants:
* the interchange intervention of ``Basic_Intervention.ipynb`` and ``Causal_Tracing.ipynb``: base and source
  prompts are passed for every cell, so every cell costs two forward passes;
* the same with source activations collected once (``CollectIntervention``) and handed over through
  ``source_representations``, both shown in ``pyvene_101.ipynb``: one forward pass per cell;
* that, with several cells of a layer per forward pass.  Unit locations are given per row of the batch, so
  each copy of the prompts can be patched somewhere else.  Cells of different layers cannot share a pass.
"""

from __future__ import annotations

from functools import partial
from itertools import groupby

import pyvene as pv
import torch

from . import Contender, batches

COMPONENT = {"resid_pre": "block_input", "mlp_out": "mlp_output", "z": "head_attention_value_output"}


class Pyvene(Contender):
    packages = ("pyvene", "transformers")

    def __init__(self, hf, tokenizer, data):
        super().__init__(hf, tokenizer, data)
        # pyvene reads the width of a head from config.head_dim, which Qwen2Config does not define.  The model
        # itself was built with this same value, so setting it changes nothing else.
        if not hasattr(hf.config, "head_dim"):
            hf.config.head_dim = hf.config.hidden_size // self.n_heads
        # everything in this dict is passed on to the model's forward
        self.clean = {"input_ids": data.clean, "logits_to_keep": 1, "use_cache": False}
        self.corrupt = {**self.clean, "input_ids": data.corrupt}

    def variants(self, batch_sizes):
        return {
            "interchange, source run for every cell": self.interchange,
            "recorded source, one cell per forward pass": partial(self.recorded, cells_per_batch=1),
        } | {f"recorded source, {k} cells per forward pass": partial(self.recorded, cells_per_batch=k) for k in batch_sizes}

    def intervenable(self, work, layer: int, same_place: bool):
        unit = {"z": "h", "z_pos": "h.pos"}.get(work.name, "pos")
        config = {"layer": layer, "component": COMPONENT[work.site], "unit": unit}
        return self.placed(pv.IntervenableModel(config, model=self.hf, use_fast=same_place))

    def placed(self, model):
        if self.hf.device.type != "cpu":
            model.set_device(self.hf.device)
        return model

    def locations(self, cells: list) -> list:
        """Unit locations for one intervention: one entry per row of the batch, nested for ``h.pos``."""
        prompts = len(self.data.corrupt)
        heads = [[head] for _, head, _ in cells for _ in range(prompts)]
        positions = [[position] for _, _, position in cells for _ in range(prompts)]
        if cells[0][1] is None:
            return [positions]
        return [heads] if cells[0][2] is None else [[heads, positions]]

    @torch.inference_mode()
    def interchange(self, work, clock):
        values = []
        for layer, cells in groupby(work.cells(), key=lambda cell: cell[0]):
            model = self.intervenable(work, layer, same_place=True)
            for cell in cells:
                where = self.locations([cell])
                _, patched = model(self.corrupt, [self.clean], {"sources->base": (where, where)})
                values.append(self.data.logit_diff(patched.logits))
        return torch.cat(values)

    def collect(self, site: str) -> list:
        """Per layer ``[prompts, positions, d_model]``, or ``[prompts, heads, positions, d_head]`` for heads."""
        unit, n = ("h", self.n_heads) if site == "z" else ("pos", self.data.clean.shape[1])
        config = {"component": COMPONENT[site], "unit": unit, "max_number_of_units": n}
        layers = [{"layer": layer, "intervention_type": pv.CollectIntervention, **config} for layer in range(self.n_layers)]
        model = self.placed(pv.IntervenableModel(layers, model=self.hf))
        everywhere = [[list(range(n))] * len(self.data.clean)] * self.n_layers
        return model(self.clean, unit_locations={"base": everywhere})[0][1]

    @torch.inference_mode()
    def recorded(self, work, clock, cells_per_batch):
        source = self.collect(work.site)
        clock.recorded()
        values = []
        for layer, cells in groupby(work.cells(), key=lambda cell: cell[0]):
            model = self.intervenable(work, layer, same_place=cells_per_batch == 1)
            for batch in batches(list(cells), cells_per_batch):
                picked = [source[layer][:, [position if head is None else head]] for _, head, position in batch]
                if work.name == "z_pos":
                    picked = [x[:, :, [position]] for x, (_, _, position) in zip(picked, batch, strict=True)]
                base = {**self.corrupt, "input_ids": self.data.corrupt.repeat(len(batch), 1)}
                _, patched = model(
                    base, unit_locations={"base": self.locations(batch)}, source_representations=torch.cat(picked)
                )
                values.append(self.data.logit_diff(patched.logits))
        return torch.cat(values)
