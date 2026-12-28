"""TransformerLens 4: ``TransformerBridge`` and the sweeps in ``transformer_lens.patching``.

``TransformerBridge`` is the model class TransformerLens recommends since 3.0, and the only one since 4.0
(``HookedTransformer`` was removed).  It is used as loaded, without ``enable_compatibility_mode()``, so the
weights are not folded or centred and activations are the same as in the Hugging Face model.

Two variants:
* the built-in ``get_act_patch_*`` functions, which run one forward pass per cell and unembed every position;
* a sweep written with ``run_with_hooks``, several cells per forward pass and ``logits_to_keep=1``.  The
  built-in functions offer neither, but both are open to a user of the public API.

``start_at_layer`` is not used because it saves no work in version 4: the earlier blocks still run.
"""

from __future__ import annotations

from collections import defaultdict
from functools import partial

import pandas as pd
import torch
from transformer_lens import patching
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.utilities import get_act_name

from . import Contender, batches

# workload -> (built-in sweep, activation name, order of its axes)
BUILT_IN = {
    "resid": (patching.get_act_patch_resid_pre, "resid_pre", ("layer", "position")),
    "mlp": (patching.get_act_patch_mlp_out, "mlp_out", ("layer", "position")),
    "z": (patching.get_act_patch_attn_head_out_all_pos, "z", ("layer", "head")),
    "z_pos": (patching.get_act_patch_attn_head_out_by_pos, "z", ("layer", "position", "head")),
}


class TransformerLens(Contender):
    packages = ("transformer-lens", "transformers")

    def __init__(self, hf, tokenizer, data):
        super().__init__(hf, tokenizer, data)
        self.bridge = TransformerBridge.boot_transformers(data.model, hf_model=hf, tokenizer=tokenizer, device=str(hf.device))

    def variants(self, batch_sizes):
        return {"patching.get_act_patch_*": self.built_in} | {
            f"run_with_hooks, {k} cells per forward pass": partial(self.with_hooks, cells_per_batch=k) for k in batch_sizes
        }

    def record(self, activation: str):
        names = {get_act_name(activation, layer) for layer in range(self.n_layers)}
        return self.bridge.run_with_cache(self.data.clean, names_filter=lambda name: name in names)[1]

    @torch.inference_mode()
    def built_in(self, work, clock):
        patch, activation, order = BUILT_IN[work.name]
        cache = self.record(activation)
        clock.recorded()
        metric = lambda logits: self.data.logit_diff(logits)[0]  # noqa: E731
        run = partial(patch, self.bridge, self.data.corrupt, cache, metric, reduce="none")
        if work.is_full:
            grid = run().values
            return (grid.transpose(1, 2) if work.name == "z_pos" else grid).flatten(0, -2)
        named = [dict(zip(("layer", "head", "position"), cell, strict=True)) for cell in work.cells()]
        index = pd.DataFrame([[cell[axis] for axis in order] for cell in named], columns=list(order))
        return run(index_axis_names=None, index_df=index).values

    @torch.inference_mode()
    def with_hooks(self, work, clock, cells_per_batch):
        activation = BUILT_IN[work.name][1]
        cache = self.record(activation)
        clock.recorded()
        prompts, values = len(self.data.corrupt), []
        for batch in batches(work.cells(), cells_per_batch):
            by_layer = defaultdict(list)
            for i, (layer, head, position) in enumerate(batch):
                where = slice(None) if position is None else position
                by_layer[layer].append((slice(i * prompts, (i + 1) * prompts), where, *(() if head is None else (head,))))

            def edit(x, hook, layer):  # x: [rows, positions, d_model] or [rows, positions, heads, d_head]
                source = cache[get_act_name(activation, layer)]
                for rows, *rest in by_layer[layer]:
                    x[(rows, *rest)] = source[(slice(None), *rest)]
                return x

            hooks = [(get_act_name(activation, layer), partial(edit, layer=layer)) for layer in by_layer]
            tokens = self.data.corrupt.repeat(len(batch), 1)
            logits = self.bridge.run_with_hooks(tokens, fwd_hooks=hooks, logits_to_keep=1, use_cache=False)
            values.append(self.data.logit_diff(logits))
        return torch.cat(values)
