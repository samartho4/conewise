"""An independent answer to "what would this model have said if one activation had been different?".

One complete forward pass per question, plain PyTorch hooks, and the attention function that the model itself brings
along.  Nothing is imported from conewise, so a mistake there cannot hide in the reference as well.
"""

from __future__ import annotations

import copy
import math
import re
import sys

import torch
from torch import Tensor, nn

ATTENTION = ("self_attn", "attn", "attention", "self_attention")
MLP = ("mlp", "feed_forward", "ffn", "ff", "block_sparse_moe", "feedforward")
MLP_OUTPUT = ("down_proj", "c_proj", "dense_4h_to_h", "fc_out", "fc2", "w2", "wo")


def strengthen(model: nn.Module, seed: int = 0) -> nn.Module:
    """Give a freshly created model larger random weights.

    With the usual initialisation a tiny model is almost linear and patching changes its logits by less than any
    sensible tolerance, so a comparison could not fail.
    """
    embeddings = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            r = torch.randn(p.shape, generator=g)
            if id(p) in embeddings:
                p.copy_(0.7 * r)
            elif p.dim() >= 2:
                p.copy_(1.3 * r / math.sqrt(p.shape[-1]))
            else:
                p.copy_(0.2 * r if name.endswith("bias") else 1 + 0.2 * r)
    return model


def _child(module: nn.Module, names) -> nn.Module | None:
    return next((getattr(module, n) for n in names if isinstance(getattr(module, n, None), nn.Module)), None)


class Reference:
    """Runs a copy of a Hugging Face model and records, or overwrites, its activations."""

    def __init__(self, model: nn.Module, n_layers: int):
        self.model = copy.deepcopy(model)
        for config in (self.model.config, self.model.config.get_text_config()):
            config._attn_implementation = "eager"
        stacks = [m for m in self.model.modules() if isinstance(m, nn.ModuleList) and len(m) == n_layers]
        self.layers = next(s for s in reversed(stacks) if _child(s[0], ATTENTION) is not None)  # text comes after vision
        self.attention = [_child(layer, ATTENTION) for layer in self.layers]
        self.mlp = [_child(layer, MLP) for layer in self.layers]
        for a in self.attention:
            a.reorder_and_upcast_attn = False  # GPT-2 only: the same computation, but around the attention function

    def _mlp_output(self, layer: int) -> nn.Module | None:
        """The projection from neurons to the residual stream.  Routed experts see single tokens and have none."""
        named = self.mlp[layer].named_modules() if self.mlp[layer] is not None else ()
        return next((m for n, m in named if n.rpartition(".")[2] in MLP_OUTPUT and not re.search(r"\bexperts\.\d", n)), None)

    @torch.no_grad()
    def run(self, ids: Tensor, mask: Tensor | None = None, patch: tuple | None = None) -> tuple[Tensor, dict]:
        """Logits and all activations.  ``patch = (site, layer, value, unit, position)`` overwrites one of them first;
        ``None`` as unit or position stands for all."""
        acts, handles = {}, []

        def visit(site: str, layer: int, x: Tensor) -> Tensor:
            if patch and patch[:2] == (site, layer):
                _, _, value, unit, position = patch
                where = tuple(slice(None) if i is None else i for i in (None, position, unit))
                x = x.clone()
                x[where] = value[where]
            acts[site, layer] = x.clone()  # some models go on to change their activations in place
            return x

        def before(site: str, layer: int):
            def hook(_module, args, kwargs):
                if args:
                    return (visit(site, layer, args[0]), *args[1:]), kwargs
                return args, {**kwargs, "hidden_states": visit(site, layer, kwargs["hidden_states"])}

            return hook

        def after(site: str, layer: int):
            def hook(_module, _args, out):
                return (visit(site, layer, out[0]), *out[1:]) if isinstance(out, tuple) else visit(site, layer, out)

            return hook

        code = sys.modules[type(self.attention[0]).__module__]
        original, index = code.eager_attention_forward, {id(a): l for l, a in enumerate(self.attention)}

        def attention(module, *args, **kwargs):
            args, layer = list(args), index.get(id(module))
            q, k, v = (args.pop(0) if args else kwargs.pop(name) for name in ("query", "key", "value"))
            if layer is None:  # for example a vision tower that shares the code
                return original(module, q, k, v, *args, **kwargs)
            q, k, v = (visit(s, layer, x.transpose(1, 2)).transpose(1, 2) for s, x in (("q", q), ("k", k), ("v", v)))
            out, weights = original(module, q, k, v, *args, **kwargs)
            weights = visit("pattern", layer, weights.transpose(1, 2)).transpose(1, 2)
            if patch and patch[:2] == ("pattern", layer):
                out = (weights @ v.repeat_interleave(weights.shape[1] // v.shape[1], 1)).transpose(1, 2).contiguous()
            return visit("z", layer, out), weights

        try:
            code.eager_attention_forward = attention
            for l, layer in enumerate(self.layers):
                handles.append(layer.register_forward_pre_hook(before("resid_pre", l), with_kwargs=True))
                handles.append(self.attention[l].register_forward_hook(after("attn_out", l)))
                if self.mlp[l] is not None:
                    handles.append(self.mlp[l].register_forward_hook(after("mlp_out", l)))
                if self._mlp_output(l) is not None:
                    handles.append(self._mlp_output(l).register_forward_pre_hook(before("mlp_act", l), with_kwargs=True))
            return self.model(input_ids=ids, attention_mask=mask, use_cache=False).logits, acts
        finally:
            code.eager_attention_forward = original
            for h in handles:
                h.remove()
