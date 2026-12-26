"""Find the parts of a Hugging Face causal language model that the engine needs.

Nothing here is specific to one architecture.  The engine needs a list of decoder layers that are
applied one after another, the attention and MLP module inside each, the final norm, and the output
embedding.  All are located by structure; every result is checked against a real forward pass before
it is trusted (see ``Model.verify``).
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn

ATTN_NAMES = ("self_attn", "attn", "attention", "self_attention")
MLP_NAMES = ("mlp", "feed_forward", "ffn", "ff", "block_sparse_moe", "feedforward")
NORM_NAMES = ("norm", "ln_f", "final_layer_norm", "final_layernorm", "norm_f", "final_norm")
CACHE_NAMES = ("cache", "past_key_values", "past_key_value", "layer_past")


class LayoutError(ValueError):
    """The model does not look like a stack of decoder layers."""


def _text_config(config):
    get = getattr(config, "get_text_config", None)
    return get() if callable(get) else config


def _first(cfg, *names, default=None):
    for n in names:
        v = getattr(cfg, n, None)
        if v is not None:
            return v
    return default


def _child(module: nn.Module, names) -> Optional[str]:
    present = dict(module.named_children())
    return next((n for n in names if n in present), None)


@dataclass
class Layout:
    layers: nn.ModuleList
    attn_name: str
    mlp_name: Optional[str]
    final_norm: nn.Module
    lm_head: nn.Module
    signature: inspect.Signature
    cache_param: Optional[str]
    n_layers: int
    n_heads: int
    d_model: int
    parallel: bool

    @classmethod
    def detect(cls, hf_model: nn.Module) -> "Layout":
        cfg = _text_config(hf_model.config)
        n_layers = _first(cfg, "num_hidden_layers", "n_layer", "num_layers")
        found = None
        for name, mod in hf_model.named_modules():
            if isinstance(mod, nn.ModuleList) and len(mod) and _child(mod[0], ATTN_NAMES):
                if n_layers is None or len(mod) == n_layers:
                    found = (name, mod)
                    break
        if found is None:
            raise LayoutError(
                f"{type(hf_model).__name__}: no list of decoder layers with an attention module named one of {ATTN_NAMES}"
            )
        path, layers = found
        parent = hf_model.get_submodule(path.rpartition(".")[0]) if "." in path else hf_model
        norm = _child(parent, NORM_NAMES)
        if norm is None:
            raise LayoutError(f"{type(parent).__name__}: no final norm named one of {NORM_NAMES}")
        head = hf_model.get_output_embeddings()
        if head is None:
            raise LayoutError(f"{type(hf_model).__name__} has no output embedding; load it as a causal language model")
        sig = inspect.signature(layers[0].forward)
        return cls(
            layers=layers,
            attn_name=_child(layers[0], ATTN_NAMES),
            mlp_name=_child(layers[0], MLP_NAMES),
            final_norm=getattr(parent, norm),
            lm_head=head,
            signature=sig,
            cache_param=next((n for n in CACHE_NAMES if n in sig.parameters), None),
            n_layers=len(layers),
            n_heads=_first(cfg, "num_attention_heads", "n_head"),
            d_model=_first(cfg, "hidden_size", "n_embd", "d_model"),
            parallel=bool(_first(cfg, "use_parallel_residual", "parallel_attn", default=False)),
        )

    def attn(self, layer: int) -> nn.Module:
        return getattr(self.layers[layer], self.attn_name)

    def mlp(self, layer: int) -> nn.Module:
        if self.mlp_name is None:
            raise LayoutError(f"no MLP module named one of {MLP_NAMES} in {type(self.layers[layer]).__name__}")
        return getattr(self.layers[layer], self.mlp_name)

    def mlp_out_proj(self, layer: int) -> nn.Module:
        """The projection that writes MLP neurons back to the residual stream."""
        for mod in reversed(list(self.mlp(layer).modules())):
            w = getattr(mod, "weight", None)
            if isinstance(w, torch.Tensor) and w.dim() == 2:
                out = w.shape[1] if type(mod).__name__ == "Conv1D" else w.shape[0]
                if out == self.d_model:
                    return mod
        raise LayoutError(f"no MLP output projection found in layer {layer}")
