"""The replay engine: run a model once, then recompute only what an intervention can change.

An intervention at layer ``l`` and position ``p`` cannot affect earlier layers, and because attention
is causal it cannot affect earlier positions.  Everything outside that *causal cone* is known from
the base run.  The engine replays the model's own decoder layers on the cone only, feeding them the
recorded residual stream, the recorded keys and values of earlier positions, and the arguments the
model itself passed to each layer.  No layer is re-implemented, so results match a full forward pass
up to floating-point rounding.
"""

from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
from torch import Tensor, nn
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from ._layout import Layout, LayoutError, _text_config
from ._names import HEAD_SITES, SITES

__all__ = ["HEAD_SITES", "SITES", "Edit", "Engine", "Run", "Tap"]

_IMPL = "conewise"


# --------------------------------------------------------------------------------------------------
# Visiting activations: one tap that every site goes through
# --------------------------------------------------------------------------------------------------
@dataclass
class Edit:
    """Change activations at one site of one layer, for a set of rows of the running batch.

    ``rows``, ``examples`` and, if given, ``positions`` and ``units`` are parallel index vectors.
    ``positions=None`` means every position; ``units`` is a head or neuron index, ``None`` for the
    whole vector.  ``fn(current, examples, positions, units, window)`` returns the new values.
    """

    site: str
    layer: int
    rows: Tensor
    examples: Tensor
    positions: Optional[Tensor]
    units: Optional[Tensor]
    fn: Callable


@dataclass
class Tap:
    """What to do at each site while layers run: record activations, apply edits, or both."""

    record: frozenset = frozenset()
    keep_grad: bool = False
    layers: Optional[frozenset] = None
    edits: dict = field(default_factory=dict)  # (site, layer) -> [Edit]
    offset: int = 0  # absolute position of the first position in the running batch
    store: dict = field(default_factory=dict)  # (site, layer) -> Tensor
    engine: object = None

    def wants(self, site: str, layer: int) -> bool:
        return (site, layer) in self.edits or (site in self.record and (self.layers is None or layer in self.layers))

    def visit(self, site: str, layer: int, x: Tensor) -> Tensor:
        """``x`` is ``[rows, positions, ...]``; returns it, edited."""
        for e in self.edits.get((site, layer), ()):
            off = 0 if site in ("k", "v") else self.offset  # keys and values always span the whole prompt
            x = _apply(e, x, off)
        if site in self.record and (self.layers is None or layer in self.layers):
            if self.keep_grad and x.requires_grad:
                x.retain_grad()
            self.store[site, layer] = x if self.keep_grad else x.detach().clone()
            if self.keep_grad:
                x = x.clone()  # some models go on to update their activations in place
        return x


def _apply(e: Edit, x: Tensor, off: int) -> Tensor:
    if e.rows is None:  # applies to every row of any batch
        return e.apply(x)
    if e.positions is None:
        window = slice(off, off + x.shape[1])
        sel = (e.rows, slice(None)) if e.units is None else (e.rows, slice(None), e.units)
    else:
        window = None
        sel = (e.rows, e.positions - off) if e.units is None else (e.rows, e.positions - off, e.units)
    new = e.fn(x[sel], e.examples, e.positions, e.units, window)
    x = x.clone() if x.requires_grad or x.is_inference() else x
    x[sel] = new.to(x.dtype)
    return x


class _State(threading.local):
    tap: Optional[Tap] = None


_state = _State()


def _attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """Attention function registered with transformers; every architecture calls it the same way."""
    tap, layer = _state.tap, getattr(module, "layer_idx", None)
    if tap is None or layer is None:
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout, scaling, **kwargs)

    def heads(site, t):
        return tap.visit(site, layer, t.transpose(1, 2)).transpose(1, 2) if tap.wants(site, layer) else t

    query, key, value = heads("q", query), heads("k", key), heads("v", value)
    if tap.wants("pattern", layer) or kwargs.get("softcap") is not None:  # SDPA can do neither
        out = _explicit_attention(tap, layer, module, query, key, value, attention_mask, scaling, **kwargs)
    else:
        out, _ = sdpa_attention_forward(module, query, key, value, attention_mask, dropout, scaling, **kwargs)
    return (tap.visit("z", layer, out) if tap.wants("z", layer) else out), None


def _explicit_attention(tap, layer, module, q, k, v, mask, scaling, softcap=None, position_bias=None, **_):
    rep = getattr(module, "num_key_value_groups", 1)
    if rep > 1:
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
    scores = torch.matmul(q, k.transpose(-1, -2)) * (scaling if scaling is not None else q.shape[-1] ** -0.5)
    if softcap is not None:
        scores = torch.tanh(scores / softcap) * softcap
    if position_bias is not None:
        scores = scores + position_bias
    if mask is None:
        nq, nk = scores.shape[-2:]
        mask = torch.ones(nq, nk, dtype=torch.bool, device=q.device).tril(nk - nq)
    # Not -inf: a padding token may be allowed to look at nothing, and its NaN would spread to real tokens.
    lowest = torch.finfo(scores.dtype).min
    scores = scores.masked_fill(~mask, lowest) if mask.dtype == torch.bool else scores + mask
    pattern = scores.softmax(-1, dtype=torch.float32).to(q.dtype)
    pattern = tap.visit("pattern", layer, pattern.transpose(1, 2)).transpose(1, 2)
    if ("pattern", layer) in tap.edits:
        pattern = pattern.masked_fill(~mask if mask.dtype == torch.bool else mask <= lowest / 2, 0.0)
    return torch.matmul(pattern, v).transpose(1, 2).contiguous()


ALL_ATTENTION_FUNCTIONS.register(_IMPL, _attention)
ALL_MASK_ATTENTION_FUNCTIONS.register(_IMPL, sdpa_mask)


# --------------------------------------------------------------------------------------------------
# Base run
# --------------------------------------------------------------------------------------------------
@dataclass
class Run:
    """Everything recorded from one forward pass that later replays reuse."""

    input_ids: Tensor  # [B, T]
    resid: list  # n_layers + 1 tensors [B, T, d]; the last one enters the final norm
    layer_args: list  # canonical arguments the model passed to each layer
    keys: list  # per layer [B, H_kv, T, d_head]
    values: list
    acts: dict  # (site, layer) -> recorded activations

    @property
    def shape(self):
        return self.input_ids.shape

    def activation(self, site: str, layer: int) -> Tensor:
        if site == "resid_pre":
            return self.resid[layer]
        if site == "resid_post":
            return self.resid[layer + 1]
        try:
            return self.acts[site, layer]
        except KeyError:
            raise KeyError(f"site {site!r} was not recorded at layer {layer}") from None


class _PrefixCache:
    """Hands each attention layer the recorded keys and values of the positions before the cone."""

    is_compileable = False

    def __init__(self, engine: "Engine", run: Run, start: int):
        self.engine, self.run, self.start = engine, run, start
        self.examples: Optional[Tensor] = None

    def update(self, key, value, layer_idx, *args, **kwargs):
        if self.start == 0:
            return key, value
        k = self.run.keys[layer_idx][self.examples, :, : self.start]
        v = self.run.values[layer_idx][self.examples, :, : self.start]
        return torch.cat((k, key), 2), torch.cat((v, value), 2)

    def get_seq_length(self, *args, **kwargs) -> int:
        return self.start

    def __len__(self) -> int:
        return self.engine.layout.n_layers


class Engine:
    """Runs a Hugging Face model under taps, fully or on a cone."""

    def __init__(self, hf_model: nn.Module):
        self.hf = hf_model
        self.layout = Layout.detect(hf_model)
        self.config = _text_config(hf_model.config)
        self._lock = threading.RLock()  # hooks and the attention setting belong to the model, not to a thread

    @property
    def device(self) -> torch.device:
        return self.layout.lm_head.weight.device  # some final norms have no weight (OLMo)

    # ---- contexts ------------------------------------------------------------------------------
    @contextlib.contextmanager
    def tapped(self, tap: Tap):
        """Route every attention call and module boundary through ``tap``."""
        lay = self.layout
        configs = {id(c): c for c in (self.config, *(getattr(lay.attn(l), "config", None) for l in range(lay.n_layers))) if c}
        handles = []

        def on_output(site, layer):
            def hook(_mod, _args, out):
                if isinstance(out, tuple):
                    return (tap.visit(site, layer, out[0]), *out[1:])
                return tap.visit(site, layer, out)

            return hook

        def on_input(site, layer):
            def hook(_mod, args):
                return (tap.visit(site, layer, args[0]), *args[1:])

            return hook

        previous = _state.tap
        if previous is not None and previous.engine is self:
            raise RuntimeError("this model is inside intervene(); leave the block before you run, sweep or intervene again")
        tap.engine = self
        self._lock.acquire()
        saved = [(c, c._attn_implementation) for c in configs.values()]
        try:
            for c, _ in saved:
                c._attn_implementation = _IMPL
            for l in range(lay.n_layers):
                if tap.wants("attn_out", l):
                    handles.append(lay.attn(l).register_forward_hook(on_output("attn_out", l)))
                if tap.wants("mlp_out", l):
                    handles.append(lay.mlp(l).register_forward_hook(on_output("mlp_out", l)))
                if tap.wants("mlp_act", l):
                    handles.append(lay.mlp_out_proj(l).register_forward_pre_hook(on_input("mlp_act", l)))
            _state.tap = tap
            yield tap
        finally:
            _state.tap = previous
            for h in handles:
                h.remove()
            for c, impl in saved:
                c._attn_implementation = impl
            self._lock.release()

    # ---- full forward --------------------------------------------------------------------------
    def run(self, *args, **kwargs) -> Run:
        """Full forward pass that records the residual stream, keys, values and ``record`` sites."""
        with self._lock:
            return self._run(*args, **kwargs)

    def _run(self, input_ids: Tensor, record=(), attention_mask: Optional[Tensor] = None, layers=None, keep_grad=False) -> Run:
        lay = self.layout
        tap = Tap(record=frozenset(record) | {"k", "v"}, keep_grad=keep_grad)
        resid: list = [None] * (lay.n_layers + 1)
        layer_args: list = [None] * lay.n_layers
        handles = []

        def on_layer(l):
            def hook(_mod, args, kwargs):
                bound = lay.signature.bind(*args, **kwargs)
                x = bound.arguments.pop("hidden_states")
                if keep_grad:
                    x.retain_grad()
                resid[l] = x if keep_grad else x.detach()
                layer_args[l] = dict(bound.arguments)

            return hook

        def on_norm(_mod, args):
            if keep_grad:
                args[0].retain_grad()
            resid[lay.n_layers] = args[0] if keep_grad else args[0].detach()

        try:
            for l, mod in enumerate(lay.layers):
                handles.append(mod.register_forward_pre_hook(on_layer(l), with_kwargs=True))
            handles.append(lay.final_norm.register_forward_pre_hook(on_norm))
            with self.tapped(tap):
                self.hf(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, logits_to_keep=1)
        finally:
            for h in handles:
                h.remove()
        silent = [l for l in range(lay.n_layers) if ("k", l) not in tap.store]
        if silent:
            raise LayoutError(
                f"{type(self.hf).__name__}: the attention of layer {silent[0]} does not go through the attention "
                "interface of transformers, so conewise cannot see it"
            )
        keys = [tap.store["k", l].transpose(1, 2) for l in range(lay.n_layers)]
        values = [tap.store["v", l].transpose(1, 2) for l in range(lay.n_layers)]
        return Run(input_ids, resid, layer_args, keys, values, tap.store)

    # ---- replay --------------------------------------------------------------------------------
    def _args_for(self, run: Run, l: int, ex: Tensor, start: int, stop: int, cache) -> dict:
        """The arguments the model gave layer ``l``, restricted to some examples and positions."""
        B, T = run.shape
        out = {}

        def narrow(t: Tensor) -> Tensor:
            """Take positions ``start:stop`` (and rows ``ex``) of a per-position argument."""
            if t.dim() >= 2 and t.shape[1] == T and t.shape[0] in (1, B):
                t = t[:, start:stop]
                return t if t.shape[0] == 1 else t[ex]
            if t.dim() >= 1 and t.shape[0] == T:
                return t[start:stop]
            return t

        for name, v in run.layer_args[l].items():
            if name == self.layout.cache_param:
                continue
            if name == "attention_mask":
                out[name] = self._mask(v, ex, start, stop)
            elif "position" in name and isinstance(v, Tensor):
                out[name] = narrow(v)
            elif "position" in name and isinstance(v, (tuple, list)):
                out[name] = tuple(narrow(t) if isinstance(t, Tensor) else t for t in v)
            elif isinstance(v, dict) and self.layout.signature.parameters[name].kind.name == "VAR_KEYWORD":
                for k2, v2 in v.items():
                    if k2 not in self.layout.signature.parameters:
                        out[k2] = narrow(v2) if "position" in k2 and isinstance(v2, Tensor) else v2
            else:
                out[name] = v
        if self.layout.cache_param is not None:
            out[self.layout.cache_param] = cache
        if "attention_mask" not in out:
            out["attention_mask"] = self._mask(None, ex, start, stop)
        return out

    def _mask(self, m: Optional[Tensor], ex: Tensor, start: int, stop: int) -> Optional[Tensor]:
        if m is not None:
            m = m[:, :, start:stop, :stop]
            return m if m.shape[0] == 1 else m[ex]
        if start == 0 or stop - start == 1:
            return None  # plain causal attention, or a single query that sees everything before it
        return torch.ones(stop - start, stop, dtype=torch.bool, device=self.device).tril(start)[None, None]

    def replay(self, run: Run, examples: Tensor, entry: Tensor, edits: Callable, start: int, stop: int) -> Tensor:
        """Recompute positions ``start:stop`` for a batch of rows, each from its own entry layer on.

        ``examples[r]`` is the base-run example that row ``r`` edits and ``entry[r]`` the first layer it
        changes; rows must be sorted by entry layer.  ``edits(layer, n)`` returns the edits for the first
        ``n`` rows at that layer.  Returns the input of the final norm, ``[rows, stop - start, d]``.
        """
        lay = self.layout
        cache = _PrefixCache(self, run, start)
        n = 0
        counts = torch.bincount(entry, minlength=lay.n_layers + 1).tolist()
        hidden: Optional[Tensor] = None
        for l in range(lay.n_layers + 1):
            if counts[l]:
                new = run.resid[l][examples[n : n + counts[l]], start:stop]
                hidden = new if hidden is None else torch.cat((hidden, new))
                n += counts[l]
            if hidden is None:
                continue
            here = edits(l, n)
            tap = Tap(offset=start)
            for e in here:
                tap.edits.setdefault((e.site, l), []).append(e)
            hidden = tap.visit("resid_pre", l, hidden)
            if l == lay.n_layers:
                break
            ex = cache.examples = examples[:n]
            with self.tapped(tap):
                out = lay.layers[l](hidden, **self._args_for(run, l, ex, start, stop, cache))
            hidden = out[0] if isinstance(out, tuple) else out
        return hidden

    def forward_with(self, input_ids: Tensor, edits: list, attention_mask: Optional[Tensor] = None) -> Tensor:
        """Reference path: a complete forward pass with edits applied, ``[B, T, d]`` before the final norm."""
        with self._lock:
            return self._forward_with(input_ids, edits, attention_mask)

    def _forward_with(self, input_ids: Tensor, edits: list, attention_mask: Optional[Tensor] = None) -> Tensor:
        lay = self.layout
        tap = Tap()
        for e in edits:
            tap.edits.setdefault((e.site, e.layer), []).append(e)
        handles, final = [], {}

        def on_layer(l):
            def hook(_mod, args, kwargs):
                if args:
                    return (tap.visit("resid_pre", l, args[0].clone()), *args[1:]), kwargs
                return args, {**kwargs, "hidden_states": tap.visit("resid_pre", l, kwargs["hidden_states"].clone())}

            return hook

        def on_norm(_mod, args):
            final["x"] = tap.visit("resid_pre", lay.n_layers, args[0].clone())
            return (final["x"], *args[1:])

        try:
            for l, mod in enumerate(lay.layers):
                if tap.wants("resid_pre", l):
                    handles.append(mod.register_forward_pre_hook(on_layer(l), with_kwargs=True))
            handles.append(lay.final_norm.register_forward_pre_hook(on_norm))
            with self.tapped(tap):
                self.hf(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, logits_to_keep=1)
        finally:
            for h in handles:
                h.remove()
        return final["x"]

    # ---- readout -------------------------------------------------------------------------------
    def logits(self, resid: Tensor, tokens: Optional[Tensor] = None) -> Tensor:
        """Logits from the final residual stream ``[N, d]``; only for ``tokens [N, k]`` if given."""
        head, cfg = self.layout.lm_head, self.config
        h = self.layout.final_norm(resid)
        if tokens is None:
            out = head(h)
        else:
            out = torch.einsum("nd,nkd->nk", h, head.weight[tokens].to(h.dtype))
            if getattr(head, "bias", None) is not None:
                out = out + head.bias[tokens].to(h.dtype)
        cap = getattr(cfg, "final_logit_softcapping", None)
        if cap:
            out = torch.tanh(out / cap) * cap
        if getattr(cfg, "logits_scaling", None):
            out = out / cfg.logits_scaling
        if getattr(cfg, "logit_scale", None):
            out = out * cfg.logit_scale
        return out
