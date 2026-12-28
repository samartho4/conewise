"""Edge-level computation graph of a decoder-only transformer, with a fast forward and reverse pass.

A *circuit* is a set of edges ``source component -> destination input``.  To test one, the input of
every destination is rebuilt from its upstream sources, taking each source either from the current
(edited) run or from a counterfactual run::

    x_dst = sum_src  m[src, dst] * a_src  +  (1 - m[src, dst]) * a'_src

``m`` is the edge mask: 1 keeps the edge, 0 replaces it with its counterfactual value.  Sources are
the token embedding, every attention head and every MLP.  Destinations are the query, key and value
input of every head, every MLP input, and the final residual stream.  The index layout is the one
used by EAP-IG and by the Mechanistic Interpretability Benchmark, so masks move between tools as is.

Three ideas make this fast, none of which changes the result:

*Only the active window is computed.*  A prompt and its counterfactual share a prefix.  Attention is
causal, so before the first differing token every activation is identical in both runs whatever the
mask is.  Those positions contribute fixed keys and values and are never recomputed.

*Everything is a difference.*  With ``D[src] = a_src - a'_src`` the mixing step for one block is the
matrix product ``M[:, dst].T @ D`` and its reverse pass is two more.  Each block then only has to map
input differences to output differences, which also means that reduced precision costs an error
relative to the *effect*, not relative to the activation it is a small part of.

*Autograd sees almost nothing.*  Attention and MLP share the form ``norm -> linear -> f -> linear``.
The reverse pass is written out by hand for all of it except the small nonlinear core ``f``.
"""

from __future__ import annotations

import copy
import math
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from functools import cached_property
from threading import Condition
from typing import Callable, NamedTuple, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from torch import Tensor

from .mixing import Mixer, PostNormMixer, Relay

__all__ = ["CompiledCircuit", "EdgeLayout", "EdgeKernel", "PairBatch", "UnsupportedArchitecture", "fast_dtype"]


def fast_dtype(device: Union[str, torch.device] = "cpu") -> torch.dtype:
    """The quickest number format for large matrix products: bfloat16 where the hardware has it (emulated, it is very
    slow), float16 on older GPUs, otherwise float32."""
    kind = torch.device(device).type
    if kind == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    checks = ("_is_amx_tile_supported", "_is_avx512_bf16_supported") if kind == "cpu" else ()
    return torch.bfloat16 if any(getattr(torch.cpu, c, bool)() for c in checks) else torch.float32


class UnsupportedArchitecture(ValueError):
    """The model family has no edge-level kernel."""


# --------------------------------------------------------------------------------------------------
# Index layout
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class EdgeLayout:
    """Maps components to rows (sources) and columns (destinations) of an edge matrix."""

    n_layers: int
    n_heads: int
    parallel: bool = False  # attention and MLP read the same residual stream (GPT-NeoX)

    @property
    def n_src(self) -> int:
        return 1 + self.n_layers * (self.n_heads + 1)

    @property
    def n_dst(self) -> int:
        return self.n_layers * (3 * self.n_heads + 1) + 1

    def attn_src(self, layer: int) -> slice:
        i = 1 + layer * (self.n_heads + 1)
        return slice(i, i + self.n_heads)

    def mlp_src(self, layer: int) -> slice:
        i = 1 + layer * (self.n_heads + 1) + self.n_heads
        return slice(i, i + 1)

    def attn_dst(self, layer: int) -> slice:
        i = layer * (3 * self.n_heads + 1)
        return slice(i, i + 3 * self.n_heads)

    def mlp_dst(self, layer: int) -> slice:
        i = layer * (3 * self.n_heads + 1) + 3 * self.n_heads
        return slice(i, i + 1)

    def upstream_of_attn(self, layer: int) -> int:
        """Number of sources that feed the attention inputs of ``layer`` (they are the first rows)."""
        return 1 + layer * (self.n_heads + 1)

    def upstream_of_mlp(self, layer: int) -> int:
        n = 1 + layer * (self.n_heads + 1)
        return n if self.parallel else n + self.n_heads

    @cached_property
    def real(self) -> Tensor:
        """Boolean ``[n_src, n_dst]``: which entries are edges of the graph."""
        r = torch.zeros(self.n_src, self.n_dst, dtype=torch.bool)
        for l in range(self.n_layers):
            r[: self.upstream_of_attn(l), self.attn_dst(l)] = True
            r[: self.upstream_of_mlp(l), self.mlp_dst(l)] = True
        r[:, -1] = True
        return r

    @cached_property
    def n_edges(self) -> int:
        return int(self.real.sum())

    @cached_property
    def src_names(self) -> list[str]:
        out = ["input"]
        for l in range(self.n_layers):
            out += [f"a{l}.h{h}" for h in range(self.n_heads)] + [f"m{l}"]
        return out

    @cached_property
    def dst_names(self) -> list[str]:
        out = []
        for l in range(self.n_layers):
            out += [f"a{l}.h{h}<{c}>" for c in "qkv" for h in range(self.n_heads)] + [f"m{l}"]
        return out + ["logits"]

    @cached_property
    def src_to_dst(self) -> Tensor:
        """Boolean ``[n_src, n_dst]``: destination column belongs to the component of the source row."""
        r = torch.zeros(self.n_src, self.n_dst, dtype=torch.bool)
        for l in range(self.n_layers):
            s, d = self.attn_src(l).start, self.attn_dst(l).start
            for h in range(self.n_heads):
                r[s + h, [d + h, d + self.n_heads + h, d + 2 * self.n_heads + h]] = True
            r[self.mlp_src(l).start, self.mlp_dst(l).start] = True
        return r

    def prune(self, mask: Tensor) -> Tensor:
        """Drop edges that cannot matter: their source has no input, or their target has no output.

        Removing them never changes the circuit's behaviour, because a component whose every input is
        counterfactual already produces its counterfactual output.
        """
        m = mask.bool() & self.real
        own = self.src_to_dst
        while True:
            alive = m.any(1) & (own & m.any(0)).any(1)
            alive[0] = m[0].any()
            dst_ok = (own & alive[:, None]).any(0)
            dst_ok[-1] = True
            new = m & alive[:, None] & dst_ok[None, :]
            if torch.equal(new, m):
                return m
            m = new


# --------------------------------------------------------------------------------------------------
# Weights: every block is  norm -> linear -> core -> linear
# --------------------------------------------------------------------------------------------------
@dataclass
class _Block:
    kind: str  # "attn" or "mlp"
    centered: bool  # LayerNorm subtracts the mean, RMSNorm does not
    eps: float
    W_in: Tensor  # [R, d, e] with norm gain (and centering) folded in; R = 3H for attention, 1 for MLP
    b_in: Tensor  # [R, 1, e]
    W_out: Tensor  # [S, f, d]; S = H for attention, 1 for MLP
    b_out: Optional[Tensor]
    core: Optional[Callable]  # attention: query/key norms, if any; MLP: activation
    post: Optional[Tensor] = None  # [d] gain of an RMSNorm on the block's output (Gemma 2)
    scale: Optional[float] = None  # attention scores are multiplied by this; default 1 / sqrt(head size)
    softcap: Optional[float] = None  # attention scores s become softcap * tanh(s / softcap)


class _FinalNorm(NamedTuple):
    centered: bool
    weight: Tensor
    bias: Optional[Tensor]
    eps: float

    def __call__(self, x: Tensor) -> Tensor:
        if self.centered:
            return F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def _make_block(dtype, kind, norm: _FinalNorm, W_in, b_in, W_out, b_out, core, **more) -> _Block:
    W = W_in * norm.weight[None, :, None]
    b = torch.zeros(W.shape[0], 1, W.shape[2], dtype=W.dtype, device=W.device) if b_in is None else b_in.clone()
    if norm.bias is not None:
        b = b + torch.einsum("d,rde->re", norm.bias, W_in)[:, None]
    if norm.centered:
        W = W - W.mean(1, keepdim=True)  # (x - mean(x)) @ W == x @ (W - row mean of W)
    W = W.contiguous().to(dtype)
    if W.device.type == "cuda":  # side by side in memory, so that the counterfactual run can use all of them as one matrix
        W = W.transpose(0, 1).contiguous().transpose(0, 1)
    return _Block(kind, norm.centered, norm.eps, W, b, W_out.contiguous().to(dtype), b_out, core, **more)


def _split(w: Tensor, n: int) -> Tensor:
    """``[d, n*e] -> [n, d, e]``"""
    d, m = w.shape
    return w.reshape(d, n, m // n).permute(1, 0, 2).contiguous()


def _act(name: str) -> Callable[[Tensor], Tensor]:
    table = {
        "gelu_new": lambda x: F.gelu(x, approximate="tanh"),
        "gelu_pytorch_tanh": lambda x: F.gelu(x, approximate="tanh"),
        "gelu_fast": lambda x: F.gelu(x, approximate="tanh"),
        "gelu": F.gelu,
        "silu": F.silu,
        "swish": F.silu,
        "relu": F.relu,
    }
    if name not in table:
        raise UnsupportedArchitecture(f"activation {name!r} is not supported by the edge kernel")
    return table[name]


def _gated(act):
    def f(h):
        gate, up = h.chunk(2, -1)
        return act(gate) * up

    return f


# --------------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PairBatch:
    """Clean prompts, their counterfactuals, and which position and tokens the metric reads."""

    clean: Tensor  # [N, T] token ids, right-padded
    corrupt: Tensor  # [N, T]
    last: Tensor  # [N] index of the position whose next-token logits are read
    answers: Tensor  # [N, 2] token ids: (correct, incorrect)
    kind: Optional[Tensor] = None  # [N] optional: which kind of prompt each one is, for example its template

    def __len__(self) -> int:
        return self.clean.shape[0]

    def take(self, idx) -> "PairBatch":
        last = self.last[idx]
        t = int(last.max()) + 1
        kind = None if self.kind is None else self.kind[idx]
        return PairBatch(self.clean[idx, :t], self.corrupt[idx, :t], last, self.answers[idx], kind)

    def to(self, device) -> "PairBatch":
        fields = (self.clean, self.corrupt, self.last, self.answers, self.kind)
        return PairBatch(*(None if t is None else t.to(device) for t in fields))

    @cached_property
    def window(self) -> Tensor:
        """Per example, the number of positions from the first differing token to the read position."""
        T = self.clean.shape[1]
        pos = torch.arange(T, device=self.clean.device)
        diff = (self.clean != self.corrupt) & (pos[None] <= self.last[:, None])
        first = torch.where(diff.any(1), diff.int().argmax(1), self.last)
        return self.last - first + 1

    def order(self) -> Tensor:
        """Example order that puts similar windows (then similar lengths) next to each other."""
        return torch.argsort(self.window * 100_000 + self.last, stable=True)


class _BlockBase(NamedTuple):
    x: Tensor  # [NW, d] block input in the counterfactual run
    sq: Tensor  # [NW] sum of squares of x
    mu: Tensor  # [NW] mean of x
    y: Tensor  # [R, NW, e] after norm + linear
    o: Optional[Tensor]  # [S, NW, f] after the core; None for the MLP (cheap to recompute)
    s: Tensor  # [NW, 1] inverse norm
    raw: Optional[Tensor] = None  # [NW, d] block output before its post-norm, if it has one
    raw_s: Optional[Tensor] = None  # [NW, 1] inverse norm of that


class Base(NamedTuple):
    """The counterfactual run, restricted to the active window."""

    N: int
    W: int
    d0: Tensor  # [NW*d] embedding difference
    attn: list
    mlp: list
    prefix: list  # per layer (keys, values) of the shared prefix, [H, N, P, dh]
    rope: list  # per part of the model
    attn_mask: list  # per part of the model, [N, W, P + W]
    final: Tensor  # [NW, d]


# --------------------------------------------------------------------------------------------------
# Kernel
# --------------------------------------------------------------------------------------------------
class EdgeKernel:
    """Edge-level forward and reverse pass for one Hugging Face causal language model.

    >>> kernel = EdgeKernel.from_hf(model)
    >>> kernel.layout.n_edges                        # 32,491 for GPT-2 small
    >>> kernel.score(mask, batch)                    # logit difference of the circuit, per example
    >>> value, grad, logits = kernel.value_and_grad(mask, batch)

    ``dtype=torch.bfloat16`` stores the weights and runs the large matrix products in bfloat16.  Use
    it for search; use the default ``torch.float32`` for numbers you report.

    A model that is too large for one GPU can be split: ``device=["cuda:0", "cuda:1"]`` gives each half of the layers.
    """

    FAMILIES = ("gpt2", "llama", "mistral", "qwen2", "qwen3", "gemma2", "gpt_neox")

    def __init__(self, layout, attn, mlp, embed, pos, rotary, final_norm, unembed, unembed_bias, dtype,
                 embed_scale: float = 1.0, logit_cap: Optional[float] = None, part: Optional[list] = None):  # fmt: skip
        self.layout: EdgeLayout = layout
        self.attn: list[_Block] = attn
        self.mlp: list[_Block] = mlp
        self.W_E, self.W_pos, self.rotary = embed, pos, rotary
        self.final_norm, self.W_U, self.b_U = final_norm, unembed, unembed_bias
        self.embed_scale, self.logit_cap = embed_scale, logit_cap
        self.d_model = embed.shape[1]
        self.device = embed.device  # where prompts, masks and gradients are
        self.part: list[int] = part or [0] * layout.n_layers  # of every layer; a large model may be split over several GPUs
        self.places = [attn[self.part.index(p)].W_in.device for p in range(self.part[-1] + 1)]  # the device of every part
        self.dtype = torch.float32  # nonlinear cores, norms and results
        self.lo = dtype  # weights and large matrix products
        self.cache_bytes = 24 * 2**20  # a micro-batch keeps its activation matrix below this size on CPU
        self.gpu_share = 0.85  # and plans with this share of the free memory on a GPU
        self.copy_weights = self.device.type != "cuda"  # compiled circuits keep the weights they use; too much for a GPU
        self.split_batches = self.device.type == "cuda"  # a training batch may be too large for one pass
        self.joint = self.device.type == "cuda" and attn[0].post is None  # see _inputs; it changes the order of the sums
        self.together = 4 if self.joint else 1  # layers that read together from all layers below them; needs ``joint``
        self.keep_inputs = not self.joint  # for the reverse pass; else it computes them again, which needs half the memory
        self.passes = len(self.places) if self.device.type == "cuda" else 1  # that :meth:`each` runs at the same time
        self._workers: Optional[ThreadPoolExecutor] = None

    # ---- construction --------------------------------------------------------------------------
    @classmethod
    def supports(cls, hf_model) -> bool:
        return getattr(hf_model.config, "model_type", None) in cls.FAMILIES

    @classmethod
    @torch.no_grad()
    def from_hf(cls, hf_model, dtype: torch.dtype = torch.float32, device=None) -> EdgeKernel:
        """``device``: where the kernel goes, or a list of devices that share the layers; default: where the model is.

        Leaving a large model on the CPU saves GPU memory: its weights are copied one block at a time.
        """
        cfg = hf_model.config
        kind, n = cfg.model_type, cfg.num_hidden_layers
        places = (
            [next(hf_model.parameters()).device]
            if device is None
            else device
            if isinstance(device, (list, tuple))
            else [device]
        )
        places = [torch.device(p) for p in places][:n]
        if kind == "gemma2" and len(places) > 1:
            raise UnsupportedArchitecture("Gemma 2 cannot be split over several devices")
        part = [i * len(places) // n for i in range(n)]
        here = places[0]  # the device of the layer that is being copied

        def T_(x):
            return None if x is None else x.detach().to(here).float()

        def layers(blocks):
            nonlocal here
            for i, b in enumerate(blocks):
                here = places[part[i]]
                yield b

        def tokens(embed, unembed):
            """Embedding on the first device and unembedding on the last, stored once if they are the same."""
            a = embed.detach().to(places[0])
            return a, a if unembed is embed and places[-1] == places[0] else unembed.detach().to(places[-1])

        def moved(rotary):
            return rotary if next(rotary.buffers()).device == places[0] else copy.deepcopy(rotary).to(places[0])

        def ln(n):
            return _FinalNorm(True, T_(n.weight), T_(n.bias), n.eps)

        def rms(n):
            if kind == "gemma2" and n is not None:  # stores the gain minus one
                return _FinalNorm(False, 1 + T_(n.weight), None, n.eps)
            return None if n is None else _FinalNorm(False, T_(n.weight), None, n.variance_epsilon)

        attn, mlp = [], []
        if kind == "gpt2":
            tr, H = hf_model.transformer, cfg.n_head
            if cfg.scale_attn_by_inverse_layer_idx or not cfg.scale_attn_weights:
                raise UnsupportedArchitecture("GPT-2 variants with rescaled attention are not supported")
            for b in layers(tr.h):
                w = torch.cat([_split(p, H) for p in T_(b.attn.c_attn.weight).split(cfg.n_embd, dim=1)])
                bias = T_(b.attn.c_attn.bias).reshape(3 * H, 1, -1)
                wo = T_(b.attn.c_proj.weight).reshape(H, -1, cfg.n_embd)
                attn.append(_make_block(dtype, "attn", ln(b.ln_1), w, bias, wo, T_(b.attn.c_proj.bias), None))
                mlp.append(
                    _make_block(dtype, "mlp", ln(b.ln_2), T_(b.mlp.c_fc.weight)[None], T_(b.mlp.c_fc.bias)[None, None],
                                T_(b.mlp.c_proj.weight)[None], T_(b.mlp.c_proj.bias), _act(cfg.activation_function))
                )  # fmt: skip
            embed, unembed = tokens(tr.wte.weight, hf_model.lm_head.weight)
            return cls(EdgeLayout(cfg.n_layer, H), attn, mlp, embed, tr.wpe.weight.detach().to(places[0]).float(), None,
                       ln(tr.ln_f), unembed, None, dtype, part=part)  # fmt: skip

        if kind in ("llama", "mistral", "qwen2", "qwen3", "gemma2"):
            tr, H, KV = hf_model.model, cfg.num_attention_heads, cfg.num_key_value_heads
            rep = H // KV
            if "sliding_attention" in (getattr(cfg, "layer_types", None) or ()) or (
                kind == "mistral" and getattr(cfg, "sliding_window", None)
            ):
                if (getattr(cfg, "sliding_window", None) or 0) < 4096:
                    raise UnsupportedArchitecture("short sliding-window attention is not supported by the edge kernel")
            scores, cap = {}, None
            if kind == "gemma2":
                scores, cap = (
                    {"scale": cfg.query_pre_attn_scalar**-0.5, "softcap": cfg.attn_logit_softcapping},
                    cfg.final_logit_softcapping,
                )
            for b in layers(tr.layers):
                a, m = b.self_attn, b.mlp
                norms = [b.input_layernorm, None, b.post_attention_layernorm, None]
                if kind == "gemma2":
                    norms = [
                        b.input_layernorm,
                        b.post_attention_layernorm,
                        b.pre_feedforward_layernorm,
                        b.post_feedforward_layernorm,
                    ]
                pre_attn, post_attn, pre_mlp, post_mlp = map(rms, norms)
                post_attn, post_mlp = (None if n is None else n.weight for n in (post_attn, post_mlp))

                def pack(linear, n, r):
                    w = _split(T_(linear.weight).t(), n).repeat_interleave(r, 0)
                    v = torch.zeros(n * w.shape[2], device=here) if linear.bias is None else T_(linear.bias)
                    return w, v.reshape(n, 1, -1).repeat_interleave(r, 0)

                parts = [pack(a.q_proj, H, 1), pack(a.k_proj, KV, rep), pack(a.v_proj, KV, rep)]
                w, bias = (torch.cat(t) for t in zip(*parts))
                wo = T_(a.o_proj.weight).t().reshape(H, -1, cfg.hidden_size)
                qk = (rms(getattr(a, "q_norm", None)), rms(getattr(a, "k_norm", None)))
                attn.append(_make_block(dtype, "attn", pre_attn, w, bias, wo, T_(a.o_proj.bias),
                                        qk if qk[0] is not None else None, post=post_attn, **scores))  # fmt: skip
                win = torch.cat([T_(m.gate_proj.weight), T_(m.up_proj.weight)]).t()[None]
                bin_ = None if m.gate_proj.bias is None else torch.cat([T_(m.gate_proj.bias), T_(m.up_proj.bias)])[None, None]
                wout = T_(m.down_proj.weight).t()[None]
                act = cfg.hidden_activation if kind == "gemma2" else cfg.hidden_act
                mlp.append(_make_block(dtype, "mlp", pre_mlp, win, bin_, wout, T_(m.down_proj.bias), _gated(_act(act)),
                                       post=post_mlp))  # fmt: skip
            embed, unembed = tokens(tr.embed_tokens.weight, hf_model.lm_head.weight)
            return cls(EdgeLayout(cfg.num_hidden_layers, H), attn, mlp, embed, None, moved(tr.rotary_emb),
                       rms(tr.norm), unembed, T_(hf_model.lm_head.bias), dtype,
                       cfg.hidden_size**0.5 if kind == "gemma2" else 1.0, cap, part)  # fmt: skip

        if kind == "gpt_neox":
            tr, H, d = hf_model.gpt_neox, cfg.num_attention_heads, cfg.hidden_size
            for b in layers(tr.layers):
                a, m = b.attention, b.mlp
                w = T_(a.query_key_value.weight).reshape(H, 3, d // H, d).permute(1, 0, 3, 2).reshape(3 * H, d, d // H)
                bias = a.query_key_value.bias
                bias = None if bias is None else T_(bias).reshape(H, 3, d // H).permute(1, 0, 2).reshape(3 * H, 1, d // H)
                wo = T_(a.dense.weight).t().reshape(H, d // H, d)
                attn.append(_make_block(dtype, "attn", ln(b.input_layernorm), w, bias, wo, T_(a.dense.bias), None))
                mlp.append(_make_block(dtype, "mlp", ln(b.post_attention_layernorm), T_(m.dense_h_to_4h.weight).t()[None],
                                       T_(m.dense_h_to_4h.bias)[None, None], T_(m.dense_4h_to_h.weight).t()[None],
                                       T_(m.dense_4h_to_h.bias), _act(cfg.hidden_act)))  # fmt: skip
            layout = EdgeLayout(cfg.num_hidden_layers, H, bool(cfg.use_parallel_residual))
            embed, unembed = tokens(tr.embed_in.weight, hf_model.get_output_embeddings().weight)
            return cls(layout, attn, mlp, embed, None, moved(tr.rotary_emb), ln(tr.final_layer_norm), unembed, None, dtype,
                       part=part)  # fmt: skip
        raise UnsupportedArchitecture(f"no edge kernel for model_type={kind!r}; supported: {', '.join(cls.FAMILIES)}")

    # ---- cores ---------------------------------------------------------------------------------
    @staticmethod
    def _rotate(x: Tensor, rope) -> Tensor:
        cos, sin = rope
        r = cos.shape[-1]
        y, rest = (x, None) if r == x.shape[-1] else (x[..., :r], x[..., r:])
        a, b = y.chunk(2, -1)
        y = y * cos + torch.cat((-b, a), -1) * sin
        return y if rest is None else torch.cat((y, rest), -1)

    def _attend(self, blk: _Block, y: Tensor, N: int, W: int, rope, prefix=None, mask=None) -> Tensor:
        """Attention core: ``[3H, N*W, dh] -> [H, N*W, dh]`` for however many heads ``y`` holds."""
        H = y.shape[0] // 3
        q, k, v = (t.view(H, N, W, -1) for t in y.split(H))
        if blk.core is not None:
            q, k = blk.core[0](q), blk.core[1](k)
        if rope is not None:
            q, k = self._rotate(q, rope), self._rotate(k, rope)
        if prefix is not None:
            k, v = torch.cat((prefix[0], k), 2), torch.cat((prefix[1], v), 2)
        if blk.softcap is not None:
            a = q @ k.transpose(-1, -2) * blk.scale
            a = blk.softcap * torch.tanh(a / blk.softcap)
            mask = torch.ones(W, W, dtype=torch.bool, device=q.device).tril() if mask is None else mask
            z = a.masked_fill(~mask, -torch.inf).softmax(-1) @ v
        elif mask is not None:  # also without a prefix: shorter prompts have empty slots at the start of the window
            z = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            z = F.scaled_dot_product_attention(q, k, v, is_causal=W > 1)
        return z.reshape(H, N * W, -1)

    @staticmethod
    def _norm_stats(blk: _Block, sq: Tensor, mu: Tensor, d: int) -> Tensor:
        var = sq / d - mu * mu if blk.centered else sq / d
        return torch.rsqrt(var + blk.eps)

    # ---- counterfactual run --------------------------------------------------------------------
    @torch.no_grad()
    def prepare(self, batch: PairBatch) -> Base:
        """Run the counterfactual prompts once and keep what the active window needs."""
        lay, d, H = self.layout, self.d_model, self.layout.n_heads
        N, T = batch.corrupt.shape
        W = int(batch.window.max())
        P = T - W
        dev = self.device
        end = batch.last + 1
        pos = end[:, None] - W + torch.arange(W, device=dev)[None]  # [N, W] absolute position of window slot
        ok = pos >= 0
        gather = (torch.arange(N, device=dev)[:, None] * T + pos.clamp(min=0)).reshape(-1)
        ppos = end[:, None] - W - P + torch.arange(P, device=dev)[None]  # [N, P] shared prefix
        pok = ppos >= 0
        pgather = (torch.arange(N, device=dev)[:, None] * T + ppos.clamp(min=0)).reshape(-1)
        causal = torch.ones(W, W, dtype=torch.bool, device=dev).tril()
        mask = torch.cat((pok[:, None].expand(N, W, P), causal[None] & ok[:, None]), 2)
        mask[..., P:] |= torch.eye(W, dtype=torch.bool, device=dev)  # never an empty row

        rope_full = rope_win = None
        if self.rotary is not None:
            cos, sin = self.rotary(torch.zeros(1, dtype=self.dtype, device=dev), torch.arange(T, device=dev)[None])
            rope_full = (cos[0].to(self.dtype), sin[0].to(self.dtype))
            rope_win = tuple(t[pos.clamp(min=0)] for t in rope_full)  # [N, W, r]

        e = self.W_E[batch.corrupt].to(self.dtype) * self.embed_scale
        d0 = self.W_E[batch.clean].to(self.dtype).reshape(N * T, d)[gather] * self.embed_scale - e.reshape(N * T, d)[gather]
        d0 *= ok.reshape(-1, 1)
        x = (e if self.W_pos is None else e + self.W_pos[:T]).reshape(N * T, d)
        attn, mlp, prefix = [], [], []

        def run(blk: _Block, x: Tensor):
            """All destinations of a block read the same input here, so one matrix product serves all."""
            sq, mu = (x * x).sum(-1), x.mean(-1)
            s = self._norm_stats(blk, sq, mu, d)[:, None]
            R, _, e = blk.W_in.shape
            p = torch.mm((x * s).to(self.lo), blk.W_in.transpose(0, 1).reshape(d, R * e)).to(self.dtype)
            return p.view(-1, R, e).transpose(0, 1).add(blk.b_in), sq, mu, s

        def project_out(blk: _Block, o: Tensor) -> Tensor:
            S, NT, f = o.shape
            a = torch.mm(o.transpose(0, 1).reshape(NT, S * f).to(self.lo), blk.W_out.reshape(S * f, d)).to(self.dtype)
            return a if blk.b_out is None else a.add_(blk.b_out)

        def emit(blk: _Block, o: Tensor):
            """What the block adds to the residual stream, and its output and norm before the post-norm."""
            raw = project_out(blk, o)
            if blk.post is None:
                return raw, None, None
            r = torch.rsqrt((raw * raw).mean(-1, keepdim=True) + blk.eps)
            return raw * r * blk.post, raw[gather], r[gather]

        ropes, masks, part = [rope_win], [mask], 0
        for l in range(lay.n_layers):
            blk = self.attn[l]
            if self.part[l] != part:  # on to the next device
                part, dev = self.part[l], self.places[self.part[l]]
                x, gather, pgather = x.to(dev), gather.to(dev), pgather.to(dev)
                rope_full, rope_win = (None if t is None else tuple(u.to(dev) for u in t) for t in (rope_full, rope_win))
                ropes.append(rope_win)
                masks.append(mask.to(dev))
            y, sq, mu, s = run(blk, x)
            z = self._attend(blk, y, N, T, rope_full)
            out, *raw = emit(blk, z)
            attn.append(_BlockBase(x[gather], sq[gather], mu[gather], y[:, gather], z[:, gather], s[gather], *raw))
            k, v = y[H : 2 * H], y[2 * H :]
            if P:
                kp = k if blk.core is None else blk.core[1](k)
                if rope_full is not None:
                    kp = self._rotate(kp.view(H, N, T, -1), rope_full).reshape(H, N * T, -1)
                prefix.append((kp[:, pgather].view(H, N, P, -1), v[:, pgather].view(H, N, P, -1)))
            else:
                prefix.append(None)
            x1 = x + out
            blk, x_in = self.mlp[l], (x if lay.parallel else x1)
            y, sq, mu, s = run(blk, x_in)
            out, *raw = emit(blk, blk.core(y))
            mlp.append(_BlockBase(x_in[gather], sq[gather], mu[gather], y[:, gather], None, s[gather], *raw))
            x = x1 + out
        return Base(N, W, d0.reshape(-1).to(self.lo), attn, mlp, prefix, ropes, masks, x[gather])

    # ---- circuit run ---------------------------------------------------------------------------
    def _readout(self, final: Tensor, batch: PairBatch, W: int) -> Tensor:
        """Logits of the two answer tokens at the read position, ``[N, 2]``."""
        h, answers = self.final_norm(final.view(len(batch), W, -1)[:, -1]), batch.answers.to(final.device)
        out = torch.einsum("nd,nad->na", h, self.W_U[answers].to(self.dtype))
        out = out if self.b_U is None else out + self.b_U[answers]
        return out if self.logit_cap is None else self.logit_cap * torch.tanh(out / self.logit_cap)

    def _row_chunks(self, R: int, NW: int):
        """Split rows so that one full-precision chunk of ``[rows, NW, d]`` stays in cache, or takes little GPU memory."""
        step = max(1, 2 ** (20 if self.device.type == "cpu" else 28) // (NW * self.d_model * 4))
        return [slice(i, min(i + step, R)) for i in range(0, R, step)]

    def _half(self, blk: _Block) -> bool:
        """Whether norms are computed in float16, which has 11 bits: much less memory to move.  bfloat16 has only 8."""
        return self.lo == torch.float16 and not blk.centered

    def _block_in(self, blk: _Block, bb: _BlockBase, delta: Tensor):
        """Input difference ``[R, NW, d]`` -> (inverse norm, mean, output of norm + linear).

        In half precision, ``delta`` holds the input itself afterwards, which is what the reverse pass needs.
        """
        d, (R, NW), mu = self.d_model, delta.shape[:2], None
        p = torch.bmm(delta, blk.W_in).to(self.dtype)
        if self._half(blk):  # add first, then square: the other way round, one huge activation drowns all others
            sq = torch.linalg.vector_norm(delta.add_(bb.x.to(self.lo)), dim=-1).to(self.dtype).square_()
        else:
            sq, two_x = torch.empty(R, NW, dtype=self.dtype, device=delta.device), bb.x + bb.x
            mu = torch.empty_like(sq) if blk.centered else None
            for r in self._row_chunks(R, NW):
                f = delta[r].to(self.dtype, copy=True)
                if mu is not None:
                    torch.mean(f, -1, out=mu[r])
                torch.sum(f.mul_(f + two_x), -1, out=sq[r])
            sq += bb.sq
        if mu is not None:
            mu += bb.mu
        s = self._norm_stats(blk, sq, mu if mu is not None else 0.0, d)[..., None]
        y = p.mul_(s).add_(bb.y).add_((bb.y - blk.b_in).mul_(s / bb.s - 1))
        return s, mu, y

    def _block(self, l: int, kind: str, base: Base):
        lay = self.layout
        if kind == "attn":
            return self.attn[l], base.attn[l], lay.upstream_of_attn(l), lay.attn_dst(l), lay.attn_src(l)
        return self.mlp[l], base.mlp[l], lay.upstream_of_mlp(l), lay.mlp_dst(l), lay.mlp_src(l)

    def _mixer(self, base: Base, rows: Sequence[int], heads: Sequence[tuple[int, slice]]):
        """``rows``: how many sources every part of the model can see; ``heads``: for every attention layer in use, its rows."""
        size = (base.N * base.W, self.d_model, base.N, self.dtype, self.lo)
        if self.attn[0].post is not None:
            layers = [(r, self.attn[l], base.attn[l]) for l, r in heads]
            return PostNormMixer(rows[0], *size, self.device, layers=layers, eps=self.attn[0].eps)
        mixers = [Mixer(n, *size, place) for n, place in zip(rows, self.places)]
        return mixers[0] if len(mixers) == 1 else Relay(mixers)

    def _rows(self) -> list[int]:
        """Number of sources up to the end of every part."""
        ends = [self.layout.upstream_of_attn(l) for l in range(1, len(self.part)) if self.part[l] != self.part[l - 1]]
        return [*ends, self.layout.n_src]

    def _groups(self) -> list[tuple[int, int]]:
        """Layers that read together, as (first, last + 1).  All layers of a group are on one device."""
        out: list[tuple[int, int]] = []
        for l in range(self.layout.n_layers):
            if out and l - out[-1][0] < self.together and self.part[l] == self.part[l - 1]:
                out[-1] = (out[-1][0], l + 1)
            else:
                out.append((l, l + 1))
        return out

    def _dst(self, l0: int, l1: int) -> slice:
        """All destinations in the layers from ``l0`` to ``l1 - 1``."""
        return slice(self.layout.attn_dst(l0).start, self.layout.mlp_dst(l1 - 1).stop)

    def _ahead(self, mix: Mixer, M: Tensor, l0: int, l1: int) -> Optional[Tensor]:
        """What a group of layers reads from the layers below it, ``[destinations, NW, d]``."""
        return mix.read(M[: self.layout.upstream_of_attn(l0), self._dst(l0, l1)].t()) if self.joint else None

    def _inputs(self, mix: Mixer, M: Tensor, l: int, l0: int, ahead: Optional[Tensor]):
        """Input differences of the heads of a layer and, when their outputs are known, of its MLP.

        Going through the outputs of all components below takes long, however few destinations read them.  With
        ``joint``, a group of layers does it once, for all heads and MLPs (``ahead``, which is used up).  Only what
        the layers of the group, which starts with ``l0``, get from each other comes later.
        """
        lay, heads, mlp = self.layout, self.layout.attn_dst(l), self.layout.mlp_dst(l)
        own, up, below = lay.attn_src(l), lay.upstream_of_attn(l), lay.upstream_of_attn(l0)
        if self.joint:
            dst, first = self._dst(l, l + 1), self._dst(l0, l0 + 1).start
            both = ahead[dst.start - first : dst.stop - first]
            if l > l0:
                mix.read(M[below:up, dst].t(), below, onto=both)
            yield both[:-1]
            yield both[-1:] if lay.parallel else mix.read(M[own, mlp].t(), own.start, onto=both[-1:])
        else:
            yield mix.read(M[:up, heads].t())
            yield mix.read(M[: lay.upstream_of_mlp(l), mlp].t())

    def _forward(self, M: list[Tensor], base: Base, tape: list):
        lay, N, W = self.layout, base.N, base.W
        mixer = self._mixer(base, self._rows(), [(l, lay.attn_src(l)) for l in range(lay.n_layers)])
        mixer.embed(base.d0)
        for l0, l1 in self._groups():
            p = self.part[l0]
            mix = mixer.at(p, lay.upstream_of_attn(l0))
            ahead = self._ahead(mix, M[p], l0, l1)
            for l in range(l0, l1):
                for kind, delta in zip(("attn", "mlp"), self._inputs(mix, M[p], l, l0, ahead)):
                    blk, bb, _, _, src = self._block(l, kind, base)
                    s, mu, y = self._block_in(blk, bb, delta)
                    with torch.enable_grad():
                        y.requires_grad_(True)
                        if kind == "attn":
                            o = self._attend(blk, y, N, W, base.rope[p], base.prefix[l], base.attn_mask[p])
                        else:
                            o = blk.core(y)
                    o0 = bb.o if bb.o is not None else blk.core(bb.y)
                    mix.write(src, o.detach() - o0, blk, bb)
                    tape.append((delta if self.keep_inputs else None, s, mu, y, o))
        final = base.final + mix.read(M[-1][:, -1:].t()).to(self.dtype)[0]
        return mixer, final

    def compile(self, mask: Tensor) -> "CompiledCircuit":
        """Keep only the components a circuit uses.  Scoring then costs what the circuit costs."""
        return CompiledCircuit(self, mask)

    @torch.no_grad()
    def answer_logits(self, circuit, batch: PairBatch, base: Optional[Base] = None) -> Tensor:
        """Logits of (correct, incorrect) for a mask or a compiled circuit, shape ``[N, 2]``."""
        base = base or self.prepare(batch)
        if not isinstance(circuit, CompiledCircuit):
            circuit = self.compile(circuit)
        return self._readout(circuit.final(base), batch, base.W)

    def _room(self, grad: bool) -> float:
        """How many tokens of the active window one pass can take: what stays in cache, or fits on the GPUs."""
        lay, d, low = self.layout, self.d_model, torch.empty((), dtype=self.lo).element_size()
        if self.device.type != "cuda":
            return (self.cache_bytes if self.device.type == "cpu" else 32 * self.cache_bytes) / (lay.n_src * d * low)
        room = []
        for p, (place, rows) in enumerate(zip(self.places, self._rows())):
            mine = [b[l] for b in (self.attn, self.mlp) for l in range(lay.n_layers) if self.part[l] == p]
            free = torch.cuda.mem_get_info(place)[0] - 2**29  # some for what does not grow with the number of tokens
            free += torch.cuda.memory_reserved(place) - torch.cuda.memory_allocated(place)
            before = sum(b.W_in.shape[0] * b.W_in.shape[2] for b in mine)  # numbers per token that go into the cores
            after = sum(b.W_out.shape[0] * b.W_out.shape[1] for b in mine)  # and come out of them
            targets, most = sum(b.W_in.shape[0] for b in mine), max(b.W_in.shape[0] for b in mine)
            if grad:
                inputs = targets if self.keep_inputs else 2 * self.together * (most + 1)
                need = low * d * (2 * rows + inputs + 3 * most) + 4 * (3 * before + 3 * after + 3 * d * len(mine))
            else:
                need = low * d * (rows + (self.together + 3) * most) + 4 * (2 * before + after + d * len(mine))
            room.append(self.gpu_share * free / (need * (1.5 if mine[0].post is not None else 1)))
        return min(room)

    def micro_batches(self, batch: PairBatch, max_size: Optional[int] = None, grad: bool = False) -> list[Tensor]:
        """Index sets of examples with similar windows, each small enough to stay in cache on CPU or to fit on the GPU.

        ``grad``: for :meth:`value_and_grad`, which needs more memory.
        """
        order, w, room = batch.order(), batch.window, self._room(grad) / self.passes
        least = 1 if self.device.type == "cuda" else 4
        out, i = [], 0
        while i < len(order):
            n = 1
            while i + n < len(order) and (max_size is None or n < max_size):
                if (n + 1) * int(w[order[i + n]]) > room and n >= least:
                    break
                n += 1
            out.append(order[i : i + n])
            i += n
        return out

    def each(self, run: Callable, batch: PairBatch, parts: Sequence[Tensor], grad: bool = False) -> list:
        """``[run(i, batch.take(i)) for i in parts]``, with several parts on the way at once if that saves time.

        A model that is split over two GPUs keeps only one of them busy; a second pass fills the gaps of the first.
        Every worker has streams of its own, so that it waits for nothing but its own work, and starts a part only
        when there is memory for it.  ``grad``: whether ``run`` needs the memory of :meth:`value_and_grad`.
        """

        def one(i: Tensor):
            return run(i, batch.take(i).to(self.device))

        if self.passes < 2 or len(parts) < 2:
            return [one(i) for i in parts]
        gpus = [p for p in self.places if p.type == "cuda"]
        if self._workers is None:
            self._workers = ThreadPoolExecutor(self.passes, initializer=_own_streams, initargs=(gpus,))
        for p in gpus:
            torch.cuda.synchronize(p)  # what was started here has to be done before other streams use it
        room, busy, gate = self._room(grad), [0.0], Condition()

        def work(i: Tensor):
            tokens = float(len(i) * int(batch.window[i].max()))
            with gate:
                gate.wait_for(lambda: busy[0] == 0 or busy[0] + tokens <= room)
                busy[0] += tokens
            try:
                out = one(i)
                for p in gpus:
                    torch.cuda.current_stream(p).synchronize()
                return out
            finally:
                with gate:
                    busy[0] -= tokens
                    gate.notify_all()

        jobs = [self._workers.submit(work, i) for i in parts]
        try:
            return [j.result() for j in jobs]
        finally:  # after an error: nothing keeps running in the background
            for j in jobs:
                j.cancel()
            wait(jobs)

    def scores(self, masks: Sequence[Tensor], batch: PairBatch, batch_size: Optional[int] = None) -> Tensor:
        """Logit difference (correct - incorrect) per circuit and example, ``[n_masks, N]``."""
        out = torch.empty(len(masks), len(batch), dtype=self.dtype)
        masks = [m if isinstance(m, CompiledCircuit) else self.compile(m) for m in masks]

        def run(i: Tensor, b: PairBatch) -> None:
            base = self.prepare(b)
            for j, m in enumerate(masks):
                z = self.answer_logits(m, b, base)
                out[j, i] = (z[:, 0] - z[:, 1]).cpu()

        self.each(run, batch, self.micro_batches(batch, batch_size))
        return out

    def score(self, mask: Tensor, batch: PairBatch, batch_size: Optional[int] = None) -> Tensor:
        """Logit difference (correct - incorrect) of one circuit, one value per example."""
        return self.scores([mask], batch, batch_size)[0]

    def full_mask(self) -> Tensor:
        return self.layout.real.to(self.device, self.dtype)

    def empty_mask(self) -> Tensor:
        return torch.zeros(self.layout.n_src, self.layout.n_dst, device=self.device, dtype=self.dtype)

    # ---- reverse pass --------------------------------------------------------------------------
    def value_and_grad(
        self,
        mask: Tensor,
        batch: PairBatch,
        objective: Optional[Callable[[Tensor], Tensor]] = None,
        base: Optional[Base] = None,
        per_prompt: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Gradient of a scalar objective with respect to every edge-mask entry.

        ``objective`` maps the answer logits ``[N, 2]`` to a scalar and defaults to the mean logit
        difference.  Returns ``(value, grad [n_src, n_dst], logits [N, 2])``.  The gradient is taken at
        ``mask`` for edges that are in *and* for edges that are out, which is what makes it possible to
        ask "what would adding this edge do to the circuit I have now?".

        ``per_prompt=True`` returns ``grad [N, n_src, n_dst]``, whose sum over the prompts is the usual
        gradient.  It costs about the same: prompts do not interact, so one reverse pass serves them all.
        """
        lay, d = self.layout, self.d_model
        with torch.no_grad():
            base = base or self.prepare(batch)
            M = [mask.to(place, self.lo) for place in self.places]
            tape: list = []
            mixer, final = self._forward(M, base, tape)
        with torch.enable_grad():
            final.requires_grad_(True)
            logits = self._readout(final, batch, base.W)
            value = objective(logits) if objective is not None else (logits[:, 0] - logits[:, 1]).mean()
            (gf,) = torch.autograd.grad(value, final)
        NW = base.N * base.W
        G = torch.zeros((base.N,) * per_prompt + (lay.n_src, lay.n_dst), dtype=self.dtype, device=self.device)
        with torch.no_grad():
            unit, small_range = 1.0, self.lo == torch.float16
            if small_range:  # small gradients would vanish and large ones overflow: the largest is kept around 1
                unit = 2.0 ** round(math.log2(max(float(gf.abs().max()), 1e-30)))
            mixer.start_reverse()
            mix = mixer.back(self.part[-1])
            G[..., -1:] = mix.read_back(M[-1][:, -1:].t(), (gf / unit).to(self.lo), per_prompt) * unit
            for l0, l1 in reversed(self._groups()):
                p = self.part[l0]
                mix, below, group = mixer.back(p), lay.upstream_of_attn(l0), self._dst(l0, l1)
                ahead = None if self.keep_inputs else self._ahead(mix, M[p], l0, l1)
                if self.joint:  # gradients at everything the group reads; the layers below it get them all at once
                    late = torch.empty(group.stop - group.start, NW, d, dtype=self.lo, device=self.places[p])
                for l in range(l1 - 1, l0 - 1, -1):
                    all_dst, up = self._dst(l, l + 1), lay.upstream_of_attn(l)
                    here = slice(all_dst.start - group.start, all_dst.stop - group.start)
                    if small_range:
                        factor = mix.rescale(slice(lay.attn_src(l).start, lay.mlp_src(l).stop))
                        unit *= factor
                        if factor != 1 and l + 1 < l1:
                            late[here.stop :] /= factor
                    again = None if self.keep_inputs else [*self._inputs(mix, M[p], l, l0, ahead)]
                    for kind in ("mlp", "attn"):
                        blk, bb, sources, dst, src = self._block(l, kind, base)
                        delta, s, mu, y, o = tape.pop()
                        (gy,) = torch.autograd.grad(o, y, mix.write_back(src, blk, bb))
                        y = y.detach()
                        c = (gy * (y - blk.b_in)).sum(-1, keepdim=True).mul_(s * s).div_(-d)  # [R, NW, 1]
                        gd = late[dst.start - group.start : dst.stop - group.start] if self.joint else None
                        gd = torch.bmm((gy * s).to(self.lo), blk.W_in.transpose(1, 2), out=gd)  # [R, NW, d]
                        if delta is None:
                            delta = again[kind == "mlp"]
                            if self._half(blk):
                                delta.add_(bb.x.to(self.lo))
                        if self._half(blk):
                            gd.addcmul_(delta, c.to(self.lo))
                        else:
                            for r in self._row_chunks(gd.shape[0], NW):
                                x = delta[r].to(self.dtype, copy=True).add_(bb.x)
                                if mu is not None:
                                    x -= mu[r][..., None]
                                gd[r] = x.mul_(c[r]).add_(gd[r])
                        if not self.joint:
                            G[..., :sources, dst] = mix.read_back(M[p][:sources, dst].t(), gd, per_prompt) * unit
                        elif kind == "mlp" and not lay.parallel:  # the heads of the same layer have to know before their turn
                            own = lay.attn_src(l)
                            G[..., own, dst] = mix.read_back(M[p][own, dst].t(), gd, per_prompt, own.start) * unit
                    if self.joint and l > l0:  # and so do the lower layers of the group
                        w = M[p][below:up, all_dst].t()
                        G[..., below:up, all_dst] = mix.read_back(w, late[here], per_prompt, below) * unit
                if self.joint:
                    G[..., :below, group] = mix.read_back(M[p][:below, group].t(), late, per_prompt) * unit
        return value.detach(), G, logits.detach()


def _own_streams(gpus: Sequence[torch.device]) -> None:
    for p in gpus:
        torch.cuda.set_stream(torch.cuda.Stream(p))


def _heads(blk: _Block, rows: Tensor, units: Tensor) -> _Block:
    """An attention block with some of its heads."""
    return replace(blk, W_in=blk.W_in[rows], b_in=blk.b_in[rows], W_out=blk.W_out[units])


class _Step(NamedTuple):
    """One block of a compiled circuit."""

    layer: int
    kind: str
    block: _Block
    rows: Optional[Tensor]  # the q, k and v inputs of the heads in use, and those heads; None: all of them
    units: Optional[Tensor]
    out: slice  # where its outputs go
    weights: Tensor  # [R, sources]: what it reads
    first: int = 0  # the first source that ``weights`` is about
    guest: bool = False  # the last row of ``weights`` belongs to the MLP of the same layer
    ahead: Optional[Tensor] = None  # at the start of a group of layers: what all its steps read from the layers below
    share: Optional[slice] = None  # the rows of this step in that


class CompiledCircuit:
    """A pruned circuit with the weights of its surviving components gathered in place.

    Components without a path from the input to the output are dropped first; that cannot change the
    result.  What is left runs in time proportional to the number of components in the circuit.
    """

    @torch.no_grad()
    def __init__(self, kernel: EdgeKernel, mask: Tensor):
        self.kernel = kernel
        lay = kernel.layout
        soft = mask.to(kernel.device, kernel.dtype) * lay.real.to(kernel.device)
        keep = lay.prune(soft.cpu() != 0).to(kernel.device)
        M = (soft * keep).to(kernel.lo)
        alive = keep.any(1)
        self.n_edges = int(keep.sum())
        self.gathered = kernel.copy_weights  # else the weights are gathered whenever the circuit runs
        for l in range(lay.n_layers):
            heads = lay.attn_src(l)
            if not self.gathered and 2 * int(alive[heads].sum()) > lay.n_heads:
                alive[heads] = True  # running a few heads that nothing reads takes less time than gathering the others
        self.sources = torch.nonzero(alive).flatten()
        row = {int(s): i for i, s in enumerate(self.sources)}
        self.has_input = bool(alive[0])
        self.steps = []
        H = lay.n_heads
        for l in range(lay.n_layers):
            for kind in ("attn", "mlp"):
                blk = (kernel.attn if kind == "attn" else kernel.mlp)[l]
                src = lay.attn_src(l) if kind == "attn" else lay.mlp_src(l)
                dst = lay.attn_dst(l) if kind == "attn" else lay.mlp_dst(l)
                units = torch.nonzero(alive[src]).flatten()
                if not len(units):
                    continue
                first, place = row[src.start + int(units[0])], kernel.places[kernel.part[l]]
                if kind == "attn" and len(units) < H:
                    rows, units = torch.cat((units, units + H, units + 2 * H)).to(place), units.to(place)
                    if self.gathered:
                        blk = _heads(blk, rows, units)
                else:
                    rows, units = None, None
                up = self.sources[:first]
                cols = M[up][:, dst] if rows is None else M[up][:, dst.start + rows.to(M.device)]
                out = slice(first, first + (len(blk.W_out) if units is None else len(units)))
                step = _Step(l, kind, blk, rows, units, out, cols.t().contiguous().to(place))
                if kernel.joint and self.steps and self.steps[-1].layer == l:  # see EdgeKernel._inputs
                    heads = self.steps.pop()
                    n = heads.out.start
                    self.steps.append(heads._replace(weights=torch.cat((heads.weights, step.weights[:, :n])), guest=True))
                    step = step._replace(weights=step.weights[:, n:].contiguous(), first=n)
                self.steps.append(step)
        if kernel.joint and kernel.together > 1:
            self._read_ahead(kernel._groups())
        self.readout = M[self.sources][:, -1:].t().contiguous().to(kernel.places[-1])
        self.rows = [int((self.sources < n).sum()) for n in kernel._rows()]

    def _read_ahead(self, groups: list[tuple[int, int]]) -> None:
        """Let the layers of a group go through the outputs of the layers below them together, as in the kernel."""
        for l0, l1 in groups:
            mine = [i for i, s in enumerate(self.steps) if l0 <= s.layer < l1]
            if not mine or not (below := self.steps[mine[0]].out.start):
                continue
            parts, n = [], 0
            for i in mine:
                s = self.steps[i]
                if s.first < below:  # always 0; else it only reads from its own layer
                    parts.append(s.weights[:, :below])
                    rows = slice(n, n + len(s.weights))
                    self.steps[i], n = s._replace(weights=s.weights[:, below:].contiguous(), first=below, share=rows), rows.stop
            self.steps[mine[0]] = self.steps[mine[0]]._replace(ahead=torch.cat(parts))

    @torch.no_grad()
    def final(self, base: Base) -> Tensor:
        """Final residual stream of the circuit on the active window, ``[N*W, d]``."""
        k = self.kernel
        if not len(self.sources):
            return base.final
        mixer = k._mixer(base, self.rows, [(s.layer, s.out) for s in self.steps if s.kind == "attn"])
        if self.has_input:
            mixer.embed(base.d0)
        late = ahead = None
        for l, kind, blk, rows, units, out, weights, start, guest, group, share in self.steps:
            bb = (base.attn if kind == "attn" else base.mlp)[l]
            prefix = base.prefix[l]
            if rows is not None:
                blk = blk if self.gathered else _heads(blk, rows, units)
                bb = bb._replace(y=bb.y[rows], o=bb.o[units])
                prefix = None if prefix is None else tuple(t[units] for t in prefix)
            p = k.part[l]
            mix = mixer.at(p, out.start)
            if group is not None:
                ahead = mix.read(group)
            if share is not None:
                delta = mix.read(weights, start, onto=ahead[share]) if weights.shape[1] else ahead[share]
            else:
                delta = mix.read(weights, start) if start else mix.read(weights)
            if guest:
                delta, late = delta[:-1], delta[-1:]
            elif late is not None:
                delta, late = delta.add_(late), None
            _, _, y = k._block_in(blk, bb, delta)
            o = k._attend(blk, y, base.N, base.W, base.rope[p], prefix, base.attn_mask[p]) if kind == "attn" else blk.core(y)
            o0 = bb.o if bb.o is not None else blk.core(bb.y)
            mix.write(out, o - o0, blk, bb)
        return base.final + mixer.at(k.part[-1], len(self.sources)).read(self.readout).to(k.dtype)[0]
