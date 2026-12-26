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

from dataclasses import dataclass, replace
from functools import cached_property
from typing import Callable, NamedTuple, Optional, Sequence, Union

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = ["CompiledCircuit", "EdgeLayout", "EdgeKernel", "PairBatch", "UnsupportedArchitecture", "fast_dtype"]


def fast_dtype(device: Union[str, torch.device] = "cpu") -> torch.dtype:
    """bfloat16 where the hardware multiplies it itself, otherwise float32: emulated bfloat16 is very slow."""
    kind = torch.device(device).type
    if kind == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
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


class _FinalNorm(NamedTuple):
    centered: bool
    weight: Tensor
    bias: Optional[Tensor]
    eps: float

    def __call__(self, x: Tensor) -> Tensor:
        if self.centered:
            return F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def _make_block(dtype, kind, norm: _FinalNorm, W_in, b_in, W_out, b_out, core) -> _Block:
    W = W_in * norm.weight[None, :, None]
    b = torch.zeros(W.shape[0], 1, W.shape[2], dtype=W.dtype, device=W.device) if b_in is None else b_in.clone()
    if norm.bias is not None:
        b = b + torch.einsum("d,rde->re", norm.bias, W_in)[:, None]
    if norm.centered:
        W = W - W.mean(1, keepdim=True)  # (x - mean(x)) @ W == x @ (W - row mean of W)
    return _Block(kind, norm.centered, norm.eps, W.contiguous().to(dtype), b, W_out.contiguous().to(dtype), b_out, core)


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

    def __len__(self) -> int:
        return self.clean.shape[0]

    def take(self, idx) -> "PairBatch":
        last = self.last[idx]
        t = int(last.max()) + 1
        return replace(self, clean=self.clean[idx, :t], corrupt=self.corrupt[idx, :t], last=last, answers=self.answers[idx])

    def to(self, device) -> "PairBatch":
        return PairBatch(*(t.to(device) for t in (self.clean, self.corrupt, self.last, self.answers)))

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


class Base(NamedTuple):
    """The counterfactual run, restricted to the active window."""

    N: int
    W: int
    d0: Tensor  # [NW*d] embedding difference
    attn: list
    mlp: list
    prefix: list  # per layer (keys, values) of the shared prefix, [H, N, P, dh]
    rope: Optional[tuple]
    attn_mask: Tensor  # [N, W, P + W]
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
    """

    FAMILIES = ("gpt2", "llama", "mistral", "qwen2", "qwen3", "gpt_neox")

    def __init__(self, layout, attn, mlp, embed, pos, rotary, final_norm, unembed, unembed_bias, dtype):
        self.layout: EdgeLayout = layout
        self.attn: list[_Block] = attn
        self.mlp: list[_Block] = mlp
        self.W_E, self.W_pos, self.rotary = embed, pos, rotary
        self.final_norm, self.W_U, self.b_U = final_norm, unembed, unembed_bias
        self.d_model = embed.shape[1]
        self.device = embed.device
        self.dtype = torch.float32  # nonlinear cores, norms and results
        self.lo = dtype  # weights and large matrix products
        self.cache_bytes = 24 * 2**20  # a micro-batch keeps its activation matrix below this size on CPU

    # ---- construction --------------------------------------------------------------------------
    @classmethod
    def supports(cls, hf_model) -> bool:
        return getattr(hf_model.config, "model_type", None) in cls.FAMILIES

    @classmethod
    @torch.no_grad()
    def from_hf(cls, hf_model, dtype: torch.dtype = torch.float32) -> "EdgeKernel":
        cfg = hf_model.config
        kind = cfg.model_type

        def T_(x):
            return None if x is None else x.detach().float()

        def ln(n):
            return _FinalNorm(True, T_(n.weight), T_(n.bias), n.eps)

        def rms(n):
            return None if n is None else _FinalNorm(False, T_(n.weight), None, n.variance_epsilon)

        attn, mlp = [], []
        if kind == "gpt2":
            tr, H = hf_model.transformer, cfg.n_head
            if cfg.scale_attn_by_inverse_layer_idx or not cfg.scale_attn_weights:
                raise UnsupportedArchitecture("GPT-2 variants with rescaled attention are not supported")
            for b in tr.h:
                w = torch.cat([_split(p, H) for p in T_(b.attn.c_attn.weight).split(cfg.n_embd, dim=1)])
                bias = T_(b.attn.c_attn.bias).reshape(3 * H, 1, -1)
                wo = T_(b.attn.c_proj.weight).reshape(H, -1, cfg.n_embd)
                attn.append(_make_block(dtype, "attn", ln(b.ln_1), w, bias, wo, T_(b.attn.c_proj.bias), None))
                mlp.append(
                    _make_block(dtype, "mlp", ln(b.ln_2), T_(b.mlp.c_fc.weight)[None], T_(b.mlp.c_fc.bias)[None, None],
                                T_(b.mlp.c_proj.weight)[None], T_(b.mlp.c_proj.bias), _act(cfg.activation_function))
                )  # fmt: skip
            return cls(EdgeLayout(cfg.n_layer, H), attn, mlp, tr.wte.weight.detach(), T_(tr.wpe.weight), None,
                       ln(tr.ln_f), hf_model.lm_head.weight.detach(), None, dtype)  # fmt: skip

        if kind in ("llama", "mistral", "qwen2", "qwen3"):
            tr, H, KV = hf_model.model, cfg.num_attention_heads, cfg.num_key_value_heads
            rep = H // KV
            if "sliding_attention" in (getattr(cfg, "layer_types", None) or ()) or (
                kind == "mistral" and getattr(cfg, "sliding_window", None)
            ):
                if (getattr(cfg, "sliding_window", None) or 0) < 4096:
                    raise UnsupportedArchitecture("short sliding-window attention is not supported by the edge kernel")
            for b in tr.layers:
                a, m = b.self_attn, b.mlp

                def pack(linear, n, r):
                    w = _split(T_(linear.weight).t(), n).repeat_interleave(r, 0)
                    v = torch.zeros(n * w.shape[2]) if linear.bias is None else T_(linear.bias)
                    return w, v.to(w.device).reshape(n, 1, -1).repeat_interleave(r, 0)

                parts = [pack(a.q_proj, H, 1), pack(a.k_proj, KV, rep), pack(a.v_proj, KV, rep)]
                w, bias = (torch.cat(t) for t in zip(*parts))
                wo = T_(a.o_proj.weight).t().reshape(H, -1, cfg.hidden_size)
                qk = (rms(getattr(a, "q_norm", None)), rms(getattr(a, "k_norm", None)))
                attn.append(_make_block(dtype, "attn", rms(b.input_layernorm), w, bias, wo, T_(a.o_proj.bias),
                                        qk if qk[0] is not None else None))  # fmt: skip
                win = torch.cat([T_(m.gate_proj.weight), T_(m.up_proj.weight)]).t()[None]
                bin_ = None if m.gate_proj.bias is None else torch.cat([T_(m.gate_proj.bias), T_(m.up_proj.bias)])[None, None]
                wout = T_(m.down_proj.weight).t()[None]
                mlp.append(_make_block(dtype, "mlp", rms(b.post_attention_layernorm), win, bin_, wout,
                                       T_(m.down_proj.bias), _gated(_act(cfg.hidden_act))))  # fmt: skip
            return cls(EdgeLayout(cfg.num_hidden_layers, H), attn, mlp, tr.embed_tokens.weight.detach(), None, tr.rotary_emb,
                       rms(tr.norm), hf_model.lm_head.weight.detach(), T_(hf_model.lm_head.bias), dtype)  # fmt: skip

        if kind == "gpt_neox":
            tr, H, d = hf_model.gpt_neox, cfg.num_attention_heads, cfg.hidden_size
            for b in tr.layers:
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
            return cls(layout, attn, mlp, tr.embed_in.weight.detach(),
                       None, tr.rotary_emb, ln(tr.final_layer_norm), hf_model.get_output_embeddings().weight.detach(),
                       None, dtype)  # fmt: skip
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
        if mask is not None:  # also without a prefix: shorter prompts have empty slots at the start of the window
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

        e = self.W_E[batch.corrupt].to(self.dtype)
        d0 = self.W_E[batch.clean].to(self.dtype).reshape(N * T, d)[gather] - e.reshape(N * T, d)[gather]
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

        for l in range(lay.n_layers):
            blk = self.attn[l]
            y, sq, mu, s = run(blk, x)
            z = self._attend(blk, y, N, T, rope_full)
            attn.append(_BlockBase(x[gather], sq[gather], mu[gather], y[:, gather], z[:, gather], s[gather]))
            k, v = y[H : 2 * H], y[2 * H :]
            if P:
                kp = k if blk.core is None else blk.core[1](k)
                if rope_full is not None:
                    kp = self._rotate(kp.view(H, N, T, -1), rope_full).reshape(H, N * T, -1)
                prefix.append((kp[:, pgather].view(H, N, P, -1), v[:, pgather].view(H, N, P, -1)))
            else:
                prefix.append(None)
            x1 = x + project_out(blk, z)
            blk, x_in = self.mlp[l], (x if lay.parallel else x1)
            y, sq, mu, s = run(blk, x_in)
            mlp.append(_BlockBase(x_in[gather], sq[gather], mu[gather], y[:, gather], None, s[gather]))
            x = x1 + project_out(blk, blk.core(y))
        return Base(N, W, d0.reshape(-1).to(self.lo), attn, mlp, prefix, rope_win, mask, x[gather])

    # ---- circuit run ---------------------------------------------------------------------------
    def _readout(self, final: Tensor, batch: PairBatch, W: int) -> Tensor:
        """Logits of the two answer tokens at the read position, ``[N, 2]``."""
        h = self.final_norm(final.view(len(batch), W, -1)[:, -1])
        out = torch.einsum("nd,nad->na", h, self.W_U[batch.answers].to(self.dtype))
        return out if self.b_U is None else out + self.b_U[batch.answers]

    def _row_chunks(self, R: int, NW: int):
        """Split rows so that one full-precision chunk of ``[rows, NW, d]`` stays in cache."""
        step = R if self.device.type != "cpu" else max(1, 2**20 // (NW * self.d_model * 4))
        return [slice(i, min(i + step, R)) for i in range(0, R, step)]

    def _block_in(self, blk: _Block, bb: _BlockBase, delta: Tensor):
        """Input difference ``[R, NW, d]`` -> (inverse norm, mean, output of norm + linear)."""
        d, (R, NW) = self.d_model, delta.shape[:2]
        sq = torch.empty(R, NW, dtype=self.dtype, device=self.device)
        mu = torch.empty_like(sq) if blk.centered else None
        two_x = bb.x + bb.x
        for r in self._row_chunks(R, NW):
            f = delta[r].to(self.dtype, copy=True)
            if mu is not None:
                torch.mean(f, -1, out=mu[r])
            torch.sum(f.mul_(f + two_x), -1, out=sq[r])
        sq += bb.sq
        if mu is not None:
            mu += bb.mu
        s = self._norm_stats(blk, sq, mu if mu is not None else 0.0, d)[..., None]
        p = torch.bmm(delta, blk.W_in).to(self.dtype)
        y = p.mul_(s).add_(bb.y).add_((bb.y - blk.b_in).mul_(s / bb.s - 1))
        return s, mu, y

    def _block(self, l: int, kind: str, base: Base):
        lay = self.layout
        if kind == "attn":
            return self.attn[l], base.attn[l], lay.upstream_of_attn(l), lay.attn_dst(l), lay.attn_src(l)
        return self.mlp[l], base.mlp[l], lay.upstream_of_mlp(l), lay.mlp_dst(l), lay.mlp_src(l)

    def _forward(self, M: Tensor, base: Base, tape: list):
        lay, d = self.layout, self.d_model
        N, W = base.N, base.W
        NW = N * W
        D = torch.empty(lay.n_src, NW * d, dtype=self.lo, device=self.device)
        D[0] = base.d0
        for l in range(lay.n_layers):
            for kind in ("attn", "mlp"):
                blk, bb, up, dst, src = self._block(l, kind, base)
                delta = torch.mm(M[:up, dst].t(), D[:up]).view(-1, NW, d)
                s, mu, y = self._block_in(blk, bb, delta)
                with torch.enable_grad():
                    y.requires_grad_(True)
                    if kind == "attn":
                        o = self._attend(blk, y, N, W, base.rope, base.prefix[l], base.attn_mask)
                    else:
                        o = blk.core(y)
                o0 = bb.o if bb.o is not None else blk.core(bb.y)
                torch.bmm((o.detach() - o0).to(self.lo), blk.W_out, out=D[src].view(-1, NW, d))
                tape.append((delta, s, mu, y, o))
        final = base.final + torch.mm(M[:, -1:].t(), D).to(self.dtype).view(NW, d)
        return D, final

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

    def micro_batches(self, batch: PairBatch, max_size: Optional[int] = None) -> list[Tensor]:
        """Index sets of examples with similar windows, each small enough to stay in cache on CPU."""
        order, w = batch.order(), batch.window
        per_position = self.layout.n_src * self.d_model * torch.empty((), dtype=self.lo).element_size()
        budget = self.cache_bytes if self.device.type == "cpu" else 32 * self.cache_bytes
        out, i = [], 0
        while i < len(order):
            n = 1
            while i + n < len(order) and (max_size is None or n < max_size):
                if (n + 1) * int(w[order[i + n]]) * per_position > budget and n >= 4:
                    break
                n += 1
            out.append(order[i : i + n])
            i += n
        return out

    def scores(self, masks: Sequence[Tensor], batch: PairBatch, batch_size: Optional[int] = None) -> Tensor:
        """Logit difference (correct - incorrect) per circuit and example, ``[n_masks, N]``."""
        out = torch.empty(len(masks), len(batch), dtype=self.dtype)
        masks = [m if isinstance(m, CompiledCircuit) else self.compile(m) for m in masks]
        for idx in self.micro_batches(batch, batch_size):
            b = batch.take(idx).to(self.device)
            base = self.prepare(b)
            for j, m in enumerate(masks):
                z = self.answer_logits(m, b, base)
                out[j, idx] = (z[:, 0] - z[:, 1]).cpu()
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
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Gradient of a scalar objective with respect to every edge-mask entry.

        ``objective`` maps the answer logits ``[N, 2]`` to a scalar and defaults to the mean logit
        difference.  Returns ``(value, grad [n_src, n_dst], logits [N, 2])``.  The gradient is taken at
        ``mask`` for edges that are in *and* for edges that are out, which is what makes it possible to
        ask "what would adding this edge do to the circuit I have now?".
        """
        lay, d = self.layout, self.d_model
        with torch.no_grad():
            base = base or self.prepare(batch)
            M = mask.to(self.device, self.lo)
            tape: list = []
            D, final = self._forward(M, base, tape)
        with torch.enable_grad():
            final.requires_grad_(True)
            logits = self._readout(final, batch, base.W)
            value = objective(logits) if objective is not None else (logits[:, 0] - logits[:, 1]).mean()
            (gf,) = torch.autograd.grad(value, final)
        NW = base.N * base.W
        G = torch.zeros(lay.n_src, lay.n_dst, dtype=self.dtype, device=self.device)
        with torch.no_grad():
            g = gf.reshape(1, -1).to(self.lo)
            G[:, -1:] = torch.mm(D, g.t()).to(self.dtype)
            dD = torch.mm(M[:, -1:], g)  # d value / d D
            for l in range(lay.n_layers - 1, -1, -1):
                for kind in ("mlp", "attn"):
                    blk, bb, up, dst, src = self._block(l, kind, base)
                    delta, s, mu, y, o = tape.pop()
                    go = torch.bmm(dD[src].view(-1, NW, d), blk.W_out.transpose(1, 2)).to(self.dtype)
                    (gy,) = torch.autograd.grad(o, y, go)
                    y = y.detach()
                    c = (gy * (y - blk.b_in)).sum(-1, keepdim=True).mul_(s * s).div_(-d)  # [R, NW, 1]
                    gd = torch.bmm((gy * s).to(self.lo), blk.W_in.transpose(1, 2))  # [R, NW, d]
                    for r in self._row_chunks(gd.shape[0], NW):
                        x = delta[r].to(self.dtype, copy=True).add_(bb.x)
                        if mu is not None:
                            x -= mu[r][..., None]
                        gd[r] = x.mul_(c[r]).add_(gd[r])
                    gd = gd.view(-1, NW * d)
                    G[:up, dst] = torch.mm(D[:up], gd.t()).to(self.dtype)
                    dD[:up].addmm_(M[:up, dst], gd)
        return value.detach(), G, logits.detach()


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
                first = row[src.start + int(units[0])]
                if kind == "attn" and len(units) < H:
                    rows = torch.cat((units, units + H, units + 2 * H))
                    blk = replace(blk, W_in=blk.W_in[rows], b_in=blk.b_in[rows], W_out=blk.W_out[units])
                else:
                    rows, units = None, None
                up = self.sources[:first]
                cols = M[up][:, dst] if rows is None else M[up][:, dst.start + rows]
                self.steps.append((l, kind, blk, rows, units, slice(first, first + blk.W_out.shape[0]), cols.t().contiguous()))
        self.readout = M[self.sources][:, -1:].t().contiguous()

    @torch.no_grad()
    def final(self, base: Base) -> Tensor:
        """Final residual stream of the circuit on the active window, ``[N*W, d]``."""
        k = self.kernel
        NW, d = base.N * base.W, k.d_model
        if not len(self.sources):
            return base.final
        D = torch.empty(len(self.sources), NW * d, dtype=k.lo, device=k.device)
        if self.has_input:
            D[0] = base.d0
        for l, kind, blk, rows, units, out, cols in self.steps:
            bb = (base.attn if kind == "attn" else base.mlp)[l]
            prefix = base.prefix[l]
            if rows is not None:
                bb = bb._replace(y=bb.y[rows], o=bb.o[units])
                prefix = None if prefix is None else tuple(t[units] for t in prefix)
            _, _, y = k._block_in(blk, bb, torch.mm(cols, D[: cols.shape[1]]).view(-1, NW, d))
            o = k._attend(blk, y, base.N, base.W, base.rope, prefix, base.attn_mask) if kind == "attn" else blk.core(y)
            o0 = bb.o if bb.o is not None else blk.core(bb.y)
            torch.bmm((o - o0).to(k.lo), blk.W_out, out=D[out].view(-1, NW, d))
        return base.final + torch.mm(self.readout, D).to(k.dtype).view(NW, d)
