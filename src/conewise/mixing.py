"""How the outputs of the components of a circuit become the input of the next one, and the reverse pass of that.

An input is the counterfactual residual stream plus a weighted sum of output *differences*, one per upstream
component.  In most models that sum is one matrix product, :class:`Mixer`.

Gemma 2 puts another RMSNorm on what an attention layer writes.  The heads of a layer are added up first and
normalised together, and every destination keeps other heads, so every destination sees another norm.
:class:`PostNormMixer` does not build those sums to measure them.  The squared norm of a combination of a few
vectors only needs their inner products, a small matrix per token.  Mixing is a weighted sum again, with weights
that differ from token to token.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor


class Mixer:
    """Output differences ``D [rows, tokens * d]`` of the components, and weighted sums of them."""

    def __init__(self, rows: int, tokens: int, d: int, prompts: int, dtype: torch.dtype, low: torch.dtype, device):
        self.tokens, self.d, self.prompts, self.dtype, self.low, self.device = tokens, d, prompts, dtype, low, device
        self._allocate(rows)

    def _allocate(self, rows: int) -> None:
        self.D = torch.empty(rows, self.tokens * self.d, dtype=self.low, device=self.device)

    def at(self, part: int, rows: int) -> Mixer:
        """The mixer for a part of the model, in forward order.  ``rows``: how many are filled by now."""
        return self

    def back(self, part: int) -> Mixer:
        """The same in reverse order."""
        return self

    def embed(self, change: Tensor) -> None:
        """The token embedding is the first row."""
        self.D[0] = change

    def read(self, w: Tensor, first: int = 0, onto: Optional[Tensor] = None) -> Tensor:
        """``w [R, up]``: weights of ``up`` rows, starting at ``first``.  Returns input differences ``[R, tokens, d]``.

        ``onto``: what other rows contributed.  The result is added to it, in place.
        """
        D = self.D[first : first + w.shape[1]]
        if onto is None:
            return torch.mm(w, D).view(-1, self.tokens, self.d)
        onto.view(len(w), -1).addmm_(w, D)
        return onto

    def write(self, rows: slice, change: Tensor, blk, bb) -> None:
        """``change [S, tokens, f]``: difference of the block's activations before its output matrix."""
        torch.bmm(change.to(self.low), blk.W_out, out=self.D[rows].view(-1, self.tokens, self.d))

    # ---- reverse pass, in reverse order --------------------------------------------------------
    def start_reverse(self) -> None:
        self.dD = torch.zeros_like(self.D)

    def rescale(self, rows: slice) -> float:
        """Keep the gradients of float16 in range before the block that wrote ``rows`` gets its turn.

        In models with small embeddings they grow by many orders of magnitude on the way down.  Everything that is
        still needed is scaled together; the result is the factor by which it is too small from now on.
        """
        low, high = self._adjoint(rows).aminmax()
        top = float(torch.maximum(-low, high))
        if not 0 < top < math.inf or 2.0**-7 < top < 2.0**3:
            return 1.0
        factor = 2.0 ** (round(math.log2(top)) + 1)
        self._scale(rows.stop, 1 / factor)
        return factor

    def _adjoint(self, rows: slice) -> Tensor:
        return self.dD[rows]

    def _scale(self, up: int, factor: float) -> None:
        self.dD[:up] *= factor

    def read_back(self, w: Tensor, g: Tensor, per_prompt: bool, first: int = 0) -> Tensor:
        """``g [R, tokens, d]``: gradient at the result of ``read``.  Returns that of the weights, ``[(N,) up, R]``."""
        up, g = slice(first, first + w.shape[1]), g.reshape(-1, self.tokens * self.d)
        self.dD[up].addmm_(w.t(), g)
        if not per_prompt:
            return torch.mm(self.D[up], g.t()).to(self.dtype)
        a, b = (t.view(t.shape[0], self.prompts, -1).transpose(0, 1) for t in (self.D[up], g))
        return torch.bmm(a, b.transpose(1, 2)).to(self.dtype)

    def write_back(self, rows: slice, blk, bb) -> Tensor:
        """Gradient at ``change`` of the matching ``write``."""
        return torch.bmm(self.dD[rows].view(-1, self.tokens, self.d), blk.W_out.transpose(1, 2)).to(self.dtype)


class PostNormMixer(Mixer):
    """Mixer for models that normalise block outputs.  ``layers`` lists the rows of the heads of each attention layer."""

    def __init__(self, *args, layers: list, eps: float):
        self.layers, self.eps = layers, eps  # [(rows, block, counterfactual run of the block)]
        super().__init__(*args)

    def _allocate(self, rows: int) -> None:
        # Tokens come first.  Rows: the counterfactual output of every attention layer (its norm changes too), then the sources.
        n, most = len(self.layers), max([r.stop - r.start for r, _, _ in self.layers], default=0)
        self.D = torch.zeros(self.tokens, n + rows, self.d, dtype=self.low, device=self.device)
        self.s0 = torch.empty(n, self.tokens, 1, dtype=self.dtype, device=self.device)
        for i, (_, blk, bb) in enumerate(self.layers):
            self.D[:, i], self.s0[i] = bb.raw * blk.post, bb.raw_s
        self.V: list = [None] * n  # per layer [tokens, 1 + heads, d]: its counterfactual output, then the change of every head
        self.G = torch.zeros(n, self.tokens, 1 + most, 1 + most, dtype=self.dtype, device=self.device)  # their inner products
        self.mlp: dict = {}
        self.tape: list = []

    def embed(self, change: Tensor) -> None:
        self.D[:, len(self.layers)] = change.view(self.tokens, self.d)

    def read(self, w: Tensor) -> Tensor:
        n, up = len(self.layers), w.shape[1]
        done = sum(rows.stop <= up for rows, _, _ in self.layers)
        w = w.to(self.dtype)
        u = torch.zeros(done, self.G.shape[2], len(w), dtype=self.dtype, device=self.device)
        u[:, 0] = 1  # the counterfactual output is always there, the change of a head as much as its edge says
        for i, (rows, _, _) in enumerate(self.layers[:done]):
            u[i, 1 : 1 + rows.stop - rows.start] = w[:, rows].t()
        Gu = self.G[:done] @ u[:, None]  # [layers, tokens, 1 + heads, R]
        s = torch.rsqrt((u[:, None] * Gu).sum(2) / self.d + self.eps)  # [layers, tokens, R]
        weights = torch.zeros(self.tokens, len(w), n + up, dtype=self.dtype, device=self.device)
        weights[:, :, :done] = (s - self.s0[:done]).permute(1, 2, 0)
        weights[:, :, n:] = w
        for i, (rows, _, _) in enumerate(self.layers[:done]):
            weights[:, :, n + rows.start : n + rows.stop] *= s[i][:, :, None]
        weights = weights.to(self.low)
        self.tape.append((u, Gu, s, weights))
        return torch.bmm(weights, self.D[:, : n + up]).transpose(0, 1).contiguous()

    def write(self, rows: slice, change: Tensor, blk, bb) -> None:
        out, n = torch.bmm(change.to(self.low), blk.W_out), len(self.layers)
        for i, (mine, _, _) in enumerate(self.layers):
            if mine == rows:  # attention: normalised when it is read
                v = self.V[i] = torch.cat((bb.raw[None].to(self.low), out)).transpose(0, 1).contiguous()
                f = v.to(self.dtype)
                self.G[i, :, : v.shape[1], : v.shape[1]] = torch.bmm(f, f.transpose(1, 2))
                self.D[:, n + rows.start : n + rows.stop] = (f[:, 1:] * blk.post).to(self.low)
                return
        change_ = out[0].to(self.dtype)
        raw = bb.raw + change_
        s = torch.rsqrt((raw * raw).mean(-1, keepdim=True) + self.eps)
        self.mlp[rows.start] = raw, s
        self.D[:, n + rows.start] = ((change_ * s + bb.raw * (s - bb.raw_s)) * blk.post).to(self.low)

    def start_reverse(self) -> None:
        self.dD, self.dG = torch.zeros_like(self.D), torch.zeros_like(self.G)

    def _adjoint(self, rows: slice) -> Tensor:
        return self.dD[:, len(self.layers) + rows.start : len(self.layers) + rows.stop]

    def _scale(self, up: int, factor: float) -> None:
        self.dD[:, : len(self.layers) + up] *= factor
        self.dG *= factor

    def read_back(self, w: Tensor, g: Tensor, per_prompt: bool) -> Tensor:
        n, up, w = len(self.layers), w.shape[1], w.to(self.dtype)
        u, Gu, s, weights = self.tape.pop()
        g = g.reshape(-1, self.tokens, self.d).transpose(0, 1).contiguous()  # [tokens, R, d]
        k = torch.bmm(self.D[:, : n + up], g.transpose(1, 2)).to(self.dtype)  # [tokens, n + up, R]: gradient of the weights
        self.dD[:, : n + up].baddbmm_(weights.transpose(1, 2), g)
        out = k[:, n:].clone()
        for i, (rows, _, _) in enumerate(self.layers[: len(u)]):
            heads = slice(1, 1 + rows.stop - rows.start)
            ds = (k[:, n + rows.start : n + rows.stop] * w[:, rows].t()).sum(1) + k[:, i]  # [tokens, R]
            dq = ds * s[i] ** 3 * (-0.5 / self.d)
            out[:, rows] = out[:, rows] * s[i][:, None] + 2 * dq[:, None] * Gu[i][:, heads]
            self.dG[i] += torch.einsum("tr,hr,jr->thj", dq, u[i], u[i])
        return out.view(self.prompts, -1, up, len(w)).sum(1) if per_prompt else out.sum(0)

    def write_back(self, rows: slice, blk, bb) -> Tensor:
        g = self.dD[:, len(self.layers) + rows.start : len(self.layers) + rows.stop].to(self.dtype) * blk.post
        for i, (mine, _, _) in enumerate(self.layers):
            if mine == rows:
                h = self.V[i].shape[1]
                g = g + 2 * torch.bmm(self.dG[i][:, 1:h, :h], self.V[i].to(self.dtype))
                break
        else:
            raw, s = self.mlp[rows.start]
            g = g[:, 0]
            g = (g * s - raw * ((raw * g).sum(-1, keepdim=True) * s**3 / self.d))[:, None]
        return torch.bmm(g.transpose(0, 1).contiguous().to(self.low), blk.W_out.transpose(1, 2)).to(self.dtype)


class Relay:
    """Mixers of a model whose layers are split over several devices.  Each takes over the rows of the one before."""

    def __init__(self, mixers: list[Mixer]):
        self.mixers, self.now, self.taken = mixers, 0, [0] * len(mixers)

    def embed(self, change: Tensor) -> None:
        self.mixers[0].embed(change)

    def at(self, part: int, rows: int) -> Mixer:
        while self.now < part:
            a, b = self.mixers[self.now : self.now + 2]
            b.D[:rows] = a.D[:rows]
            self.now += 1
            self.taken[self.now] = rows
        return self.mixers[part]

    def start_reverse(self) -> None:
        for m in self.mixers:
            m.start_reverse()

    def back(self, part: int) -> Mixer:
        while self.now > part:
            a, b = self.mixers[self.now - 1 : self.now + 1]
            rows = self.taken[self.now]
            a.dD[:rows] += b.dD[:rows].to(a.dD.device)
            self.now -= 1
        return self.mixers[part]
