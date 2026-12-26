"""Circuit search: find small sets of edges that reproduce, or maximise, a behaviour.

The idea in one paragraph.  Attribution methods score every edge once, on the intact model, and keep
the best.  But an edge's effect depends on which other edges are present, so those scores go stale as
soon as edges are removed.  Here the score is taken *at the circuit under construction*, again and
again: start from the whole model, take the gradient of the objective with respect to every edge
(present or absent) at the current circuit, add it to a running total, and keep the edges with the
largest totals while the allowed number of edges shrinks.  Totals change slowly, so the circuit moves
in small steps and each linear estimate is used close to where it was made.

Two details matter a lot.  Gradients are scaled to unit size before they are added; otherwise the
large gradients of large circuits drown what is learned later about small ones.  And the circuits
visited near the end of each size still flicker around a common core: the edges that are present most
often form the *consensus* circuit, which is better than the circuits it is made from.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

import torch
from torch import Tensor

from .edges import EdgeKernel, PairBatch
from .mib import FRACTIONS, budget

__all__ = ["CircuitSearch", "SearchConfig", "attribute_edges", "top_edges"]


def top_edges(scores: Tensor, n: int, real: Tensor) -> Tensor:
    """Mask of the ``n`` highest-scoring edges."""
    s = scores.masked_fill(~real, -math.inf).flatten()
    mask = torch.zeros_like(s, dtype=torch.bool)
    mask[torch.topk(s, n).indices] = True
    return mask.view_as(scores)


def attribute_edges(kernel: EdgeKernel, prompts: PairBatch, steps: int = 1, limit: int = 256) -> Tensor:
    """Edge attribution: the estimated effect of every edge on the logit difference.

    ``steps=1`` is edge attribution patching.  More steps average the gradient along the straight line
    from the empty to the full edge mask, an integrated-gradients variant.
    """
    total, n = kernel.empty_mask(), 0
    prompts = prompts.take(torch.arange(min(limit, len(prompts))))
    for idx in kernel.micro_batches(prompts):
        b = prompts.take(idx).to(kernel.device)
        base = kernel.prepare(b)
        for i in range(steps):
            m = kernel.full_mask() * ((i + 1) / steps)
            total += kernel.value_and_grad(m, b, base=base)[1] * len(idx) / steps
        n += len(idx)
    return total / n


@dataclass
class SearchConfig:
    """Settings of :class:`CircuitSearch`.

    ``objective="maximise"`` looks for circuits with the largest logit difference (CPR).
    ``objective="match"`` looks for circuits whose logit difference equals the model's on every prompt
    (CMD).  ``steps`` gives the gradient steps spent at each size, one number per entry of ``sizes``.
    """

    objective: str = "maximise"
    sizes: Sequence[float] = tuple(reversed(FRACTIONS))
    steps: Union[int, Sequence[int]] = 200
    batch_size: int = 16
    shrink: float = 0.4  # share of each size's steps used to shrink to it
    consensus: float = 0.3  # share of each size's steps that vote on the consensus circuit
    carry: float = 0.5  # how much of the running total survives a change of size
    seed: int = 0
    valid_prompts: int = 256

    def steps_for(self, i: int) -> int:
        return self.steps if isinstance(self.steps, int) else self.steps[i]


@dataclass
class Candidate:
    mask: Tensor
    size: float
    value: float  # validation score, higher is better
    faithfulness: float


@dataclass
class _State:
    stage: int = 0
    step: int = 0
    total: Optional[Tensor] = None
    mask: Optional[Tensor] = None
    votes: Optional[Tensor] = None
    batch: int = 0
    candidates: list = field(default_factory=list)
    log: list = field(default_factory=list)


class CircuitSearch:
    """Search circuits of several sizes in one pass over a shrinking edge budget."""

    def __init__(self, kernel: EdgeKernel, train: PairBatch, valid: PairBatch, config: Optional[SearchConfig] = None,
                 checkpoint: Union[str, Path, None] = None, progress: Optional[Callable[[str], None]] = None):  # fmt: skip
        self.k, self.cfg = kernel, config or SearchConfig()
        if self.cfg.objective not in ("maximise", "match"):
            raise ValueError("objective must be 'maximise' or 'match'")
        if list(self.cfg.sizes) != sorted(self.cfg.sizes, reverse=True):
            raise ValueError("sizes must go from large to small")
        self.train, self.progress = train, progress or (lambda _: None)
        self.real = kernel.layout.real.to(kernel.device)
        g = torch.Generator().manual_seed(self.cfg.seed)
        pick = torch.randperm(len(valid), generator=g)[: self.cfg.valid_prompts]
        self.valid = valid.take(pick)
        self._vb = [self.valid.take(i).to(kernel.device) for i in kernel.micro_batches(self.valid)]
        self._vbase = [kernel.prepare(b) for b in self._vb]
        self.v_model = self._valid_ld(kernel.full_mask())
        self.v_empty = self._valid_ld(kernel.empty_mask())
        self.scale = float((self.v_model.mean() - self.v_empty.mean()).abs())
        self._order = self._batch_order(g)
        self._targets: dict[int, Tensor] = {}
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self.state = _State()
        if self.checkpoint and self.checkpoint.exists():
            self._load()

    # ---- data ----------------------------------------------------------------------------------
    def _batch_order(self, g: torch.Generator) -> list[Tensor]:
        """Batches of prompts with similar active windows, ordered so that any stretch covers all kinds."""
        w, perm = self.train.window, torch.randperm(len(self.train), generator=g)
        perm = perm[torch.argsort(w[perm], stable=True)]
        n = min(self.cfg.batch_size, len(perm))
        batches = [perm[i : i + n] for i in range(0, len(perm) - n + 1, n)]
        stride = max(1, round(math.sqrt(len(batches))))
        return [batches[i] for o in torch.randperm(stride, generator=g).tolist() for i in range(o, len(batches), stride)]

    def _next_batch(self):
        i = self.state.batch
        self.state.batch += 1
        if i and i % len(self._order) == 0:  # new epoch: new grouping
            self._order = self._batch_order(torch.Generator().manual_seed(self.cfg.seed + i))
            self._targets.clear()
        j = i % len(self._order)
        b = self.train.take(self._order[j]).to(self.k.device)
        base = self.k.prepare(b)
        if self.cfg.objective == "match" and j not in self._targets:
            z = self.k.answer_logits(self.k.full_mask(), b, base)
            self._targets[j] = z[:, 0] - z[:, 1]
        return b, base, self._targets.get(j)

    # ---- objective -----------------------------------------------------------------------------
    def _gradient(self, mask: Tensor) -> tuple[float, Tensor]:
        b, base, target = self._next_batch()
        if self.cfg.objective == "maximise":
            v, g, _ = self.k.value_and_grad(mask, b, base=base)
        else:
            s = self.scale

            def match(z: Tensor) -> Tensor:
                return -((((z[:, 0] - z[:, 1] - target) / s) ** 2 + 0.01).sqrt().mean()) * s

            v, g, _ = self.k.value_and_grad(mask, b, objective=match, base=base)
        return float(v), g

    def _valid_ld(self, mask: Tensor) -> Tensor:
        c = self.k.compile(mask)
        z = torch.cat([self.k.answer_logits(c, b, base) for b, base in zip(self._vb, self._vbase)])
        return z[:, 0] - z[:, 1]

    def evaluate(self, mask: Tensor, size: float) -> Candidate:
        ld = self._valid_ld(mask)
        f = float((ld.mean() - self.v_empty.mean()) / (self.v_model.mean() - self.v_empty.mean()))
        if self.cfg.objective == "maximise":
            value = f
        else:  # the mean is what the benchmark scores; the per-prompt error is what generalises
            value = -abs(1 - f) - 0.1 * float((ld - self.v_model).abs().mean()) / self.scale
        return Candidate(mask.cpu(), size, value, f)

    # ---- search --------------------------------------------------------------------------------
    def run(self) -> dict[float, Tensor]:
        """Returns one mask per size (as a fraction of all edges)."""
        cfg, st, lay = self.cfg, self.state, self.k.layout
        t0 = time.time()
        if st.total is None:
            st.mask = self.real.clone()
            first = attribute_edges(self.k, self.train, steps=2, limit=8 * cfg.batch_size)
            if cfg.objective == "match":
                first = first.abs()
            # One-shot attribution is the baseline every size has to beat on the validation prompts.
            for size in cfg.sizes:
                st.candidates.append(self.evaluate(top_edges(first, budget(lay, size), self.real), size))
            # The match objective is flat at the full model, so it needs a starting direction.
            st.total = first / first[self.real].abs().mean() if cfg.objective == "match" else self.k.empty_mask()
        for i in range(st.stage, len(cfg.sizes)):
            size, steps = cfg.sizes[i], cfg.steps_for(i)
            target = budget(lay, size)
            start = lay.n_edges if i == 0 else budget(lay, cfg.sizes[i - 1])
            while st.step < steps:
                t = st.step + 1
                value, g = self._gradient(st.mask.to(self.k.dtype))
                st.total.add_(g, alpha=(t / steps) / max(float(g[self.real].abs().mean()), 1e-30))
                n = max(target, int(start * (target / start) ** min(1.0, t / max(1, cfg.shrink * steps))))
                st.mask = top_edges(st.total, n, self.real)
                if cfg.objective == "maximise" and n == target:
                    st.mask &= st.total > 0  # an edge that hurts is not worth its place
                if t > steps * (1 - cfg.consensus) and n == target:
                    st.votes = st.mask.float() if st.votes is None else st.votes + st.mask
                st.step = t
                st.log.append((size, t, value))
                if t % 50 == 0 or t == steps:
                    recent = [v for s, _, v in st.log[-50:] if s == size]
                    mean = sum(recent) / len(recent)
                    self.progress(f"size {size:<6} step {t}/{steps}  objective {mean:8.3f}  {time.time() - t0:6.0f}s")
                    self._save()
            rank = torch.argsort(torch.argsort(st.total.flatten())).view_as(st.total) / st.total.numel()
            voted = top_edges(st.votes + rank, target, self.real)  # ties are broken by the running total
            finalists = {"consensus": voted, "majority": voted & (st.votes > st.votes.max() / 2), "last": st.mask}
            finalists = {name: self.evaluate(m, size) for name, m in finalists.items()}
            st.candidates += finalists.values()
            best = max(finalists.values(), key=lambda c: c.value)
            self.progress(f"size {size:<6} done: " + ", ".join(f"{n} f={c.faithfulness:.3f}" for n, c in finalists.items()))
            st.mask, st.votes, st.step, st.stage = best.mask.to(self.k.device), None, 0, i + 1
            st.total = st.total * cfg.carry
            self._save()
        return self.best()

    def best(self) -> dict[float, Tensor]:
        """For every size, the best circuit found that fits in it (a smaller circuit may win)."""
        out = {}
        for size in sorted(self.cfg.sizes):
            fits = [c for c in self.state.candidates if c.size <= size]
            if fits:
                out[size] = max(fits, key=lambda c: c.value).mask
        return out

    # ---- checkpoints ---------------------------------------------------------------------------
    def _save(self) -> None:
        if self.checkpoint is None:
            return
        d = {k: v for k, v in self.state.__dict__.items() if k != "candidates"}
        d["candidates"] = [c.__dict__ for c in self.state.candidates]
        d["config"] = {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self.cfg).items()}
        tmp = self.checkpoint.with_suffix(".tmp")
        torch.save(d, tmp)
        tmp.replace(self.checkpoint)

    def _load(self) -> None:
        d = torch.load(self.checkpoint, weights_only=True)
        d.pop("config")
        d["candidates"] = [Candidate(**c) for c in d["candidates"]]
        d["log"] = [tuple(x) for x in d["log"]]
        self.state = _State(**d)
