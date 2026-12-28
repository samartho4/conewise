"""Circuits that behave like the model, prompt by prompt.

A circuit can hit the model's *average* logit difference while it is wrong on every single prompt; such a
circuit falls apart as soon as the prompts change.  :class:`MatchSearch` therefore works on the error of each
prompt.  One round goes like this:

1. *Measure.*  At the current circuit, take some prompts and compute how far each of them is from the model
   (``r``, one number per prompt) and how much each edge would move it (``J``, prompts x edges).  One forward
   and one reverse pass give both, because prompts do not interact.
2. *Choose.*  To first order, switching edges adds or subtracts columns of ``J`` from ``r``.  Pick the
   switches that bring ``r`` closest to zero on all prompts together, one at a time (matching pursuit).
   Thousands of edges compete, so some look good by luck: an edge is credited only with the gain that
   separate groups of prompts agree on.
3. *Check.*  The estimate gets worse with every switch.  Try the first few, more, and all of them on prompts
   that took no part in the choice, and keep whichever is best, which may be none.

The search starts at the whole model and alternates between removing edges whose effect is small and rounds of
swaps at each requested size.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, NamedTuple, Optional, Sequence, Union

import torch
from torch import Tensor

from .edges import EdgeKernel, PairBatch
from .mib import FRACTIONS, budget

__all__ = ["MatchConfig", "MatchSearch"]


@dataclass
class MatchConfig:
    """Settings of :class:`MatchSearch`."""

    sizes: Sequence[float] = tuple(reversed(FRACTIONS))
    rounds: Union[int, Sequence[int]] = 8  # rounds of swaps at each size
    prompts: int = 400  # prompts measured per round; the next round's prompts serve as the check
    shrink: float = 0.8  # on the way to a smaller size, every round keeps this share of the edges
    swaps: float = 0.03  # swaps proposed in the first round, as a share of the circuit; adapts to what survives the check
    folds: int = 8  # groups of prompts that have to agree
    caution: float = 1.0  # credit = mean gain over the groups minus this many standard errors
    memory: int = 3  # rounds whose measurements are used together
    kind_weight: float = 5.0  # weight of the squared average error of each kind of prompt, next to the error per prompt
    seed: int = 0

    def rounds_for(self, i: int) -> int:
        return self.rounds if isinstance(self.rounds, int) else self.rounds[i]


class _Batch(NamedTuple):
    index: Tensor  # [N] rows of the training prompts
    prompts: PairBatch
    kind: Tensor  # [N]
    target: Tensor  # [N] logit difference of the model


class _Measured(NamedTuple):
    batch: _Batch
    effects: Tensor  # [N, edges] change of the error when the edge is switched on
    mask: Tensor  # the circuit they were measured at


class MatchSearch:
    """Search circuits of several sizes, from large to small, that match the model on every prompt.

    If the prompts say what kind they are (``PairBatch.kind``, for example their template), batches are
    balanced over the kinds, and the average error of every kind is kept small as well.
    """

    def __init__(self, kernel: EdgeKernel, train: PairBatch, config: Optional[MatchConfig] = None,
                 checkpoint: Union[str, Path, None] = None, progress: Optional[Callable[[str], None]] = None):  # fmt: skip
        self.k, self.train, self.cfg = kernel, train, config or MatchConfig()
        if list(self.cfg.sizes) != sorted(self.cfg.sizes, reverse=True):
            raise ValueError("sizes must go from large to small")
        self.progress = progress or (lambda _: None)
        self.device = kernel.device
        self.real = kernel.layout.real.flatten().nonzero()[:, 0].to(self.device)
        kind = torch.zeros(len(train), dtype=torch.long) if train.kind is None else train.kind.cpu()
        self.kind = torch.unique(kind, return_inverse=True)[1]
        self.n_kinds = int(self.kind.max()) + 1
        self.rng = torch.Generator().manual_seed(self.cfg.seed)
        self._queues: list[Tensor] = [torch.empty(0, dtype=torch.long)] * self.n_kinds
        self.n = min(self.cfg.prompts, max(1, len(train) // 2))  # the check needs other prompts than the choice
        self._model = torch.full((len(train),), math.nan)  # logit difference of the model, filled in when needed
        first = self._batch(self._draw())
        self.scale = float((first.target - kernel.score(kernel.empty_mask(), first.prompts)).mean().abs().clamp(min=1e-6))
        self.on = torch.ones(len(self.real), dtype=torch.bool, device=self.device)
        self.found: dict[float, Tensor] = {}
        self.stage, self.round, self.share, self.seconds = 0, 0, self.cfg.swaps, 0.0
        self.log: list[tuple[int, float, int, int]] = []  # edges, loss on fresh prompts, swaps kept, swaps proposed
        self._next: Optional[_Batch] = None  # prompts of the next round
        self._recent: list[_Measured] = []
        self.checkpoint = Path(checkpoint) if checkpoint else None
        if self.checkpoint and self.checkpoint.exists():
            self._load()

    # ---- prompts -------------------------------------------------------------------------------
    def _draw(self, avoid: Optional[Tensor] = None) -> Tensor:
        """Indices of the next prompts: every kind equally often, and those in ``avoid`` only if there are no others."""
        out = []
        for g in range(self.n_kinds):
            want = self.n // self.n_kinds + (g < self.n % self.n_kinds)
            while len(self._queues[g]) < want:  # every prompt was used: start again, with the ones used last at the end
                members = (self.kind == g).nonzero()[:, 0]
                members = members[torch.randperm(len(members), generator=self.rng)]
                late = 2 * torch.isin(members, self._queues[g]).int()
                if avoid is not None:
                    late += torch.isin(members, avoid)
                self._queues[g] = torch.cat((self._queues[g], members[torch.argsort(late, stable=True)]))
            out.append(self._queues[g][:want])
            self._queues[g] = self._queues[g][want:]
        return torch.cat(out)

    def _batch(self, i: Tensor) -> _Batch:
        b, new = self.train.take(i), i[self._model[i].isnan()]
        if len(new):
            self._model[new] = self.k.score(self.k.full_mask(), self.train.take(new))
        return _Batch(i, b, self.kind[i], self._model[i])

    def mask(self, on: Tensor) -> Tensor:
        lay = self.k.layout
        m = torch.zeros(lay.n_src * lay.n_dst, dtype=torch.bool, device=self.device)
        m[self.real] = on
        return m.view(lay.n_src, lay.n_dst)

    # ---- errors --------------------------------------------------------------------------------
    def _errors(self, circuits: Sequence[Tensor], b: _Batch) -> Tensor:
        """``[circuits, N]``: logit difference minus the model's, in units of the model's average effect."""
        return (self.k.scores([self.mask(c) for c in circuits], b.prompts) - b.target) / self.scale

    def _averages(self, kind: Tensor) -> Tensor:
        """``[kinds, N]``: rows that average the prompts of one kind."""
        w = torch.zeros(self.n_kinds, len(kind))
        w[kind, torch.arange(len(kind))] = 1
        w = w[w.any(1)]
        return w / w.sum(1, keepdim=True)

    def _loss(self, r: Tensor, kind: Tensor) -> Tensor:
        """Mean squared error per prompt, plus that of the average of each kind of prompt."""
        return (r**2).mean(-1) + self.cfg.kind_weight * ((r @ self._averages(kind).t()) ** 2).mean(-1)

    def _measure(self, b: _Batch) -> tuple[Tensor, Tensor]:
        """Error of every prompt and effect of every edge on it, at the current circuit.

        The effects are returned in main memory: on a GPU, those of a few rounds would leave little room for the passes.
        """
        J, r = torch.empty(len(b.target), len(self.real), dtype=self.k.lo), torch.empty(len(b.target))
        m = self.mask(self.on).to(self.k.dtype)

        def run(i: Tensor, part: PairBatch) -> None:
            _, g, z = self.k.value_and_grad(m, part, objective=lambda z: (z[:, 0] - z[:, 1]).sum(), per_prompt=True)
            if not math.isfinite(float(g.sum())):
                raise FloatingPointError("the effects of the edges are not finite")
            J[i] = (g.flatten(1)[:, self.real] / self.scale).to(J.dtype).cpu()
            r[i] = ((z[:, 0] - z[:, 1]).cpu() - b.target[i]) / self.scale

        parts = self.k.micro_batches(b.prompts, 16 if self.device.type == "cpu" else None, grad=True)
        self.k.each(run, b.prompts, parts, grad=True)
        return r, J

    # ---- choice --------------------------------------------------------------------------------
    def _choose(self, rounds: list[_Measured], r: Tensor, size: int, swaps: int) -> list[Tensor]:
        """Edges to switch, in order: enough removals to reach ``size``, then swaps, best first."""
        cfg, dev, on = self.cfg, self.device, self.on.clone()
        kind = torch.cat([m.batch.kind for m in rounds])
        N, r = len(kind), r.to(dev)
        avg = self._averages(kind).to(dev)
        weight = cfg.kind_weight / len(avg)
        folds = max(1, min(cfg.folds, N // 2))
        member = torch.zeros(folds, N)
        member[torch.arange(N) % folds, torch.randperm(N, generator=self.rng)] = 1
        member = (member / member.sum(1, keepdim=True)).to(dev)

        def columns(e: Tensor) -> Tensor:
            """``[N, len(e)]``: effects of the edges ``e`` on all prompts."""
            return torch.cat([m.effects[:, e] for m in rounds]).float()

        # Second-order part of the loss, the same for switching an edge on and off: [folds, edges].
        own = torch.empty(folds, len(on), device=dev)
        for e in torch.arange(len(on), device=dev).split(20_000):
            J = columns(e)
            own[:, e] = member @ J**2 + weight * ((avg @ J) ** 2).sum(0)

        def gains(J: Tensor, J_avg: Tensor, own: Tensor, r: Tensor, sign: float) -> Tensor:
            """How much the loss falls when each edge is switched on (+1) or off (-1): cautious estimate."""
            slope = (member * r) @ J + weight * ((avg @ r) @ J_avg)
            g = -(2 * sign * slope + own)
            return g.mean(0) - (cfg.caution * g.std(0) / math.sqrt(folds) if folds > 1 else 0)

        out, need = [], int(on.sum()) - size
        if need > 0:  # only edges with small effects may go; which of those stay is used to cancel the error
            candidates = on.nonzero()[:, 0]
            pool = candidates[
                torch.topk(own[:, candidates].mean(0), min(len(candidates), int(1.3 * need) + 8), largest=False)[1]
            ]
            pool, gone, seen, dropped = pool[torch.randperm(len(pool), generator=self.rng).to(dev)], [], 0, 0
            for e in pool.split(2_000):
                J, off = columns(e), torch.ones(len(e), dtype=torch.bool, device=dev)
                seen, r = seen + len(e), r - J.sum(1)
                drop = round(need * seen / len(pool)) - dropped
                dropped += drop
                stacked = torch.cat((J / math.sqrt(N), math.sqrt(weight) * (avg @ J))).t().contiguous()
                error, square = torch.cat((r / math.sqrt(N), math.sqrt(weight) * (avg @ r))), (stacked**2).sum(1)
                for _ in range(len(e) - drop):
                    best = int(torch.where(off, square + 2 * (stacked @ error), math.inf).argmin())
                    off[best], error = False, error + stacked[best]
                r = error[:N] * math.sqrt(N)
                gone.append(e[off])
            on[torch.cat(gone)] = False
            out.append(torch.cat(gone))
        else:
            out.append(torch.empty(0, dtype=torch.long, device=dev))

        # Swaps: the few edges that are worth a look now will also be the ones worth a look a few swaps later.
        # What was just removed is not offered again, so that no edge is switched twice in a round.
        estimate = torch.empty(len(on), device=dev)
        for e in torch.arange(len(on), device=dev).split(20_000):
            args = (J := columns(e)), avg @ J, own[:, e], r
            estimate[e] = torch.where(on[e], gains(*args, -1.0), gains(*args, 1.0))
        look = [
            side[torch.topk(estimate[side], min(len(side), 8 * swaps + 256))[1]] if len(side) else side
            for side in (on.nonzero()[:, 0], (~self.on).nonzero()[:, 0])
        ]
        side_on, side_off = (((J := columns(e)), avg @ J, own[:, e]) for e in look)
        n_on, never = int(on.sum()), torch.tensor(-math.inf, device=dev)
        free_on, free_off = (torch.ones(len(e), dtype=torch.bool, device=dev) for e in look)
        for _ in range(swaps):
            step, credit = [], 0.0
            if n_on >= size and bool(free_on.any()):  # full: something has to go first
                g = torch.where(free_on, gains(*side_on, r, -1.0), never)
                e = int(g.argmax())
                credit, r, free_on[e], n_on = float(g[e]), r - side_on[0][:, e], False, n_on - 1
                step.append(look[0][e])
            if n_on < size and bool(free_off.any()):
                g = torch.where(free_off, gains(*side_off, r, 1.0), never)
                e = int(g.argmax())
                if g[e] > 0:
                    credit, r, free_off[e], n_on = credit + float(g[e]), r + side_off[0][:, e], False, n_on + 1
                    step.append(look[1][e])
            if credit <= 0:
                break
            out.append(torch.stack(step))
        return out

    # ---- search --------------------------------------------------------------------------------
    def _round(self, size: int) -> None:
        """Measure, choose, check.  The prompts of the check are the ones the next round measures on."""
        b = self._next or self._batch(self._draw())
        r, J = self._measure(b)
        near = [m for m in self._recent if int((m.mask ^ self.on).sum()) <= 0.15 * int(self.on.sum())]
        near = near[max(0, len(near) - self.cfg.memory + 1) :]
        # Effects measured a round or two ago still hold; the errors are measured again.
        rs = [r, *(self._errors([self.on], m.batch)[0] for m in near)]
        rounds = [_Measured(b, J, self.on.clone()), *near]
        self._recent = [*near, rounds[0]] if self.cfg.memory > 1 else []
        there = [m._replace(effects=m.effects.to(self.device)) for m in rounds]
        moves = self._choose(there, torch.cat(rs), size, max(4, int(self.share * size)))
        del there
        n, check, tries = len(moves) - 1, self._batch(self._draw(avoid=b.index)), []
        for kept in sorted({0, n // 8, n // 3, n}):
            on = self.on.clone()
            e = torch.cat(moves[: kept + 1])
            on[e] = ~on[e]
            tries.append((kept, on))
        loss = self._loss(self._errors([on for _, on in tries], check), check.kind)
        kept, self.on = tries[int(loss.argmin())]
        self._next = check
        self.log.append((int(self.on.sum()), float(loss.min()), kept, n))

    def run(self) -> dict[float, Tensor]:
        """Returns one mask per size (as a fraction of all edges)."""
        cfg, t0 = self.cfg, time.time() - self.seconds
        while self.stage < len(cfg.sizes):
            fraction, target = cfg.sizes[self.stage], budget(self.k.layout, cfg.sizes[self.stage])
            while int(self.on.sum()) > target or self.round < cfg.rounds_for(self.stage):
                now = int(self.on.sum())
                self._round(max(target, int(now * cfg.shrink)))
                edges, loss, kept, proposed = self.log[-1]
                if now <= target:
                    self.round += 1
                    if kept == proposed > 0:
                        self.share = min(2 * cfg.swaps, 1.3 * self.share)
                    elif kept == 0:
                        self.share = max(cfg.swaps / 8, 0.6 * self.share)
                self.seconds = time.time() - t0
                self.progress(
                    f"size {fraction:<6} {edges:7d} edges  loss {loss:.5f}  swaps {kept}/{proposed}  {self.seconds:6.0f}s"
                )
                self._save()
            self.found[fraction] = self.mask(self.on).cpu()
            self.stage, self.round, self.share = self.stage + 1, 0, max(cfg.swaps, self.share)
            self._save()
        return dict(sorted(self.found.items()))

    # ---- checkpoints ---------------------------------------------------------------------------
    _KEEP = ("stage", "round", "share", "seconds", "log", "found", "scale")

    def _save(self) -> None:
        if self.checkpoint is None:
            return
        d = {k: getattr(self, k) for k in self._KEEP} | {
            "on": self.on.cpu(),
            "rng": self.rng.get_state(),
            "queues": self._queues,
        }
        d["next"] = None if self._next is None else self._next.index
        d["recent"] = [(m.batch.index, m.mask.cpu()) for m in self._recent]
        d["config"] = {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self.cfg).items()}
        tmp = self.checkpoint.with_suffix(".tmp")
        torch.save(d, tmp)
        tmp.replace(self.checkpoint)

    def _load(self) -> None:
        d = torch.load(self.checkpoint, weights_only=True)
        mine = {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self.cfg).items()}
        other = {k: (d["config"].get(k), v) for k, v in mine.items() if d["config"].get(k) != v}
        if other:
            raise ValueError(f"{self.checkpoint} was written with other settings (then, now): {other}; use another file")
        for k in self._KEEP:
            setattr(self, k, d[k])
        self.log = [tuple(x) for x in self.log]
        self.on, self._queues = d["on"].to(self.device), d["queues"]
        self._next = None if d["next"] is None else self._batch(d["next"])
        on = self.on
        for index, self.on in ((i, m.to(self.device)) for i, m in d["recent"]):  # too large to store, quick to repeat
            b = self._batch(index)
            self._recent.append(_Measured(b, self._measure(b)[1], self.on))
        self.on = on
        self.rng.set_state(d["rng"])
