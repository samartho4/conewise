"""Circuit search: find small sets of edges that carry a behaviour.

The idea in one paragraph.  Attribution methods score every edge once, on the intact model, and keep
the best.  But an edge's effect depends on which other edges are present, so those scores go stale as
soon as edges are removed.  Here the score is taken *at the circuit under construction*, again and
again: start from the whole model, take the gradient of the logit difference with respect to every edge
(present or absent) at the current circuit, add it to a running total, and keep the edges with the
largest totals while the allowed number of edges shrinks.  Totals change slowly, so the circuit moves
in small steps and each linear estimate is used close to where it was made.

Three details matter a lot.  Gradients are scaled to unit size before they are added; otherwise the
large gradients of large circuits drown what is learned later about small ones.  What was learned at
the previous size only counts for a fixed share when the size changes, for the same reason.  And the
circuits visited near the end of each size still flicker around a common core: the edges that are
present most often form the *consensus* circuit, which is better than the circuits it is made from.

This is the search for circuits that do a task as *strongly* as possible.  For circuits that behave like the
model there is a better way, :class:`~conewise.match.MatchSearch`; :func:`find_circuit` picks the right one.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence, Union

import torch
from torch import Tensor

from ._names import plural
from .edges import EdgeKernel, EdgeLayout, PairBatch
from .mib import FRACTIONS, budget

__all__ = ["Circuit", "CircuitSearch", "SearchConfig", "attribute_edges", "find_circuit", "measure_circuit", "top_edges"]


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
    for idx in kernel.micro_batches(prompts, grad=True):
        b = prompts.take(idx).to(kernel.device)
        base = kernel.prepare(b)
        for i in range(steps):
            m = kernel.full_mask() * ((i + 1) / steps)
            total += kernel.value_and_grad(m, b, base=base)[1] * len(idx) / steps
        n += len(idx)
    return total / n


@dataclass
class SearchConfig:
    """Settings of :class:`CircuitSearch`.  ``steps`` gives the gradient steps per size, one number for each if needed."""

    sizes: Sequence[float] = tuple(reversed(FRACTIONS))
    steps: Union[int, Sequence[int]] = 200
    batch_size: int = 16
    shrink: float = 0.4  # share of each size's steps used to shrink to it
    consensus: float = 0.3  # share of each size's steps that vote on the consensus circuit
    carry: float = 0.25  # weight of what earlier sizes taught, relative to the evidence gathered at the new size
    seed: int = 0
    valid_prompts: int = 256

    def steps_for(self, i: int) -> int:
        return self.steps if isinstance(self.steps, int) else self.steps[i]


@dataclass
class Candidate:
    mask: Tensor
    size: float
    faithfulness: float  # on the validation prompts


@dataclass
class _State:
    stage: int = 0
    step: int = 0
    total: Optional[Tensor] = None
    weight: float = 0.0  # sum of the weights of the gradients in ``total``
    mask: Optional[Tensor] = None
    votes: Optional[Tensor] = None
    batch: int = 0
    candidates: list = field(default_factory=list)
    log: list = field(default_factory=list)


class CircuitSearch:
    """Search the circuits with the largest logit difference, for several sizes in one pass from large to small.

    With ``start``, one circuit per size, every size continues from its own circuit instead.  That is useful to
    spend more steps on a finished search, or to go on with other prompts.
    """

    def __init__(self, kernel: EdgeKernel, train: PairBatch, valid: PairBatch, config: Optional[SearchConfig] = None,
                 checkpoint: Union[str, Path, None] = None, progress: Optional[Callable[[str], None]] = None,
                 start: Optional[Mapping[float, Tensor]] = None):  # fmt: skip
        self.k, self.cfg = kernel, config or SearchConfig()
        self.start = None if start is None else {size: start[size].bool() for size in self.cfg.sizes}
        if list(self.cfg.sizes) != sorted(self.cfg.sizes, reverse=True):
            raise ValueError("sizes must go from large to small")
        self.train, self.progress = train, progress or (lambda _: None)
        self.real = kernel.layout.real.to(kernel.device)
        g = torch.Generator().manual_seed(self.cfg.seed)
        pick = torch.randperm(len(valid), generator=g)[: self.cfg.valid_prompts]
        self.valid = valid.take(pick)
        self._parts = kernel.micro_batches(self.valid)
        self.v_model, self.v_empty = self._valid_ld([kernel.full_mask(), kernel.empty_mask()])
        self._order = self._batch_order(g)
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
        return self.train.take(self._order[i % len(self._order)])

    def _gradient(self, b: PairBatch) -> tuple[float, Tensor]:
        """Mean logit difference of the circuit on a batch, and its gradient; in parts if the GPU is too small for all."""
        parts = self.k.micro_batches(b, grad=True) if self.k.split_batches else [torch.arange(len(b))]
        mask = self.state.mask.to(self.k.dtype)
        found = self.k.each(lambda _, p: self.k.value_and_grad(mask, p)[:2], b, parts, grad=True)
        if len(parts) == 1:
            return float(found[0][0]), found[0][1]
        shares = [len(i) / len(b) for i in parts]
        value = sum(share * float(v) for share, (v, _) in zip(shares, found))
        return value, torch.stack([g.mul_(share) for share, (_, g) in zip(shares, found)]).sum(0)

    def _valid_ld(self, masks: Sequence[Tensor]) -> list[Tensor]:
        """Logit differences of several circuits on the validation prompts."""
        compiled = [self.k.compile(m) for m in masks]

        def run(_, b: PairBatch) -> Tensor:
            base = self.k.prepare(b)  # not kept: for hundreds of prompts it takes gigabytes
            z = torch.stack([self.k.answer_logits(c, b, base) for c in compiled])
            return z[..., 0] - z[..., 1]

        return list(torch.cat(self.k.each(run, self.valid, self._parts), 1))

    def evaluate(self, mask: Tensor, size: float) -> Candidate:
        """Score a circuit on the validation prompts."""
        return self.evaluate_all([mask], [size])[0]

    def evaluate_all(self, masks: Sequence[Tensor], sizes: Sequence[float]) -> list[Candidate]:
        out = []
        for mask, size, ld in zip(masks, sizes, self._valid_ld(masks)):
            f = float((ld.mean() - self.v_empty.mean()) / (self.v_model.mean() - self.v_empty.mean()))
            out.append(Candidate(mask.cpu(), size, f))
        return out

    # ---- search --------------------------------------------------------------------------------
    def run(self) -> dict[float, Tensor]:
        """Returns one mask per size (as a fraction of all edges)."""
        cfg, st, lay = self.cfg, self.state, self.k.layout
        t0 = time.time()
        if st.total is None:
            st.mask, st.total = self.real.clone(), self.k.empty_mask()
            # Every size has to beat this on the validation prompts: the circuits given, or one-shot attribution.
            if self.start is not None:
                first = list(self.start.values())
            else:
                scores = attribute_edges(self.k, self.train, steps=2, limit=8 * cfg.batch_size)
                first = [top_edges(scores, budget(lay, size), self.real) for size in cfg.sizes]
            st.candidates += self.evaluate_all(first, cfg.sizes)
        for i in range(st.stage, len(cfg.sizes)):
            size, steps = cfg.sizes[i], cfg.steps_for(i)
            target = budget(lay, size)
            start = lay.n_edges if i == 0 else budget(lay, cfg.sizes[i - 1])
            if self.start is not None:
                start = target
                if st.step == 0:  # a weak preference for the circuit given; one or two gradients can overrule it
                    st.mask = self.start[size].to(self.k.device)
                    st.total, st.weight = 1.25 * (2.0 * st.mask - 1) * self.real, 0.0
            broken = 0
            while st.step < steps:
                t = st.step + 1
                value, g = self._gradient(self._next_batch())
                typical = float(g[self.real].abs().mean())
                if not math.isfinite(typical):  # out of the range of float16: one such batch would spoil the running total
                    broken += 1
                    self.progress(f"size {size:<6} step {t}/{steps}  left out a batch whose gradient is not finite")
                    if broken == 20:
                        raise FloatingPointError("20 gradients in a row are not finite")
                    continue
                broken = 0
                st.total.add_(g, alpha=(t / steps) / max(typical, 1e-30))
                st.weight += t / steps
                n = max(target, int(start * (target / max(start, 1)) ** min(1.0, t / max(1, cfg.shrink * steps))))
                st.mask = top_edges(st.total, n, self.real)
                if n == target:
                    st.mask &= st.total > 0  # an edge that hurts is not worth its place
                if t > steps * (1 - cfg.consensus) and n == target:
                    st.votes = st.mask.float() if st.votes is None else st.votes + st.mask
                st.step = t
                st.log.append((size, t, value))
                if t % 50 == 0 or t == steps:
                    recent = [v for s, _, v in st.log[-50:] if s == size]
                    mean = sum(recent) / len(recent)
                    self.progress(f"size {size:<6} step {t}/{steps}  logit difference {mean:8.3f}  {time.time() - t0:6.0f}s")
                    self._save()
            rank = torch.argsort(torch.argsort(st.total.flatten())).view_as(st.total) / st.total.numel()
            st.mask = st.mask if int(st.mask.sum()) <= target else top_edges(st.total, target, self.real)
            st.votes = st.mask.float() if st.votes is None else st.votes  # nobody voted: the last circuit decides
            order = st.votes + rank  # ties are broken by the running total
            voted = top_edges(order, target, self.real)
            finalists = {"consensus": voted, "majority": voted & (st.votes > st.votes.max() / 2), "last": st.mask}
            finalists = dict(zip(finalists, self.evaluate_all(list(finalists.values()), [size] * len(finalists))))
            st.candidates += finalists.values()
            best = max(finalists.values(), key=lambda c: c.faithfulness)
            self.progress(f"size {size:<6} done: " + ", ".join(f"{n} f={c.faithfulness:.3f}" for n, c in finalists.items()))
            st.mask, st.votes, st.step, st.stage = best.mask.to(self.k.device), None, 0, i + 1
            if i + 1 < len(cfg.sizes) and st.weight > 0:  # the gradients of a size weigh about steps / 2 together
                keep = cfg.carry * cfg.steps_for(i + 1) / 2
                st.total, st.weight = st.total * (keep / st.weight), keep
            self._save()
        return self.best()

    def best(self) -> dict[float, Tensor]:
        """For every size, the best circuit found that fits in it (a smaller circuit may win)."""
        out = {}
        for size in sorted(self.cfg.sizes):
            fits = [c for c in self.state.candidates if c.size <= size]
            if fits:
                out[size] = max(fits, key=lambda c: c.faithfulness).mask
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
        mine = {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self.cfg).items()}
        other = {k: (d["config"].get(k), v) for k, v in mine.items() if d["config"].get(k) != v}
        if other:
            raise ValueError(f"{self.checkpoint} was written with other settings (then, now): {other}; use another file")
        d.pop("config")
        d["candidates"] = [Candidate(**c) for c in d["candidates"]]
        d["log"] = [tuple(x) for x in d["log"]]
        self.state = _State(**d)
        epoch = (self.state.batch - 1) // len(self._order) * len(self._order) if self.state.batch else 0
        if epoch:  # the grouping of the epoch we are in, not that of the first one
            self._order = self._batch_order(torch.Generator().manual_seed(self.cfg.seed + epoch))


# --------------------------------------------------------------------------------------------------
# One call
# --------------------------------------------------------------------------------------------------
@dataclass
class Circuit:
    """A small set of edges that carries a behaviour.

    ``faithfulness`` says how much of the model's logit difference is left when every other edge carries
    the activation of the counterfactual prompt: 1 is all of it, 0 is none.
    """

    mask: Tensor  # [sources, destinations], names in ``layout``
    effect: Tensor  # [sources, destinations] estimated loss of logit difference when only that edge is cut
    layout: EdgeLayout
    faithfulness: float
    prompts: int  # how many prompts ``faithfulness`` was measured on, 0 if it was not measured
    held_out: Optional[bool]  # whether the search did not learn from those prompts, ``None`` if that is not known
    model: str = ""  # name on the Hugging Face Hub
    d_model: int = 0
    examples: list = field(default_factory=list)  # a few of the prompts: clean, corrupt, answer, foil

    def __len__(self) -> int:
        return int(self.mask.sum())

    @property
    def measured(self) -> bool:
        """Circuits from a file may come without numbers.  ``Model.measure`` adds them."""
        return self.prompts > 0

    def edges(self, k: Optional[int] = None) -> list[dict]:
        """Edges as ``{"source", "target", "effect"}``, the ones that matter most first."""
        src, dst = self.mask.nonzero(as_tuple=True)
        order = self.effect[src, dst].abs().argsort(descending=True, stable=True)[:k]
        names = self.layout.src_names, self.layout.dst_names
        return [
            {
                "source": names[0][s],
                "target": names[1][d],
                "effect": round(float(self.effect[s, d]), 4) if self.measured else None,
            }
            for s, d in zip(src[order].tolist(), dst[order].tolist())
        ]

    def heads(self) -> Tensor:
        """``[layer, head]``: the effects of the edges that leave each attention head, added up."""
        out = (self.effect * self.mask).sum(1)
        return torch.stack([out[self.layout.attn_src(l)] for l in range(self.layout.n_layers)])

    def to_dot(self, k: int = 60) -> str:
        """The ``k`` strongest edges as a Graphviz graph."""
        lines = ["digraph circuit {", "  rankdir=BT; node [shape=box, style=rounded];"]
        lines += [f'  "{a}" -> "{b}"' + (f' [label="{v:+.2f}"];' if self.measured else ";") for a, b, v in self._arrows(k)]
        return "\n".join([*lines, "}"])

    def _arrows(self, k: int) -> list[tuple[str, str, Optional[float]]]:
        """The ``k`` strongest edges.  What a head reads as query, key and value becomes one arrow."""
        merged: dict[tuple[str, str], float] = {}
        for e in self.edges(k):
            pair = (e["source"], e["target"].partition("<")[0])
            merged[pair] = merged.get(pair, 0.0) + (e["effect"] or 0.0)
        return [(a, b, v if self.measured else None) for (a, b), v in merged.items()]

    def to_svg(self, k: int = 150, colours: Optional[dict] = None, fluid: bool = False) -> str:
        """The ``k`` strongest edges as a picture, from the input at the bottom to the logits on top."""
        from .viz import diagram

        title, _, numbers = repr(self).partition("\n")[0].removeprefix("Circuit: ").partition(", ")
        note = f"The {k} strongest are drawn. " if len(self) > k else ""
        note += "Red connections help the answer, blue ones work against it." if self.measured else ""
        return diagram(self.layout.n_layers, self.layout.n_heads, self._arrows(k), title=f"{title}, {numbers}", note=note,
                       colours=colours, fluid=fluid)  # fmt: skip

    def to_html(self) -> str:
        """A heatmap of :meth:`heads`."""
        from .viz import heatmap

        lay = self.layout
        if not self.measured:
            raise ValueError("this circuit has no numbers yet: circuit = m.measure(circuit, pair)")
        title = f"{len(self):,} edges, faithfulness {self.faithfulness:.2f}: effect of the edges that leave each head"
        return heatmap(self.heads().tolist(), range(lay.n_layers), range(lay.n_heads), row_name="layer", column_name="head",
                       title=title)  # fmt: skip

    def _repr_svg_(self) -> str:
        return self.to_svg(fluid=True)

    def __repr__(self) -> str:
        share = len(self) / self.layout.n_edges
        line = f"Circuit: {len(self):,} of {self.layout.n_edges:,} edges ({share:.1%})"
        if not self.measured:
            return f"{line}, not measured yet: m.measure(circuit, pair)"
        kind = {True: "held-out ", False: "training ", None: ""}[self.held_out]
        lines = [f"{line}, faithfulness {self.faithfulness:.2f} on {plural(self.prompts, kind + 'prompt')}"]
        lines += [f"  {e['source']:>8} -> {e['target']:<12} effect {e['effect']:+.3f}" for e in self.edges(8)]
        return "\n".join(lines)

    # ---- files and the Hugging Face Hub --------------------------------------------------------
    def save(self, folder: Union[str, Path], title: str = "") -> Path:
        """Write the circuit and a page that describes it into a folder.  :meth:`load` reads it again."""
        from .share import save

        return save(self, folder, title)

    @classmethod
    def load(cls, source: Union[str, Path], file: Optional[str] = None, revision: Optional[str] = None) -> "Circuit":
        """Open a circuit from a folder, a file or the Hugging Face Hub.

        >>> Circuit.load("someone/their-circuit")
        >>> Circuit.load("samartho4/conewise-mib-circuits", "circuits/abs-True/ioi_gpt2/0.01_edges.pt")

        Circuits of the Mechanistic Interpretability Benchmark are read too.  Those have no numbers, but
        ``m.measure(circuit, pair)`` tests any circuit on your own prompts.
        """
        from .share import load

        return load(source, file, revision)

    def push_to_hub(self, repo_id: str, title: str = "", *, private: bool = False, token: Optional[str] = None) -> str:
        """Share the circuit as ``you/some-name`` on the Hugging Face Hub and return its address.

        The page shows the numbers, the strongest edges and up to four of the prompts.  Log in first, with
        ``hf auth login`` or, in a notebook, ``huggingface_hub.login()``.
        """
        from .share import push

        return push(self, repo_id, title, private, token)


def find_circuit(
    kernel: EdgeKernel,
    prompts: PairBatch,
    size: float = 0.01,
    objective: str = "match",
    steps: Optional[int] = None,
    seed: int = 0,
    progress: Optional[Callable[[str], None]] = None,
) -> Circuit:
    """Search one circuit of at most ``size`` (a fraction) of all edges.

    ``objective="match"`` looks for the logit difference of the model, prompt by prompt; ``"maximise"`` for the
    largest one.  ``steps`` is the effort: rounds of swaps at the final size for ``"match"`` (default 8), gradient
    steps per size for ``"maximise"`` (default 50).  Every fourth prompt is held out to measure the result.
    """
    if objective not in ("match", "maximise"):
        raise ValueError("objective must be 'maximise' or 'match'")
    if not 0 < size < 1:
        raise ValueError(f"size is a fraction of all edges between 0 and 1, not {size}")
    if budget(kernel.layout, size) < 1:
        raise ValueError(f"{size:g} of {kernel.layout.n_edges:,} edges is less than one edge")
    n = len(prompts)
    held_out = n >= 8
    shuffled = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    valid, train = (prompts.take(shuffled[: n // 4]), prompts.take(shuffled[n // 4 :])) if held_out else (prompts, prompts)
    if objective == "match":
        from .match import MatchConfig, MatchSearch

        config = MatchConfig(sizes=(size,), rounds=8 if steps is None else steps, seed=seed)
        mask = MatchSearch(kernel, train, config, progress=progress).run()[size].to(kernel.device)
    else:
        sizes = (*(p for p in reversed(FRACTIONS) if p > size), size)
        config = SearchConfig(sizes, 50 if steps is None else steps, batch_size=min(16, len(train)), seed=seed)
        mask = CircuitSearch(kernel, train, valid, config, progress=progress).run()[size].to(kernel.device)
    return measure_circuit(kernel, mask, prompts, valid, held_out)


def measure_circuit(
    kernel: EdgeKernel,
    mask: Tensor,
    prompts: PairBatch,
    valid: Optional[PairBatch] = None,
    held_out: Optional[bool] = None,
) -> Circuit:
    """The effects of the edges of a circuit on ``prompts``, and its faithfulness on ``valid`` (by default the same)."""
    valid, mask = prompts if valid is None else valid, mask.bool().to(kernel.device)
    effect, count = kernel.empty_mask(), 0
    for idx in kernel.micro_batches(prompts, grad=True):
        effect += kernel.value_and_grad(mask.to(kernel.dtype), prompts.take(idx).to(kernel.device))[1] * len(idx)
        count += len(idx)
    full, empty, found = kernel.scores([kernel.full_mask(), kernel.empty_mask(), mask], valid).mean(1)
    faithfulness = float((found - empty) / (full - empty))
    effect = (effect / count).float().cpu()
    return Circuit(mask.cpu(), effect, kernel.layout, faithfulness, len(valid), held_out, d_model=kernel.d_model)
