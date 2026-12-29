"""Interventions, tables of them, and the grids of results they produce."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Optional, Sequence, Union

import numpy as np
import torch
from torch import Tensor

from ._names import plural
from .engine import HEAD_SITES, SITES, Edit, Engine, Run
from .metrics import Metric
from .plan import Batch, CostModel, Plan, make_plan
from .viz import heatmap

ALL, NOWHERE = -1, -2


# --------------------------------------------------------------------------------------------------
# Operations: what happens to the activation
# --------------------------------------------------------------------------------------------------
class Op:
    """Maps current activations to new ones.  Subclasses may also say where they change nothing."""

    def __call__(self, cur: Tensor, examples: Tensor, positions, units, window, cells: Tensor) -> Tensor:
        raise NotImplementedError

    def changes(self, base: Run, site: str, layer: int) -> Optional[Tensor]:
        """Boolean ``[B, T, (units)]``: where this op changes the base activation (``None``: assume all)."""
        return None


class Replace(Op):
    """Set activations to the values recorded in another run: activation patching."""

    def __init__(self, source: Run, site: str, layer: int):
        self.value = source.activation(site, layer)
        self.pattern = site == "pattern"  # as wide as the prompt, while a replay stops at the last position it needs

    def __call__(self, cur, examples, positions, units, window, cells):
        v = self.value[..., : cur.shape[-1]] if self.pattern else self.value
        if positions is None:
            return v[examples, window] if units is None else v[examples, window, units]
        return v[examples, positions] if units is None else v[examples, positions, units]

    def changes(self, base, site, layer):
        if type(self).__call__ is not Replace.__call__ and type(self).changes is Replace.changes:
            return None  # a subclass that does something else may also change activations that are equal
        return (self.value != base.activation(site, layer)).any(-1)


class Constant(Op):
    """Set activations to a fixed value, broadcast to the site's shape (``0`` for zero ablation)."""

    def __init__(self, value: Union[float, Tensor]):
        self.value = value

    def __call__(self, cur, examples, positions, units, window, cells):
        v = self.value
        if isinstance(v, Tensor):
            v = v.to(cur.device, cur.dtype)
            one = cur.dim() - (2 if positions is None else 1)  # dimensions of one selected activation
            if units is not None and v.dim() == one + 1:
                v = v[units]
                v = v[:, None] if positions is None else v
            return v.expand_as(cur)
        return torch.full_like(cur, float(v))


class Add(Op):
    """Add ``coefficient[cell] * vector``: activation steering."""

    def __init__(self, vector: Tensor, coefficient: Union[float, Tensor] = 1.0):
        self.vector, self.coefficient = vector, coefficient

    def __call__(self, cur, examples, positions, units, window, cells):
        c = self.coefficient
        c = c.to(cur.device, cur.dtype)[cells].view(-1, *[1] * (cur.dim() - 1)) if isinstance(c, Tensor) else c
        return cur + c * self.vector.to(cur.device, cur.dtype)


class ProjectOut(Op):
    """Remove the component along a direction: directional ablation."""

    def __init__(self, direction: Tensor):
        self.d = direction / direction.norm()

    def __call__(self, cur, examples, positions, units, window, cells):
        d = self.d.to(cur.device, cur.dtype)
        return cur - (cur @ d)[..., None] * d


class Apply(Op):
    """A function of the current activation.

    ``fn`` gets many interventions and prompts at once, and only the positions that are recomputed, so it
    must treat every vector (the last dimension) on its own.  It cannot, for example, take a mean over prompts.
    """

    def __init__(self, fn: Callable[[Tensor], Tensor]):
        self.fn = fn

    def __call__(self, cur, examples, positions, units, window, cells):
        return self.fn(cur)


@dataclass(frozen=True)
class Do:
    """One intervention: apply ``op`` at ``site`` of ``layer``.

    ``unit`` is a head (or MLP neuron) index, ``None`` for all.  ``pos`` is a position, one position per
    example, or ``None`` for every position.
    """

    site: str
    layer: int
    op: Op
    unit: Optional[int] = None
    pos: Union[int, Tensor, None] = None


# --------------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------------
@dataclass
class Grid:
    """Metric values for every intervention of a sweep.

    ``values`` has one axis per entry of ``axes`` and a last axis over prompts.  ``base`` is the metric
    without any intervention and ``target`` the metric of the run the patches came from.
    """

    values: Tensor
    axes: list  # [(name, labels), ...]
    base: Tensor
    target: Optional[Tensor]
    site: str
    plan: Plan
    tokens: Optional[list] = None  # token at each position, when every prompt has the same one

    def mean(self) -> Tensor:
        """Metric averaged over prompts."""
        return self.values.mean(-1)

    def effect(self) -> Tensor:
        """Share of the gap between base and target that each intervention closes (0 = none, 1 = all)."""
        base = self.base.mean()
        if self.target is None:
            return self.mean() - base
        gap = self.target.mean() - base
        size = max(float(self.base.abs().max()), float(self.target.abs().max()), 1e-6)
        if not abs(float(gap)) > 1e-5 * size:  # nothing to close: a share of it is not defined
            return torch.full_like(self.mean(), float("nan"))
        return (self.mean() - base) / gap

    def top(self, k: int = 10) -> list[dict]:
        """The ``k`` interventions with the largest absolute effect."""
        e = self.effect()
        flat = e.flatten()
        out = []
        for i in flat.abs().nan_to_num(nan=-1.0).topk(min(k, flat.numel())).indices.tolist():
            idx = np.unravel_index(i, e.shape)
            out.append({name: labels[j] for (name, labels), j in zip(self.axes, idx)} | {"effect": round(flat[i].item(), 4)})
        return out

    def to_html(self, title: Optional[str] = None) -> str:
        """The effects as a heatmap in plain HTML (grids with one or two axes)."""
        e = self.effect()
        if e.dim() > 2:
            raise ValueError("to_html() draws at most two axes; index the grid first, for example one layer")
        axes = [(name, self._labels(name, labels)) for name, labels in self.axes]
        if e.dim() == 1:
            e, axes = e[:, None], [axes[0], (self.site, [""])]
        (row_name, rows), (column_name, columns) = axes
        what = "share of the gap closed" if self.target is not None else "change of the metric"
        n = self.values.shape[-1]
        title = title if title is not None else f"{self.site}: {what}, {'mean of ' if n > 1 else ''}{plural(n, 'prompt')}"
        return heatmap(e.tolist(), rows, columns, row_name=row_name, column_name=column_name, title=title)

    def _repr_html_(self) -> Optional[str]:
        return self.to_html() if len(self.axes) <= 2 and self.mean().numel() <= 20_000 else None

    def _labels(self, name: str, labels: list) -> list:
        if name != "position" or self.tokens is None:
            return labels
        return [f"{i} {self.tokens[i]}" if 0 <= i < len(self.tokens) and self.tokens[i] is not None else i for i in labels]

    def __repr__(self) -> str:
        shape = " x ".join(f"{len(labels)} {name}" for name, labels in self.axes)
        lines = [f"Grid({self.site}: {shape}, {plural(self.values.shape[-1], 'prompt')})"]
        for row in self.top(5):
            where = ", ".join(f"{k} {v}" for k, v in row.items() if k != "effect")
            lines.append(f"  {where:<32} effect {row['effect']:+.3f}")
        return "\n".join(lines)


# --------------------------------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------------------------------
@torch.no_grad()
def execute(
    engine: Engine,
    base: Run,
    cells: Sequence[Sequence[Do]],
    metric: Metric,
    read: Tensor,
    *,
    naive: bool = False,
    reuse_positions: bool = True,
    cost: Optional[CostModel] = None,
    attention_mask: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor, Plan]:
    """Metric value of every cell on every example: ``(values [cells, B], base [B], plan)``."""
    lay, dev = engine.layout, engine.device
    B, T = base.shape
    L = lay.n_layers
    read = read.to(dev)
    allex = torch.arange(B, device=dev)
    tokens = None if metric.tokens is None else metric.tokens.to(dev)

    def evaluate(final_at_read: Tensor, ex: Tensor) -> Tensor:
        z = engine.logits(final_at_read, None if tokens is None else tokens[ex])
        return metric.fn(z if z.dtype == torch.float64 else z.float(), ex)

    if int(read.min()) < 0 or int(read.max()) >= T:
        raise ValueError(f"read positions must be between 0 and {T - 1}, got {read.tolist()}")
    cells = [[_checked(d, L, T) for d in ds] for ds in cells]
    base_value = evaluate(base.resid[L][allex, read], allex)
    lines = [(c, d) for c, ds in enumerate(cells) for d in ds]
    values = base_value[None].repeat(len(cells), 1)

    if naive:
        for c, ds in enumerate(cells):
            edits = [_edit(d, c, allex, allex) for d in ds]
            final = engine.forward_with(base.input_ids, edits, attention_mask)
            values[c] = evaluate(final[allex, read], allex)
        rows, zeros = np.arange(len(cells) * B), np.zeros(len(cells) * B, dtype=np.int64)
        plan = Plan(len(cells), B, L, T, rows // B, rows % B, zeros, zeros, [Batch(0, T, rows)])
        return values, base_value, plan

    # Which (cell, example) pairs change anything, from which layer and position on?
    entry = np.full((len(cells), B), L + 1, dtype=np.int64)
    start = np.full((len(cells), B), T, dtype=np.int64)
    read_np = read.cpu().numpy()
    dead_any = np.zeros((len(cells), B), dtype=bool)
    memo: dict = {}
    for c, d in lines:
        first = _first_change(d, base, memo, B, T)  # [B], T where nothing changes
        # After the last attention layer, only the read position itself matters.
        reaches = first <= read_np
        if d.layer >= L or (d.layer == L - 1 and d.site not in ("resid_pre", "k", "v")):
            only_here = first == read_np if d.pos is not None else (first <= read_np)
            reaches &= only_here
        dead_any[c] |= (first < T) & ~reaches
        live = (first < T) & reaches
        entry[c] = np.where(live, np.minimum(entry[c], d.layer), entry[c])
        start[c] = np.where(live, np.minimum(start[c], first), start[c])
    live = entry <= L
    cell_idx, ex_idx = np.nonzero(live)
    stop = int(read_np.max()) + 1
    row_start = start[live] if reuse_positions else np.zeros(len(cell_idx), dtype=np.int64)
    plan = make_plan(
        len(cells), B, L, T, cell_idx, ex_idx, entry[live], row_start, stop,
        cost or CostModel.for_device(dev.type, lay.d_model),
        no_op=int((~live & ~dead_any).sum()), dead=int((~live & dead_any).sum()),
    )  # fmt: skip

    by_layer: dict[int, list] = {}
    for c, d in lines:
        by_layer.setdefault(d.layer, []).append((c, d))
    for batch in plan.batches:
        rc, re = cell_idx[batch.rows], ex_idx[batch.rows]
        rows_of: dict[int, np.ndarray] = {}
        order = np.argsort(rc, kind="stable")
        uniq, first_at = np.unique(rc[order], return_index=True)
        for u, chunk in zip(uniq, np.split(order, first_at[1:])):
            rows_of[int(u)] = chunk
        examples = torch.as_tensor(re, device=dev)

        def edits(layer: int, n: int, rows_of=rows_of, re=re, batch=batch):
            groups: dict = {}
            nth: dict = {}  # edits of one cell at one site must run in the order given
            for c, d in by_layer.get(layer, ()):
                rows = rows_of.get(c)
                if rows is None:
                    continue
                nth[c, d.site] = k = nth.get((c, d.site), -1) + 1
                rows = rows[rows < n]  # the others join the batch at a later layer
                if len(rows):
                    groups.setdefault((k, d.site, id(d.op), d.pos is None, d.unit is None), []).append((c, d, rows))
            merged = [_merge(groups[key], re, dev, batch.start, batch.stop) for key in sorted(groups, key=lambda key: key[0])]
            return [e for e in merged if len(e.rows)]

        final = engine.replay(base, examples, torch.as_tensor(plan.row_entry[batch.rows]), edits, batch.start, batch.stop)
        at_read = final[torch.arange(len(examples), device=dev), read[examples] - batch.start]
        values[torch.as_tensor(rc, device=dev), examples] = evaluate(at_read, examples)
    return values, base_value, plan


def _checked(d: Do, n_layers: int, T: Optional[int] = None) -> Do:
    """Refuse interventions on something that does not exist; count negative integer positions from the end."""
    if d.site not in SITES:
        raise ValueError(f"unknown site {d.site!r}; choose one of {SITES}")
    last = n_layers if d.site == "resid_pre" and T is not None else n_layers - 1
    if not 0 <= d.layer <= last:
        raise ValueError(f"layer {d.layer} of site {d.site!r} does not exist; layers go from 0 to {last}")
    if T is not None and d.pos is not None:
        if isinstance(d.pos, Tensor):  # per example; negative means "not in this example"
            if int(d.pos.max()) >= T:
                raise ValueError(f"position {int(d.pos.max())} is past the end of prompts with {T} tokens")
        elif not -T <= d.pos < T:
            raise ValueError(f"position {d.pos} is outside prompts with {T} tokens")
        elif d.pos < 0:
            return replace(d, pos=d.pos + T)
    return d


def _first_change(d: Do, base: Run, memo: dict, B: int, T: int) -> np.ndarray:
    """Per example, the first position the intervention changes (``T`` if it changes nothing)."""
    key = (id(d.op), d.site, d.layer)
    if key not in memo:
        m = d.op.changes(base, d.site, d.layer)
        memo[key] = None if m is None else m.cpu().numpy()
    m = memo[key]
    if d.pos is None:
        if m is None:
            return np.zeros(B, dtype=np.int64)
        m = m[:, :, d.unit] if d.unit is not None and m.ndim == 3 else (m.any(-1) if m.ndim == 3 else m)
        return np.where(m.any(1), m.argmax(1), T)
    pos = d.pos.cpu().numpy() if isinstance(d.pos, Tensor) else np.full(B, d.pos)
    ok = (pos >= 0) & (pos < T)
    if m is not None:
        at = m[np.arange(B), np.clip(pos, 0, T - 1)]
        ok &= at[:, d.unit] if d.unit is not None and at.ndim == 2 else (at.any(-1) if at.ndim == 2 else at)
    return np.where(ok, pos, T)


def _edit(d: Do, cell: int, rows: Tensor, examples: Tensor) -> Edit:
    dev = rows.device
    pos = None if d.pos is None else (d.pos.to(dev)[examples] if isinstance(d.pos, Tensor) else torch.full_like(rows, d.pos))
    if pos is not None:
        keep = pos >= 0
        rows, examples, pos = rows[keep], examples[keep], pos[keep]
    unit = None if d.unit is None else torch.full_like(rows, d.unit)
    cells = torch.full_like(rows, cell)
    return Edit(d.site, d.layer, rows, examples, pos, unit, lambda cur, ex, p, u, w: d.op(cur, ex, p, u, w, cells))


def _merge(group: list, examples: np.ndarray, dev, start: int, stop: int) -> Edit:
    """Edits that share site, layer and operation become one indexed update."""
    d0 = group[0][1]
    rows = np.concatenate([r for _, _, r in group])
    n = [len(r) for _, _, r in group]
    index = {"rows": rows, "ex": examples[rows], "cells": np.repeat([c for c, _, _ in group], n)}
    if d0.unit is not None:
        index["units"] = np.repeat([d.unit for _, d, _ in group], n)
    if d0.pos is not None:
        index["pos"] = np.concatenate(
            [d.pos.cpu().numpy()[examples[r]] if isinstance(d.pos, Tensor) else np.full(len(r), d.pos) for _, d, r in group]
        )
        keep = (index["pos"] >= start) & (index["pos"] < stop)  # outside the replayed positions nothing changes
        if not keep.all():
            index = {k: v[keep] for k, v in index.items()}
    t = {k: torch.as_tensor(v, device=dev) for k, v in index.items()}
    cells = t["cells"]
    return Edit(d0.site, d0.layer, t["rows"], t["ex"], t.get("pos"), t.get("units"),
                lambda cur, e, p, u, w: d0.op(cur, e, p, u, w, cells))  # fmt: skip


__all__ = ["Add", "Apply", "Constant", "Do", "Grid", "HEAD_SITES", "Op", "ProjectOut", "Replace", "execute"]
