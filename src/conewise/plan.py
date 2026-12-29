"""Turn a set of interventions into the cheapest set of replays that answers all of them.

Think of it as a query planner.  You say *what* you want patched; the planner decides what has to be
computed.  It drops work that cannot change the answer, shares work between interventions, and groups
what is left into batches.  ``Plan.explain()`` shows the result, like ``EXPLAIN`` in a database.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ._names import plural


@dataclass(frozen=True)
class CostModel:
    """Cost of one layer call: ``overhead + row_positions`` (units: one row at one position).

    ``overhead`` is what launching a layer call costs in those units.  ``max_row_positions`` caps a
    batch.  CPUs like batches that stay in cache; GPUs like few, large ones.
    """

    overhead: float
    max_row_positions: int

    @classmethod
    def for_device(cls, device_type: str, d_model: int) -> "CostModel":
        if device_type == "cpu":
            return cls(overhead=max(1.0, 6 * 768 / d_model), max_row_positions=max(64, int(1024 * 768 / d_model)))
        return cls(overhead=2048 * 768 / d_model, max_row_positions=int(262_144 * 768 / d_model))


@dataclass
class Batch:
    """Rows replayed together: positions ``start:stop``, each row from its own entry layer on."""

    start: int
    stop: int
    rows: np.ndarray  # indices into Plan.row_cell / Plan.row_example, sorted by entry layer


@dataclass
class Plan:
    n_cells: int
    n_examples: int
    n_layers: int
    n_positions: int
    row_cell: np.ndarray
    row_example: np.ndarray
    row_entry: np.ndarray
    row_start: np.ndarray
    batches: list[Batch] = field(default_factory=list)
    no_op: int = 0  # rows whose edit leaves the activation unchanged
    dead: int = 0  # rows whose edit cannot reach the position the metric reads

    @property
    def naive_work(self) -> int:
        """Layer-positions computed by one full forward pass per cell and example."""
        return self.n_cells * self.n_examples * self.n_layers * self.n_positions

    @property
    def work(self) -> int:
        """Layer-positions this plan computes."""
        total = 0
        for b in self.batches:
            total += int((self.n_layers - self.row_entry[b.rows]).sum()) * (b.stop - b.start)
        return total

    @property
    def layer_calls(self) -> int:
        return sum(int(self.n_layers - self.row_entry[b.rows].min()) for b in self.batches if len(b.rows))

    def explain(self) -> str:
        """What was skipped and shared, as a small table."""
        if not self.batches:
            return "nothing to replay"
        n = self.n_cells * self.n_examples
        live = n - self.no_op - self.dead
        by_layer = self.n_positions * int((self.n_layers - self.row_entry).sum())
        steps = [
            ("one full forward pass per intervention", self.naive_work),
            (f"skip {self.no_op + self.dead:,} of {n:,} that cannot matter", live * self.n_layers * self.n_positions),
            ("start at the layer that is edited", by_layer),
            ("recompute only positions after the edit", self.work),
        ]
        width = max(len(s) for s, _ in steps)
        lines = [
            f"{plural(self.n_cells, 'intervention')} x {plural(self.n_examples, 'prompt')}, "
            f"{self.n_layers} layers, {self.n_positions} positions"
        ]
        for s, w in steps:
            lines.append(f"  {s:<{width}}  {w:>14,} layer-positions  {w / max(1, self.naive_work):>7.1%}")
        ratio = self.naive_work / self.work if self.work else float("inf")
        lines.append(f"  -> {len(self.batches)} replays, {self.layer_calls} layer calls, {ratio:.1f}x less work")
        return "\n".join(lines)


def make_plan(
    n_cells: int,
    n_examples: int,
    n_layers: int,
    n_positions: int,
    cell: np.ndarray,
    example: np.ndarray,
    entry: np.ndarray,
    start: np.ndarray,
    stop: int,
    cost: CostModel,
    no_op: int = 0,
    dead: int = 0,
) -> Plan:
    """Group rows by start position, merging neighbours when extra positions cost less than extra calls."""
    plan = Plan(n_cells, n_examples, n_layers, n_positions, cell, example, entry, start, no_op=no_op, dead=dead)
    if not len(cell):
        return plan
    starts = np.unique(start)
    # rows alive at each layer, per distinct start: calls[g, l] = number of rows with entry <= l
    alive = np.stack([np.cumsum(np.bincount(entry[start == s], minlength=n_layers + 1))[:n_layers] for s in starts])
    G = len(starts)
    prefix = np.concatenate([np.zeros((1, n_layers), dtype=np.int64), np.cumsum(alive, 0)])
    best = np.full(G + 1, np.inf)
    best[0], cut = 0.0, np.zeros(G + 1, dtype=np.int64)
    for j in range(1, G + 1):
        for i in range(max(0, j - 64), j):
            rows = prefix[j] - prefix[i]
            work = rows.sum() * (stop - starts[i])
            calls = np.ceil(rows * (stop - starts[i]) / cost.max_row_positions).sum()
            c = best[i] + work + cost.overhead * calls
            if c < best[j]:
                best[j], cut[j] = c, i
    groups, j = [], G
    while j > 0:
        groups.append((cut[j], j))
        j = cut[j]
    for i, j in reversed(groups):
        s = int(starts[i])
        rows = np.flatnonzero((start >= s) & (start <= starts[j - 1]))
        rows = rows[np.argsort(entry[rows], kind="stable")]
        cap = max(1, cost.max_row_positions // max(1, stop - s))
        for k in range(0, len(rows), cap):
            plan.batches.append(Batch(s, stop, rows[k : k + cap]))
    return plan
