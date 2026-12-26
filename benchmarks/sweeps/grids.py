"""The four sweeps, and how to pick a fair part of one.  Standard library only: every interpreter imports this.

A sweep is a grid.  Its last axis is a *row* (all positions of one layer, all heads of one layer, or all
positions of one head).  When a contender is too slow for the time budget it runs some of the rows and the
rest is extrapolated, so rows are the unit in which work is handed out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

GOLDEN = (math.sqrt(5) - 1) / 2

# name -> (activation that is patched, axes of the grid, what it is)
WORKLOADS = {
    "resid": ("resid_pre", ("layer", "position"), "residual stream entering each layer, at each position"),
    "z": ("z", ("layer", "head"), "output of each attention head, at all positions together"),
    "mlp": ("mlp_out", ("layer", "position"), "output of each MLP, at each position"),
    "z_pos": ("z", ("layer", "head", "position"), "output of each attention head, at each position"),
}


@dataclass(frozen=True)
class Work:
    """Some or all rows of one sweep.  ``rows`` holds the index of each row on every axis but the last."""

    name: str
    shape: tuple
    rows: tuple
    limit: int | None = None  # stop after this many cells; used only while choosing a batch size

    @property
    def site(self) -> str:
        return WORKLOADS[self.name][0]

    @property
    def axes(self) -> tuple:
        return WORKLOADS[self.name][1]

    @property
    def is_full(self) -> bool:
        return self.limit is None and len(self.rows) == math.prod(self.shape[:-1])

    def cells(self) -> list:
        """``(layer, head, position)`` of every cell, row by row.  ``None`` stands for "all of them"."""
        out = []
        for row in self.rows:
            for last in range(self.shape[-1]):
                at = dict(zip(self.axes, (*row, last), strict=True))
                out.append((at["layer"], at.get("head"), at.get("position")))
        return out[: self.limit]


def grid_shape(name: str, n_layers: int, n_heads: int, n_positions: int) -> tuple:
    size = {"layer": n_layers, "head": n_heads, "position": n_positions}
    return tuple(size[axis] for axis in WORKLOADS[name][1])


def some_rows(name: str, shape: tuple, n: int | None = None) -> Work:
    """A sweep restricted to ``n`` of its rows, spread evenly over the layers (all rows if ``n`` is None).

    The choice is nested: the rows picked for a small ``n`` are among those picked for a larger one, so two
    contenders that finish different amounts of work can still be compared with each other.  Sorting the
    fractional parts of multiples of the golden ratio has both properties, and starts in the middle layers.
    """
    every = list(product(*(range(k) for k in shape[:-1])))
    if n is None or n >= len(every):
        return Work(name, tuple(shape), tuple(every))
    order = sorted(range(len(every)), key=lambda i: ((i + 1) * GOLDEN) % 1.0)
    return Work(name, tuple(shape), tuple(every[i] for i in sorted(order[: max(1, n)])))
