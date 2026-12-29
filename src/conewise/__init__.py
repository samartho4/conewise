"""conewise: interpretability infrastructure that recomputes only what an intervention can change."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

__version__ = "0.3.1"

# Names are imported on first use: torch and transformers take seconds to load, and the command line
# and the MCP server should start at once.
_EXPORTS = {
    "circuits": ("Circuit", "CircuitSearch", "SearchConfig", "attribute_edges", "find_circuit", "measure_circuit", "top_edges"),
    "edges": ("CompiledCircuit", "EdgeKernel", "EdgeLayout", "PairBatch", "UnsupportedArchitecture", "fast_dtype"),
    "match": ("MatchConfig", "MatchSearch"),
    "metrics": ("Metric", "kl_from", "log_prob", "logit", "logit_diff", "prob"),
    "model": ("Model", "Pair", "load"),
    "plan": ("CostModel", "Plan"),
    "sweep": ("Add", "Apply", "Constant", "Do", "Grid", "Op", "ProjectOut", "Replace"),
}
_MODULE_OF = {name: module for module, names in _EXPORTS.items() for name in names}
__all__ = sorted(_MODULE_OF)

if TYPE_CHECKING:
    from .circuits import Circuit, CircuitSearch, SearchConfig, attribute_edges, find_circuit, measure_circuit, top_edges  # noqa: F401
    from .edges import CompiledCircuit, EdgeKernel, EdgeLayout, PairBatch, UnsupportedArchitecture, fast_dtype  # noqa: F401
    from .match import MatchConfig, MatchSearch  # noqa: F401
    from .metrics import Metric, kl_from, log_prob, logit, logit_diff, prob  # noqa: F401
    from .model import Model, Pair, load  # noqa: F401
    from .plan import CostModel, Plan  # noqa: F401
    from .sweep import Add, Apply, Constant, Do, Grid, Op, ProjectOut, Replace  # noqa: F401


def __getattr__(name: str):
    if name in _MODULE_OF:
        value = getattr(importlib.import_module(f".{_MODULE_OF[name]}", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
