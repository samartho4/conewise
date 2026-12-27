"""The circuit localization track of the Mechanistic Interpretability Benchmark (MIB).

Loads the benchmark's prompts, scores circuits with its two metrics, and reads and writes its circuit
format.  Prompts, filtering, tokenisation and metrics follow https://github.com/hannamw/MIB-circuit-track
(Mueller et al., 2025); ``tests/test_mib.py`` checks the numbers against the official code's output.

A circuit is scored at nine sizes, from 0.1% to 50% of all edges.  At each size ``k`` its *faithfulness*
is ``f(k) = (m(circuit) - m(empty)) / (m(model) - m(empty))`` with ``m`` the mean logit difference.

* **CPR** is the area under ``f``; higher is better.  It is unbounded: a circuit that amplifies the
  behaviour beyond the full model scores above 1.
* **CMD** is the area between ``f`` and 1; lower is better and 0 means "behaves like the model".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence, Union

import torch
from torch import Tensor

from .edges import EdgeKernel, EdgeLayout, PairBatch

FRACTIONS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)

MODELS = {
    "gpt2": "openai-community/gpt2",
    "qwen2.5": "Qwen/Qwen2.5-0.5B",
    "gemma2": "google/gemma-2-2b",
    "llama3": "meta-llama/Llama-3.1-8B",
}
TASKS = {
    "ioi": ("mib-bench/ioi", None),
    "mcqa": ("mib-bench/copycolors_mcqa", "4_answer_choices"),
    "arithmetic_addition": ("mib-bench/arithmetic_addition", None),
    "arithmetic_subtraction": ("mib-bench/arithmetic_subtraction", None),
    "arc_easy": ("mib-bench/arc_easy", None),
    "arc_challenge": ("mib-bench/arc_challenge", None),
}


# --------------------------------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------------------------------
def _ioi(row, n_tokens, first):
    meta = row["metadata"]
    names = [f" {meta[k]}" for k in ("indirect_object", "subject", "random_c")]
    if len({n_tokens(x) for x in names}) != 1:
        return None
    return row["prompt"], row["s2_io_flip_counterfactual"]["prompt"], first(names[0]), first(names[1])


def _choice(row, n_tokens, first):
    other = row["symbol_counterfactual"]
    right = str(row["choices"]["label"][row["answerKey"]])
    wrong = str(other["choices"]["label"][other["answerKey"]])
    if n_tokens(right) != n_tokens(wrong):
        return None
    return row["prompt"], other["prompt"], first(right), first(wrong)


def _arithmetic(operator):
    def f(row, n_tokens, first):
        other = row["random_counterfactual"]
        if row["operator"] != operator or other is None or other["prompt"] is None:
            return None
        right, wrong = str(row["label"]), str(other["label"])
        if n_tokens(right) != 1 or n_tokens(wrong) != 1:
            return None
        return row["prompt"], other["prompt"], first(right), first(wrong)

    return f


_READERS = {
    "ioi": _ioi,
    "mcqa": _choice,
    "arc_easy": _choice,
    "arc_challenge": _choice,
    "arithmetic_addition": _arithmetic("+"),
    "arithmetic_subtraction": _arithmetic("-"),
}


def load_pairs(task: str, split: str, tokenizer, limit: Optional[int] = None) -> PairBatch:
    """Prompts of one task and split, tokenised like the official pipeline (one BOS token, right-padded)."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; choose from {sorted(TASKS)}")
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError("loading MIB prompts needs the datasets package: pip install 'conewise[bench]'") from e
    name, config = TASKS[task]
    return pairs_from_rows(task, load_dataset(name, config, split=split), tokenizer, limit)


def pairs_from_rows(task: str, rows: Iterable[Mapping], tokenizer, limit: Optional[int] = None) -> PairBatch:
    """The same for rows of your own, in the format of the benchmark's datasets.

    ``PairBatch.kind`` is the sentence template, or the position of the right answer for multiple choice.
    """
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id

    def ids(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    found, kinds = [], []
    for row in rows:
        r = _READERS[task](row, lambda t: len(ids(t)), lambda t: ids(t)[0])
        if r is not None:
            a, b = [bos, *ids(r[0])], [bos, *ids(r[1])]
            if len(a) != len(b):
                raise ValueError(f"prompt and counterfactual differ in length: {r[0]!r}")
            found.append((a, b, r[2], r[3]))
            kinds.append(str(row.get("template") or row.get("answerKey")))
        if limit is not None and len(found) == limit:
            break
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    T = max(len(a) for a, *_ in found)
    clean = torch.full((len(found), T), pad)
    corrupt = clean.clone()
    for i, (a, b, *_) in enumerate(found):
        clean[i, : len(a)], corrupt[i, : len(b)] = torch.tensor(a), torch.tensor(b)
    last = torch.tensor([len(a) - 1 for a, *_ in found])
    order = {k: i for i, k in enumerate(sorted(set(kinds)))}
    answers = torch.tensor([[right, wrong] for *_, right, wrong in found])
    return PairBatch(clean, corrupt, last, answers, torch.tensor([order[k] for k in kinds]))


# --------------------------------------------------------------------------------------------------
# Scores
# --------------------------------------------------------------------------------------------------
def budget(layout: EdgeLayout, fraction: float) -> int:
    """Largest number of edges a circuit of this size may have."""
    return int(fraction * layout.n_edges)


def areas(faithfulness: Sequence[float]) -> tuple[float, float]:
    """``(CPR, CMD)`` from the faithfulness at the nine sizes; the full model (size 1, value 1) is added."""
    x, f = (*FRACTIONS, 1.0), (*faithfulness, 1.0)
    if len(f) != len(x):
        raise ValueError(f"expected {len(FRACTIONS)} values, got {len(faithfulness)}")
    cpr = cmd = 0.0
    for i in range(len(x) - 1):
        w = (x[i + 1] - x[i]) / 2
        cpr += w * (f[i] + f[i + 1])
        cmd += w * (abs(1 - f[i]) + abs(1 - f[i + 1]))
    return cpr, cmd


@dataclass
class Score:
    cpr: float
    cmd: float
    faithfulness: list
    n_edges: list
    model: float  # mean logit difference of the full model
    empty: float  # mean logit difference with every edge replaced
    n_prompts: int
    per_prompt: Tensor  # [sizes, prompts] logit difference of each circuit
    per_prompt_model: Tensor

    def __repr__(self) -> str:
        f = " ".join(f"{x:.3f}" for x in self.faithfulness)
        return f"Score(CPR {self.cpr:.4f}, CMD {self.cmd:.4f}, {self.n_prompts} prompts, f = [{f}])"


def score(kernel: EdgeKernel, circuits: Mapping[float, Tensor], prompts: PairBatch) -> Score:
    """Score nine circuits, one per size in :data:`FRACTIONS`."""
    missing = [p for p in FRACTIONS if p not in circuits]
    if missing:
        raise ValueError(f"no circuit for sizes {missing}")
    masks = [circuits[p].bool() & kernel.layout.real for p in FRACTIONS]
    sizes = [int(m.sum()) for m in masks]
    for p, n in zip(FRACTIONS, sizes):
        if n > budget(kernel.layout, p):
            raise ValueError(f"circuit for size {p} has {n} edges; the limit is {budget(kernel.layout, p)}")
    ld = kernel.scores([kernel.full_mask(), kernel.empty_mask(), *masks], prompts)
    model, empty = ld[0].mean().item(), ld[1].mean().item()
    f = [(x.mean().item() - empty) / (model - empty) for x in ld[2:]]
    return Score(*areas(f), f, sizes, model, empty, len(prompts), ld[2:], ld[0])


# --------------------------------------------------------------------------------------------------
# Official circuit files
# --------------------------------------------------------------------------------------------------
def save_circuits(folder: Union[str, Path], circuits: Mapping[float, Tensor], layout: EdgeLayout, d_model: int) -> list[Path]:
    """Write one ``<fraction>_edges.pt`` per size, readable by ``eap.graph.Graph.from_pt``."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cfg = {"n_layers": layout.n_layers, "n_heads": layout.n_heads, "parallel_attn_mlp": layout.parallel, "d_model": d_model}
    out = []
    for p, m in sorted(circuits.items()):
        m = layout.prune(m)
        nodes = m.any(1)
        nodes[0] = True
        path = folder / f"{p}_edges.pt"
        torch.save(
            {"cfg": cfg, "src_nodes": layout.src_names, "dst_nodes": layout.dst_names, "edges_scores": m.float(),
             "edges_in_graph": m, "nodes_in_graph": nodes}, path,
        )  # fmt: skip
        out.append(path)
    return out


def load_circuits(folder: Union[str, Path]) -> dict[float, Tensor]:
    """Read what :func:`save_circuits` wrote (never unpickles arbitrary objects)."""
    out = {}
    for path in sorted(Path(folder).glob("*_edges.pt")):
        out[float(path.name.removesuffix("_edges.pt"))] = torch.load(path, weights_only=True)["edges_in_graph"].bool()
    if not out:
        raise FileNotFoundError(f"no *_edges.pt files in {folder}")
    return out
