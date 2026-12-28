"""``conewise bench``: find and score circuits on the Mechanistic Interpretability Benchmark.

    conewise bench search --model gpt2 --task ioi --objective maximise --out circuits/ioi_gpt2
    conewise bench score circuits/ioi_gpt2 --model gpt2 --task ioi --split test
    conewise bench score circuits/ioi_llama3 --model llama3 --task ioi --device cuda --fast

Circuits are written in the benchmark's own file format, so the official evaluator reads them too.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

# This module is imported for every command, so nothing heavy is imported at the top.
MODELS = ("gpt2", "qwen2.5", "gemma2", "llama3")
TASKS = ("ioi", "mcqa", "arithmetic_addition", "arithmetic_subtraction", "arc_easy", "arc_challenge")

Outcome = tuple[int, Any, str]


def _load(args: argparse.Namespace, dtype):
    import gc

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from . import mib
    from .edges import EdgeKernel

    name = mib.MODELS[args.model]
    hf = AutoModelForCausalLM.from_pretrained(name, dtype="auto").eval()
    kernel = EdgeKernel.from_hf(hf, dtype, args.device.split(","))
    del hf  # the kernel keeps its own copy of what it needs
    gc.collect()
    return kernel, AutoTokenizer.from_pretrained(name)


def _score(args: argparse.Namespace) -> Outcome:
    import torch

    from . import mib

    half = torch.bfloat16 if args.device == "cpu" else torch.float16  # processors have no quick float16
    kernel, tokenizer = _load(args, half if args.fast else torch.float32)
    prompts = mib.load_pairs(args.task, args.split, tokenizer, args.limit)
    s = mib.score(kernel, mib.load_circuits(args.circuits), prompts)
    data = {
        "task": args.task, "model": args.model, "split": args.split, "prompts": s.n_prompts, "cpr": s.cpr, "cmd": s.cmd,
        "sizes": list(mib.FRACTIONS), "faithfulness": s.faithfulness, "edges": s.n_edges,
        "model_logit_diff": s.model, "empty_logit_diff": s.empty,
    }  # fmt: skip
    lines = [f"{args.task} on {args.model}, {args.split} split, {s.n_prompts} prompts", "", "  size    edges  faithfulness"]
    lines += [f"  {p:<6} {n:>6}  {f:>12.4f}" for p, n, f in zip(mib.FRACTIONS, s.n_edges, s.faithfulness)]
    lines += ["", f"  CPR {s.cpr:.4f} (higher is better)", f"  CMD {s.cmd:.4f} (lower is better)"]
    return 0, data, "\n".join(lines)


def _search(args: argparse.Namespace) -> Outcome:
    import torch

    from . import mib
    from .circuits import CircuitSearch, SearchConfig
    from .edges import fast_dtype
    from .match import MatchConfig, MatchSearch

    kernel, tokenizer = _load(args, torch.float32 if args.full_precision else fast_dtype(args.device.split(",")[0]))
    train, valid = (mib.load_pairs(args.task, split, tokenizer) for split in ("train", "validation"))
    steps = args.steps or [8 if args.objective == "match" else 200]
    if len(steps) not in (1, len(mib.FRACTIONS)):
        raise ValueError(f"--steps takes one number or {len(mib.FRACTIONS)}, from the largest circuit to the smallest")
    steps = steps[0] if len(steps) == 1 else steps

    def progress(line: str) -> None:
        print(line, file=sys.stderr, flush=True)

    if args.objective == "match":
        search = MatchSearch(kernel, train, MatchConfig(rounds=steps, seed=args.seed), args.checkpoint, progress)
    else:
        config = SearchConfig(steps=steps, batch_size=args.batch_size, seed=args.seed)
        search = CircuitSearch(kernel, train, valid, config, args.checkpoint, progress)
    found = search.run()
    files = mib.save_circuits(args.out, found, kernel.layout, kernel.d_model)
    data = {
        "out": str(Path(args.out)),
        "files": [f.name for f in files],
        "edges": {str(p): int(m.sum()) for p, m in found.items()},
    }
    text = f"wrote {len(files)} circuits to {args.out}\nscore them with: conewise bench score {args.out} "
    text += f"--model {args.model} --task {args.task}"
    return 0, data, text


def add_parser(commands: Any) -> None:
    """Add ``bench`` to the ``conewise`` command."""
    bench = commands.add_parser("bench", help="find and score circuits on the MIB benchmark")
    actions = bench.add_subparsers(dest="action", required=True, metavar="ACTION")

    def action(name: str, func, text: str) -> argparse.ArgumentParser:
        p = actions.add_parser(name, help=text, description=text)
        p.set_defaults(func=func)
        p.add_argument("--model", choices=MODELS, required=True)
        p.add_argument("--task", choices=TASKS, required=True)
        p.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:0,cuda:1 for a model that is split over two GPUs")
        p.add_argument("--json", action="store_true", help="print machine-readable results")
        return p

    p = action("score", _score, "score a folder of nine circuits with CPR and CMD")
    p.add_argument("circuits", help="folder with <size>_edges.pt files")
    p.add_argument("--split", choices=("train", "validation", "test"), default="test")
    p.add_argument("--limit", type=int, help="use only the first prompts")
    p.add_argument(
        "--fast",
        action="store_true",
        help="half precision: off by about 0.001, needs half of the memory, and is quicker if the hardware supports it",
    )
    p = action("search", _search, "search circuits of all nine sizes")
    p.add_argument("--objective", choices=("maximise", "match"), default="match", help="maximise: CPR; match: CMD (default)")
    p.add_argument("--out", required=True, help="folder for the circuits")
    p.add_argument(
        "--steps", type=int, nargs="+", help="effort per size: gradient steps for maximise (200), rounds of swaps for match (8)"
    )
    p.add_argument("--batch-size", type=int, default=16, help="prompts per gradient step, for maximise (default: %(default)s)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint", help="file to save progress in; run the same command again to resume")
    p.add_argument("--full-precision", action="store_true", help="float32 matrix products, also where bfloat16 is quicker")
