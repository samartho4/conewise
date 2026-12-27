"""The searches behind the leaderboard entry, one model and task at a time.

    python benchmarks/mib/entry.py match --model gpt2 --task ioi --out circuits
    python benchmarks/mib/entry.py maximise --model gpt2 --task ioi --out circuits --start first/ioi_gpt2

``match`` looks for circuits that behave like the model (CMD) and writes them to ``<out>/abs-True/ioi_gpt2``.
``maximise`` looks for the largest logit difference (CPR) and writes to ``<out>/abs-False/ioi_gpt2``; it continues from
the circuits in ``--start``, which come from ``conewise bench search --objective maximise``.  The two folder names are the
ones the leaderboard uses for submissions with separate circuits for its two scores.

Both learn from the prompts of ``wider_prompts.py`` and never see the public test split.  Interrupted runs go on where
they stopped.
"""

import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from wider_prompts import wider

from conewise import CircuitSearch, MatchConfig, MatchSearch, SearchConfig, fast_dtype, mib
from conewise.bench import _load

# Sizes go from 50% to 0.1% of all edges.
MATCH = {
    ("gpt2", "ioi"): dict(prompts=400, rounds=[5, 10, 10, 10, 10, 8, 6, 5, 4]),
    ("qwen2.5", "ioi"): dict(prompts=240, rounds=[3, 5, 6, 6, 6, 6, 5, 4, 3], shrink=0.75),
    ("qwen2.5", "mcqa"): dict(prompts=240, rounds=[3, 5, 6, 6, 6, 6, 5, 4, 3], shrink=0.75),
}
MAXIMISE = {
    ("gpt2", "ioi"): dict(steps=[400, 500, 300, 250, 250, 200, 200, 150, 150], batch_size=16),
    ("qwen2.5", "ioi"): dict(steps=[400, 500, 300, 250, 250, 200, 200, 150, 150], batch_size=8),
    ("qwen2.5", "mcqa"): dict(steps=[400, 500, 300, 250, 250, 200, 200, 150, 150], batch_size=8),
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("objective", choices=("match", "maximise"))
    p.add_argument("--model", choices=("gpt2", "qwen2.5"), required=True)
    p.add_argument("--task", choices=("ioi", "mcqa"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=Path, help="folder with nine circuits to continue from (maximise)")
    p.add_argument("--checkpoint", type=Path, help="default: next to the circuits")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    if args.objective == "maximise" and args.start is None:
        p.error("maximise needs --start")
    torch.set_num_threads(int(os.environ.get("THREADS", torch.get_num_threads())))
    cell = f"{args.task}_{args.model}"
    folder = args.out / f"abs-{args.objective == 'match'}" / cell
    folder.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint or args.out / f"{args.objective}_{cell}.ckpt"

    kernel, tokenizer = _load(args, fast_dtype(args.device))
    train, held = wider(args.task, tokenizer)
    full, empty = kernel.scores([kernel.full_mask(), kernel.empty_mask()], held)
    effect = float((full - empty).mean())

    def report(size: float, mask: torch.Tensor) -> None:
        x = kernel.score(mask, held)
        error = float((x - full).abs().mean()) / effect
        f = float((x - empty).mean()) / effect
        print(f"{size}: {int(mask.sum())} edges, held-out faithfulness {f:.4f}, error per prompt {error:.4f}", flush=True)

    def progress(line: str) -> None:
        print(line, flush=True)

    if args.objective == "match":
        search = MatchSearch(kernel, train, MatchConfig(**MATCH[args.model, args.task]), checkpoint, progress)
    else:
        config = SearchConfig(**MAXIMISE[args.model, args.task])
        start = mib.load_circuits(args.start)
        search = CircuitSearch(kernel, train, held, config, checkpoint, progress, start)
    found = search.run()
    for size, mask in found.items():
        report(size, mask)
    mib.save_circuits(folder, found, kernel.layout, kernel.d_model)
    print(f"wrote {folder}")


if __name__ == "__main__":
    main()
