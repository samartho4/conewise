"""The searches for Gemma 2 2B and Llama 3.1 8B: as good as the given time on a GPU allows.

    python benchmarks/mib/large.py match --pairs ioi_gemma2 mcqa_gemma2 --hours 2 --out circuits
    python benchmarks/mib/large.py maximise --pairs ioi_llama3 --hours 1 --out circuits --devices cuda:0 cuda:1

``match`` looks for circuits that behave like the model (CMD), ``maximise`` for the largest logit difference (CPR), as in
``entry.py``.  The hours are shared between the pairs, with more for tasks with long prompts.  Gemma 2 needs about 12 GB of
GPU memory.  Llama 3.1 needs about 22 GB, on one GPU or together on two.

Every pair learns from the public training split and chooses on the validation split.  The names task and multiple choice
use the wider prompts of ``wider_prompts.py`` instead.  The public test split is never touched.  A run that was interrupted
goes on where it stopped if it gets the same ``--out``.
"""

import argparse
import gc
import json
import math
import re
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))

from wider_prompts import wider

from conewise import CircuitSearch, EdgeKernel, MatchConfig, MatchSearch, SearchConfig, mib

SHARE = {  # of the time
    "ioi_gemma2": 1.0, "mcqa_gemma2": 1.6, "arc-easy_gemma2": 2.4,
    "ioi_llama3": 1.0, "arithmetic-addition_llama3": 1.1, "arithmetic-subtraction_llama3": 1.1,
    "mcqa_llama3": 1.8, "arc-easy_llama3": 2.7, "arc-challenge_llama3": 3.0,
}  # fmt: skip
LONG = ("arc_easy", "arc_challenge")

# Sizes go from 50% to 0.1% of all edges.
STEPS = {  # of maximise, scaled to the time there is; the largest circuits count most for CPR
    "gemma2": [700, 500, 350, 250, 250, 150, 120, 100, 100],
    "llama3": [900, 650, 350, 200, 150, 90, 70, 50, 50],
}
ROUNDS = [5, 8, 8, 8, 8, 6, 5, 4, 3]  # of match: how the time is shared between the sizes


def say(*words) -> None:
    print(f"[{time.time() - START:7.0f}s]", *words, flush=True)


class Timed(MatchConfig):
    """Rounds of swaps at every size until its share of the time is over, but at least two."""

    def share(self, seconds: float) -> "Timed":
        steps = [math.ceil(math.log(b / a) / math.log(self.shrink)) for a, b in zip((1, *self.sizes), self.sizes)]
        weights = [r + s for r, s in zip(ROUNDS, steps)]
        self.until = [time.time() + seconds * sum(weights[: i + 1]) / sum(weights) for i in range(len(weights))]
        return self

    def rounds_for(self, stage: int) -> int:
        return 10**9 if time.time() < self.until[stage] else 2


def prompts(task: str, tokenizer):
    if task in ("ioi", "mcqa"):
        return wider(task, tokenizer)
    return mib.load_pairs(task, "train", tokenizer), mib.load_pairs(task, "validation", tokenizer)


def fitting(kernel: EdgeKernel, *splits):
    """Leaves out the few prompts that are too long for the memory of the GPU."""
    if kernel.device.type != "cuda":
        return splits
    room = 0.9 * kernel._room(grad=True)
    return tuple(b.take(torch.nonzero(b.window <= room)[:, 0]) for b in splits)


def seconds_per_step(kernel: EdgeKernel, train, size: int) -> float:
    """For batches with short, usual and long prompts."""
    order, mask, total = torch.argsort(train.window), kernel.full_mask(), 0.0
    for q in (0.2, 0.5, 0.8):
        at = min(int(q * len(order)), max(0, len(order) - size))
        batch = train.take(order[at : at + size])
        parts = kernel.micro_batches(batch, grad=True)
        for _ in range(2):  # the first one is a warm-up
            t = time.time()
            for _, g, _ in kernel.each(lambda _, b: kernel.value_and_grad(mask, b), batch, parts, grad=True):
                float(g.sum())
        total += time.time() - t
    return total / 3


def search(kernel: EdgeKernel, tokenizer, pair: str, objective: str, seconds: float, out: Path) -> None:
    begin, (task, model) = time.time(), pair.rsplit("_", 1)
    task = task.replace("-", "_")
    train, held = fitting(kernel, *prompts(task, tokenizer))
    say(f"{pair}, {objective}, {seconds / 3600:.2f} hours, {len(train)} prompts to learn from, {len(held)} to choose with")
    checkpoint, plan = out / f"{objective}_{pair}.ckpt", out / f"{pair}.steps"
    if objective == "maximise":
        size = 8 if task in (*LONG, "mcqa") else 16
        if not (checkpoint.exists() and plan.exists()):
            step = seconds_per_step(kernel, train, size)
            scale = min(2.5, 0.85 * (seconds - (time.time() - begin)) / (step * sum(STEPS[model])))
            plan.write_text(json.dumps([max(20, int(n * scale)) for n in STEPS[model]]))
        valid = (32 if model == "llama3" else 64) * (2 if task in LONG else 3)
        config = SearchConfig(steps=json.loads(plan.read_text()), batch_size=size, valid_prompts=valid)
        found = CircuitSearch(kernel, train, held, config, checkpoint, watched).run()
    else:
        config = Timed(prompts=160 if task in LONG else 200, shrink=0.75 if model == "llama3" else 0.8)
        found = MatchSearch(kernel, train, config.share(0.93 * seconds - 60), checkpoint, say).run()
    folder = out / f"abs-{objective == 'match'}" / pair
    mib.save_circuits(folder, found, kernel.layout, kernel.d_model)
    some = held.take(torch.randperm(len(held), generator=torch.Generator().manual_seed(1))[:200])
    say(f"wrote {folder}; on {len(some)} held-out prompts: {mib.score(kernel, found, some)}")


def watched(line: str) -> None:
    """Prints the progress of ``maximise``.  Stops it if the largest circuits do nothing: then a number went wrong."""
    say(line)
    values = [float(v) for v in re.findall(r"f=(-?[0-9.]+|nan)", line)]
    if line.startswith(("size 0.5", "size 0.2")) and "done:" in line and not max(values) > 0.9:
        raise RuntimeError("the search has collapsed")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("objective", choices=("match", "maximise"))
    p.add_argument("--pairs", nargs="+", choices=SHARE, required=True, metavar="PAIR", help=", ".join(SHARE))
    p.add_argument("--hours", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--devices", nargs="+", default=["cuda:0"], help="two GPUs share the layers of Llama")
    p.add_argument("--model", help="another copy of the same weights: a name on the Hugging Face Hub or a folder")
    p.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    args = p.parse_args()
    if len({pair.rsplit("_", 1)[1] for pair in args.pairs}) > 1:
        p.error("one model at a time, please")
    args.out.mkdir(parents=True, exist_ok=True)

    model = args.pairs[0].rsplit("_", 1)[1]
    name = args.model or mib.MODELS[model]
    hf = AutoModelForCausalLM.from_pretrained(name, dtype="auto").eval()
    devices = args.devices if model == "llama3" else args.devices[0]
    kernel, tokenizer = EdgeKernel.from_hf(hf, getattr(torch, args.dtype), devices), AutoTokenizer.from_pretrained(name)
    kernel.passes = 1  # one after the other turned out to be faster
    del hf
    gc.collect()
    for i, pair in enumerate(args.pairs):
        while True:
            left = START + 3600 * args.hours - time.time()
            seconds = left * SHARE[pair] / sum(SHARE[later] for later in args.pairs[i:])
            try:
                search(kernel, tokenizer, pair, args.objective, seconds, args.out)
                break
            except torch.OutOfMemoryError:  # goes on from the checkpoint with smaller passes
                kernel.gpu_share *= 0.75
                say(f"out of memory; the next try plans with {kernel.gpu_share:.0%} of what is free")
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    START = time.time()
    main()
