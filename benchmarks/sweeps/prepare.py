"""Write what every contender starts from: the same token ids and the same weights.

Run by ``run.py`` in a process of its own, before any contender starts.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import cached_file


def ioi_pairs(tokenizer, counterfactual: str, n: int) -> dict:
    """``n`` prompts of one token length: the most common length in the test split, in dataset order."""
    pairs = []
    for row in load_dataset("mib-bench/ioi", split="test"):
        other = row[counterfactual]
        clean, corrupt = (tokenizer(p, add_special_tokens=False).input_ids for p in (row["prompt"], other["prompt"]))
        answer, foil = (
            tokenizer(" " + d["choices"][d["answerKey"]], add_special_tokens=False).input_ids[0] for d in (row, other)
        )
        if other["answerKey"] >= 0 and answer != foil and len(clean) == len(corrupt) and clean != corrupt:
            pairs.append({"prompt": row["prompt"], "counterfactual": other["prompt"], "clean": clean, "corrupt": corrupt,
                          "answer": answer, "foil": foil})  # fmt: skip
    lengths = Counter(len(p["clean"]) for p in pairs)
    if not lengths:
        raise SystemExit(f"{counterfactual} gives no usable pairs: the answer has to change and the length must not")
    length = max(lengths, key=lambda k: (lengths[k], -k))
    chosen = [p for p in pairs if len(p["clean"]) == length][:n]
    if len(chosen) < n:
        raise SystemExit(f"only {len(chosen)} prompts of the most common length ({length} tokens); asked for {n}")
    first = [next(i for i, (a, b) in enumerate(zip(p["clean"], p["corrupt"], strict=True)) if a != b) for p in chosen]
    return {
        **{key: [p[key] for p in chosen] for key in chosen[0]},
        "token_length": length,
        "first_difference": first,
        "prompts_by_length": dict(sorted(lengths.items())),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="Hugging Face model id")
    ap.add_argument("--prompts", type=int, required=True)
    ap.add_argument("--counterfactual", required=True)
    ap.add_argument("--dtype", default="float32", help="number format of the weights")
    ap.add_argument("--out", type=Path, required=True, help="folder for inputs.json and the weights")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    inputs = ioi_pairs(tokenizer, args.counterfactual, args.prompts)

    # A checkpoint that is already in the right format is memory-mapped on loading, so the workers share one copy of the
    # weights through the page cache.  Without this each worker would hold a private copy (2 GB for Qwen2.5-0.5B).
    hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype))
    hf.save_pretrained(args.out / "weights")
    cfg = hf.config
    inputs |= {
        "model": args.model,
        "revision": Path(cached_file(args.model, "config.json")).parent.name,
        "weights": str(args.out / "weights"),
        "counterfactual_name": args.counterfactual,
        "n_layers": cfg.num_hidden_layers,
        "n_heads": cfg.num_attention_heads,
    }
    (args.out / "inputs.json").write_text(json.dumps(inputs))


if __name__ == "__main__":
    main()
