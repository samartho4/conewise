"""Score the circuits that others submitted to the MIB circuit track, all with the same code and the same prompts.

    python benchmarks/mib/score_submissions.py --model gpt2 --task ioi --out results/ioi_gpt2.json
    python benchmarks/mib/score_submissions.py --model gpt2 --task ioi --only IterReLin --ours circuits/ioi_gpt2
    python benchmarks/mib/score_submissions.py --model gemma2 --task arc_easy --device cuda --dtype float16

Circuits are downloaded from the repositories that the leaderboard links to.  They come from strangers, so JSON is only
parsed, and tensors are loaded without running any code.  Every circuit has to respect the edge limit of its size.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Optional

import torch

from conewise import mib
from conewise.circuits import top_edges
from conewise.edges import EdgeKernel, EdgeLayout

# name: (repository on Hugging Face, folder inside it)
SUBMISSIONS = {
    "MAttr": ("aryaman/mattr-mib-circuits", "edge/{cell}"),
    "IterReLin (cpr)": ("WhyNotZJ/mib-circuits-reline", "cpr/{cell}"),
    "IterReLin (faithful)": ("WhyNotZJ/mib-circuits-reline", "faithful/{cell}"),
    "ATLAS": ("Phoenix-ATLAS-RELIC/atlas-relic-mib-circuits", "atlas_relic/{cell}"),
    "MIDAS": ("midas-attribution/midas-mib-circuits", "midas/{cell}"),
    "MIDAS-CD": ("midas-attribution/midas-mib-circuits", "midas-cd/{cell}"),
    "RayEdge": ("GardienNova/mib-ray-edge-exchange", "circuits/{cell}"),
    "Residual matching": ("FugeCantabile/mib-residual-matching", "circuits/{cell}"),
    "Response calibrated": ("FugeCantabile/mib-response-calibrated-circuits", "circuits/{cell}"),
    "MBRMB": ("yuvaldavid22/mib-mbrmb-portfolio", "{cell}"),
    "ILP (signed)": ("Technion-CS-NLP/ilp-pnr-bootstrapping-circuits", "abs-False/{cell}"),
    "ILP (absolute)": ("Technion-CS-NLP/ilp-pnr-bootstrapping-circuits", "abs-True/{cell}"),
    "Espalier": ("espalier-benchmark/espalier-mib-submission", "{cell}"),
    "hybrid-ens": ("my26w/mib-localization-v2", "{cell}"),
    "p-ens": ("my26w/mib-circuit-localization", "{cell}"),
}


def size_of(name: str) -> float:
    """The edge fraction that a file name stands for: 0.05_edges.pt, circuit-0.05.json, 06_5pct.json, 06_0p5pct.json."""
    if found := re.search(r"(?<!\d)(0\.\d+)", name):
        return float(found[1])
    if found := re.match(r"\d+_(\d+)(?:p(\d+))?(?:pct)?\.", name):
        return round(float(f"{found[1]}.{found[2] or 0}") / 100, 6)
    raise ValueError(f"no circuit size in the file name {name!r}")


def read(path: Path, layout: EdgeLayout) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """``(mask, scores)`` of a file in one of the two formats of the benchmark."""
    if path.suffix == ".pt":
        d = torch.load(path, weights_only=True, map_location="cpu")
        mask, scores = d.get("edges_in_graph"), d.get("edges_scores")
        return None if mask is None else mask.bool(), None if scores is None else scores.float()
    src, dst = ({n: i for i, n in enumerate(names)} for names in (layout.src_names, layout.dst_names))
    mask, scores = torch.zeros(layout.n_src, layout.n_dst, dtype=torch.bool), torch.zeros(layout.n_src, layout.n_dst)
    for name, edge in json.loads(path.read_text(encoding="utf-8"))["edges"].items():
        a, b = name.split("->")
        mask[src[a], dst[b]] = bool(edge["in_graph"])
        scores[src[a], dst[b]] = edge.get("score") or 0.0
    return mask, scores


def circuits(folder: Path, layout: EdgeLayout) -> dict[str, dict[float, torch.Tensor]]:
    """Nine circuits, or for a single file of scores the best edges, once by score and once by its size."""
    files = sorted(f for f in folder.iterdir() if f.suffix in (".pt", ".json") and "manifest" not in f.name.lower())
    if len(files) > 1:
        return {"": {size_of(f.name): read(f, layout)[0] for f in files}}
    scores = read(files[0], layout)[1].nan_to_num(0.0)
    rules = {", signed": scores, ", absolute": scores.abs()}
    return {rule: {p: top_edges(s, mib.budget(layout, p), layout.real) for p in mib.FRACTIONS} for rule, s in rules.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=tuple(mib.MODELS))
    parser.add_argument("--task", required=True, choices=tuple(mib.TASKS))
    parser.add_argument("--split", default="test", choices=("train", "validation", "test"))
    parser.add_argument("--only", nargs="*", help="names of submissions, for example MAttr")
    parser.add_argument("--ours", nargs="*", default=[], metavar="FOLDER", help="folders written by `conewise bench search`")
    parser.add_argument("--limit", type=int, help="use only the first prompts")
    parser.add_argument("--device", nargs="+", default=["cpu"], help="several devices share the layers of the model")
    parser.add_argument("--dtype", default="float32", choices=("float32", "float16", "bfloat16"))
    parser.add_argument("--out", type=Path, help="write all numbers to this JSON file")
    args = parser.parse_args()

    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name, cell = mib.MODELS[args.model], f"{args.task.replace('_', '-')}_{args.model}"
    device = args.device if len(args.device) > 1 else args.device[0]
    model = AutoModelForCausalLM.from_pretrained(name, dtype="auto").eval()
    kernel = EdgeKernel.from_hf(model, getattr(torch, args.dtype), device)
    prompts = mib.load_pairs(args.task, args.split, AutoTokenizer.from_pretrained(name), args.limit)

    found = {Path(folder).name: mib.load_circuits(folder) for folder in args.ours}
    for title, (repo, folder) in SUBMISSIONS.items():
        if args.only and title.partition(" (")[0] not in args.only and title not in args.only:
            continue
        inside = folder.format(cell=cell)
        try:
            local = Path(snapshot_download(repo, allow_patterns=[f"{inside}/*"])) / inside
            found |= {title + rule: c for rule, c in circuits(local, kernel.layout).items()}
        except Exception as e:  # a submission that is gone or has no circuits for this model
            print(f"{title}: skipped, {type(e).__name__}: {str(e)[:100]}", file=sys.stderr)

    results = {}
    for title, masks in found.items():
        s = mib.score(kernel, masks, prompts)
        results[title] = {"cpr": s.cpr, "cmd": s.cmd, "faithfulness": s.faithfulness, "edges": s.n_edges}
        print(f"{title:32} CPR {s.cpr:7.4f}  CMD {s.cmd:7.4f}  " + " ".join(f"{f:.3f}" for f in s.faithfulness), flush=True)
        if args.out:
            about = {"task": args.task, "model": args.model, "split": args.split, "prompts": s.n_prompts}
            about |= {"model_logit_diff": s.model, "empty_logit_diff": s.empty, "sizes": mib.FRACTIONS, "results": results}
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(about, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
