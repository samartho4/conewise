"""Compare every function of conewise with full runs of a model, on real weights.

    python benchmarks/exactness.py openai-community/gpt2
    python benchmarks/exactness.py Qwen/Qwen3-0.6B --device cuda --dtype float32

``range`` is how far apart the results of the full runs are.  ``largest difference`` is between conewise and them, in
logits.  It should be tiny next to the range: rounding, and nothing else.
"""

import argparse

import torch

import conewise as cw

STORIES = [
    "When John and Mary went to the store, {} gave a drink to",
    "Then, John and Mary went to the park, and {} gave a flower to",
]
SITES = ("resid_pre", "q", "k", "v", "pattern", "z", "attn_out", "mlp_act", "mlp_out")


def compare(name, run) -> float:
    ours, full = run(False).values.float(), run(True).values.float()
    difference = (ours - full).abs().max().item()
    print(f"{name:24} range {(full.max() - full.min()).item():7.2f}   largest difference {difference:.0e}", flush=True)
    return difference


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="float32")
    a = p.parse_args()
    m = cw.load(a.model, dtype=getattr(torch, a.dtype), device=a.device)
    pair = m.pair(
        clean=[s.format("John") for s in STORIES],
        corrupt=[s.format("Mary") for s in STORIES],
        answer=[" Mary"] * len(STORIES),
        foil=[" John"] * len(STORIES),
    )
    print(f"{a.model}, {a.dtype} on {a.device}: verify() says {m.verify()!r}")
    direction = m.run(pair.clean).activation("resid_pre", m.n_layers // 2).float().mean((0, 1))
    direction = 8 * direction / direction.norm()
    worst = [compare(f"patch {s}", lambda naive: m.patch(pair, s, naive=naive)) for s in SITES]
    worst += [compare("patch z, corrupt to clean", lambda naive: m.patch(pair, "z", direction="noise", naive=naive))]
    for site in ("z", "mlp_out"):
        for value in ("zero", "mean"):
            worst += [compare(f"ablate {site}, {value}", lambda naive: m.ablate(pair, site, value, naive=naive))]
    worst += [compare("steer", lambda naive: m.steer(pair, direction, [-4, 4], naive=naive))]
    exact = m.patch(pair, "z", naive=True).effect()
    worst += [max(abs(r["effect"] - exact[r["layer"], r["head"]].item()) for r in m.screen(pair, "z", k=5))]
    print(f"{'screen, top 5 heads':24} {'':15} largest difference {worst[-1]:.0e}   (share of the effect)")
    print(f"largest of all: {max(worst):.0e}")


if __name__ == "__main__":
    main()
