"""Which sparse-autoencoder features does GPT-2 use to name the right person?

A sparse autoencoder (SAE) splits the residual stream into thousands of features.  This removes every active feature,
one at a time, and measures what that does to the answer: hundreds of interventions, a few seconds on a laptop CPU.
The SAE is a download of about 150 MB: https://huggingface.co/jbloom/GPT2-Small-SAEs-Reformatted
"""

import time

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

import conewise as cw

LAYER = 8
m = cw.load("openai-community/gpt2")
pair = m.pair(
    clean="When John and Mary went to the store, John gave a drink to",
    corrupt="When John and Mary went to the store, Mary gave a drink to",
    answer=" Mary",
    foil=" John",
)
sae = load_file(hf_hub_download("jbloom/GPT2-Small-SAEs-Reformatted", f"blocks.{LAYER}.hook_resid_pre/sae_weights.safetensors"))

# This SAE was trained on activations with their mean removed, which layer norm makes no difference to.
run = m.run(pair.clean)
x = run.activation("resid_pre", LAYER)[0]
x = x - x.mean(-1, keepdim=True)
features = torch.relu((x - sae["b_dec"]) @ sae["W_enc"] + sae["b_enc"])
features[0] = 0  # the first position is not like any other, and the SAE was not trained on it
error = ((features @ sae["W_dec"] + sae["b_dec"] - x)[1:] ** 2).sum() / ((x[1:] - x[1:].mean(0)) ** 2).sum()
active = features.nonzero().tolist()
print(f"{len(active)} active features explain {1 - error:.1%} of the variance at layer {LAYER}")

# One intervention per active feature: take its contribution away at its position.
cells = [[cw.Do("resid_pre", LAYER, cw.Add(-features[p, i] * sae["W_dec"][i]), pos=p)] for p, i in active]
start = time.perf_counter()
values, base, plan = m.sweep(run, cells, pair.metric, pair.read)
print(f"{len(cells)} interventions in {time.perf_counter() - start:.1f} s\n{plan.explain()}\n")

change = values[:, 0] - base[0]
words = [m.tokenizer.decode([t]) for t in pair.clean[0]]
print(f"logit(Mary) - logit(John) = {base[0]:.2f}.  Without this feature it changes by:")
for j in change.abs().topk(10).indices.tolist():
    p, i = active[j]
    print(f"  {change[j]:+.2f}  feature {i:<6} at position {p:<2} {words[p]!r}")
