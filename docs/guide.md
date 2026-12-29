# Guide

What you can ask with conewise, from one-line sweeps to experiments of your own. The [tour](../examples/tour.ipynb) is the
quicker way in.

## A question

```python
import conewise as cw

m = cw.load("openai-community/gpt2")  # any name on the Hugging Face Hub, or a folder
pair = m.pair(
    clean="When John and Mary went to the store, John gave a drink to",
    corrupt="When John and Mary went to the store, Mary gave a drink to",
    answer=" Mary",
    foil=" John",
)
```

A pair is two prompts that differ in the thing you want to know about, and the two next words to compare. The measure is
`logit(answer) - logit(foil)`. Both prompts need the same number of tokens, because activations are moved position by position.
Lists of prompts work too, and give the average.

On a GPU, `cw.load(name, device="cuda")`. Everything after a comma goes to `from_pretrained`, for example `dtype=torch.float16`.

## Sweeps

```python
m.patch(pair, "resid_pre")  # residual stream: every layer x every position
m.patch(pair, "z")  # attention heads: every layer x every head
m.patch(pair, "mlp_out", direction="noise")  # corrupt activations into the clean run instead
m.patch(pair, "z", positions="each")  # every layer x head x position
m.ablate(pair, "z", "mean")  # replace head outputs by their mean
m.steer(pair, vector, coefficients=[-4, 4])  # add a direction to the residual stream

m.attribute(pair, "z")  # estimate the whole grid from one backward pass
m.screen(pair, "z", k=20)  # estimate everything, then measure the top 20 exactly
```

`layers`, `positions` and `units` choose a part of the grid. All of these return a `Grid` with `.values`, `.effect()`, `.top()` and
a heatmap in notebooks, except `screen`, which returns a list of rows with the estimate and the exact effect.
`grid.plan.explain()` says how much work was saved.

| Place | What it is |
| --- | --- |
| `resid_pre` | the residual stream that enters a layer |
| `q`, `k`, `v` | queries, keys and values of an attention head |
| `pattern` | where a head looks |
| `z` | what a head writes, before the output matrix |
| `attn_out` | what an attention layer writes |
| `mlp_act` | the neurons of an MLP |
| `mlp_out` | what an MLP writes |

## Any combination of changes

An experiment is a list of changes that happen together, across layers and places:

```python
from conewise import Do, Replace, Constant, ProjectOut

base, other = m.run(pair.clean, ("z",)), m.run(pair.corrupt, ("z",))
experiments = [
    [Do("z", 9, Replace(other, "z", 9), unit=9), Do("z", 10, Constant(0.0), unit=0)],  # two heads at once
    [Do("resid_pre", 6, ProjectOut(direction))],  # remove a direction
]
values, baseline, plan = m.sweep(base, experiments, pair.metric, pair.read)
```

The operations are `Replace`, `Constant`, `Add`, `ProjectOut`, and `Apply` for a function of your own. The measures are
`logit_diff`, `logit`, `log_prob`, `prob` and `kl_from`.

[examples/sae_features.py](../examples/sae_features.py) does this with a sparse autoencoder. It removes each of 773 active
features of GPT-2, one at a time, in 1.7 seconds on two CPU cores.

## While the model writes text

```python
with m.intervene(Do("resid_pre", 6, cw.Add(4 * direction))):
    m.hf.generate(**inputs)
```

## Circuits

A circuit is a small set of connections between heads and MLPs that carries a behaviour on its own. Every other connection
carries what it carries on the second prompt. Give conewise a few dozen pairs of prompts, and it searches for a circuit that
behaves like the whole model on each of them:

```python
pair = m.pair(clean=prompts, corrupt=twins, answer=answers, foil=foils)
circuit = m.circuit(pair, size=0.01)  # at most 1% of all connections
print(circuit)
circuit.edges()  # [{"source": "a9.h9", "target": "logits", "effect": ...}, ...]
```

`circuit.faithfulness` is the share of the behaviour that is left, measured on prompts that the search did not see.

If your prompts come from several sentences, say which: `m.pair(..., kind=sentences)` with one entry per prompt. Then the search looks
for a circuit that is right for every sentence, and not only on average.

[examples/circuit.py](../examples/circuit.py) does this for "is" and "are" in GPT-2: 324 of the 32,491 connections keep 96% to 101%
of the logit difference on held-out prompts. The result depends a little on how the processor rounds. With Llama 3.1 8B, the same
script takes four minutes on one NVIDIA L4 with 24 GB, and 1% of the 1.6 million connections keep 99%. The model itself can stay in
main memory: `m.circuit(pair, device="cuda")`. Two GPUs can share the work: `device=["cuda:0", "cuda:1"]`.

### Does it hold?

A circuit can fit the prompts it was searched on, and nothing else. This tests the same connections on other prompts:

```python
m.measure(circuit, other_pair)
```

In [Where is Paris?](../examples/capitals.ipynb), a circuit that was found with one wording of a question is tested on three
others.

### Change it by hand

```python
edges = circuit.edges()  # the strongest first
smaller = m.circuit_from(edges[:200])
m.measure(smaller, pair)

m.circuit_from([("m0", "a5.h5<q>"), ("a5.h5", "a8.h6<v>"), ("a8.h6", "a9.h9<q>"), ("a9.h9", "logits")])
```

`a9.h9` is head 9 of layer 9, and `m0` the MLP of layer 0. A head reads three things: `<q>`, `<k>` and `<v>`. In a notebook, a circuit
shows itself as a picture, and `circuit.to_svg()` returns that picture.

### Keep it, share it, open one

```python
circuit.save("my-circuit")  # a folder with the circuit and a page about it
circuit.push_to_hub("you/my-circuit", "Which connections choose between is and are?")

cw.Circuit.load("my-circuit")
cw.Circuit.load("somebody/their-circuit")
cw.Circuit.load("samartho4/conewise-mib-circuits", "circuits/abs-True/ioi_gpt2/0.01_edges.pt")
```

To upload, log in to Hugging Face first: `hf auth login`, or `huggingface_hub.login()` in a notebook. The page shows the numbers, the
strongest connections and up to four of your prompts. Shared circuits carry the tag `conewise`, so
[they are all in one place](https://huggingface.co/models?other=conewise).

Opening a circuit never runs code from it. The file has the format of the Mechanistic Interpretability Benchmark, so its own tools
read it too.

### The benchmark

The same search runs on the [Mechanistic Interpretability Benchmark](https://github.com/aaronmueller/MIB) and writes circuits in the
format of its leaderboard.

```bash
conewise bench search --model gpt2 --task ioi --objective match --out circuits/ioi_gpt2
conewise bench score circuits/ioi_gpt2 --model gpt2 --task ioi --split test
```

## Without a repository, an editor or a terminal

- `conewise serve` is an MCP server. Connect it to any agent that speaks the protocol and ask in plain language.
- `conewise box analysis.py --model openai-community/gpt2` runs code in a sandbox: no network, no writes outside its folder, limits
  on time and memory.
- `conewise pack experiment.py result.cone` writes the experiment, its inputs, its results and conewise itself into one file. On
  any machine with torch and transformers, `python result.cone --verify` runs it again and compares the numbers.

[Working with an agent](agents.md) has the details, including what the sandbox does not protect against.
