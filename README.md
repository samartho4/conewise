# conewise

**Interpretability infrastructure that recomputes only what an intervention can change.**

Ask a language model thousands of "what if this activation had been different?" questions, on your own
Hugging Face model, without waiting for thousands of forward passes.

```python
import conewise as cw

m = cw.load("openai-community/gpt2")
pair = m.pair(
    clean="When John and Mary went to the store, John gave a drink to",
    corrupt="When John and Mary went to the store, Mary gave a drink to",
    answer=" Mary",
    foil=" John",
)
print(m.patch(pair, "z"))  # patch every attention head, measure logit(Mary) - logit(John)
```

```
Grid(z: 12 layer x 12 head, 1 prompts)
  layer 8, head 10                 effect +0.251
  layer 7, head 3                  effect +0.172
  layer 10, head 7                 effect -0.138
  layer 5, head 5                  effect +0.135
  layer 9, head 9                  effect +0.128
```

Heads 8.10 and 7.3 are S-inhibition heads, 10.7 is a negative name mover, 5.5 an induction head and 9.9 a name
mover: parts of the circuit that [the paper on this task](https://arxiv.org/abs/2211.00593) worked out by hand.

- **Exact.** It replays your model's own layers, so results match full forward passes up to rounding. It
  checks this on your model before the first sweep.
- **Fast where it counts.** An edit at layer 8, position 9 cannot change layer 3 or position 2, so those are
  never recomputed. `grid.plan.explain()` shows what was skipped.
- **No porting.** Works on unmodified Hugging Face decoder models. In a scan of every causal language model in
  transformers 5.27, [106 types](docs/compatibility.md) gave exact results, among them Llama, Qwen, Mistral,
  Gemma, GPT-NeoX, Phi and OLMo. No type gave wrong ones: what does not fit is refused with an error.
- **Circuits.** One call finds a small set of connections that carries a behaviour, and tells you how much of
  the behaviour is left without the rest.
- **Made for agents too.** An MCP server, a sandbox that starts code with the model already loaded (about 20 ms
  with GPT-2 on Linux), and experiments that travel as a single file. No repository, editor or terminal needed.

<!-- RESULTS -->
## Results

**Speed.** How many times faster than the fastest other library, for the same activation patching with the same
answers. Two CPU cores, 8 prompts:

| | GPT-2, one late change | Qwen2.5-0.5B, one late change | GPT-2, early changes |
| --- | ---: | ---: | ---: |
| residual stream, every layer and position | 13x | 16x | 3.8x |
| MLP outputs, every layer and position | 13x | 16x | 2.9x |
| attention heads | 4.2x | 4.2x | 1.8x |

Compared with plain hooks, TransformerLens 4.5, nnsight 0.8 and pyvene 0.1.8, each in the fastest of several
variants. How much is saved depends on where the clean and the corrupt prompt differ.
[All numbers](benchmarks/sweeps/RESULTS.md)

**Circuits.** Small parts of a model that carry a behaviour, scored on the public test split of the MIB benchmark. The
first score, CMD, says how far the circuits are from behaving like the whole model. Lower is better:

<!-- CMD -->
| | GPT-2, IOI | Qwen2.5-0.5B, IOI | Qwen2.5-0.5B, multiple choice |
| --- | ---: | ---: | ---: |
| **conewise** | **0.0049** | 0.0043 | **0.0010** |
| [Ray edge exchange](https://huggingface.co/GardienNova/mib-ray-edge-exchange) | 0.0087 | 0.0080 | 0.0035 |
| [Response-calibrated matching](https://huggingface.co/FugeCantabile/mib-response-calibrated-circuits) | 0.0102 | 0.0071 | 0.0035 |
| [IterReLin](https://huggingface.co/WhyNotZJ/mib-circuits-reline), faithful version | 0.0346 | **0.0011** | 0.0046 |
| [ATLAS-RELIC](https://huggingface.co/Phoenix-ATLAS-RELIC/atlas-relic-mib-circuits) | 0.0139 | 0.0072 | 0.0582 |
| [Espalier](https://huggingface.co/espalier-benchmark/espalier-mib-submission) | 0.0116 | 0.0095 | 0.0675 |
<!-- /CMD -->

The second, CPR, rewards circuits that do the task as strongly as possible. Higher is better:

<!-- CPR -->
| | GPT-2, IOI | Qwen2.5-0.5B, IOI | Qwen2.5-0.5B, multiple choice |
| --- | ---: | ---: | ---: |
| **conewise** | **8.96** | **4.68** | **7.65** |
| [IterReLin](https://huggingface.co/WhyNotZJ/mib-circuits-reline) | 8.76 | 4.42 | 7.51 |
| [MAttr](https://huggingface.co/aryaman/mattr-mib-circuits) | 7.94 | 4.06 | 7.01 |
<!-- /CPR -->

All were scored with the same code. These are not leaderboard scores: the leaderboard uses a private split.
[All numbers, and how they were made](benchmarks/mib/README.md)
<!-- /RESULTS -->

## Install

```bash
pip install https://huggingface.co/samartho4/conewise-mib-circuits/resolve/main/code/conewise-0.1.0-py3-none-any.whl
```

conewise is not on PyPI yet. From a copy of the source folder, `pip install ./conewise` does the same.

It needs Python 3.10+, PyTorch 2.4+ and transformers 5+. Nothing else.

## What you can ask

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

Sites are `resid_pre`, `q`, `k`, `v`, `pattern`, `z`, `attn_out`, `mlp_act` and `mlp_out`. `pair` takes lists of
prompts too. All of these return a `Grid` with `.values`, `.effect()`, `.top()` and a heatmap in notebooks, except
`screen`, which returns a list of rows with the estimate and the exact effect.

**Anything else** is a list of interventions. They can be combined freely, across layers and sites:

```python
from conewise import Do, Replace, Constant, ProjectOut

base, other = m.run(pair.clean, ("z",)), m.run(pair.corrupt, ("z",))
experiments = [
    [Do("z", 9, Replace(other, "z", 9), unit=9), Do("z", 10, Constant(0.0), unit=0)],  # two heads at once
    [Do("resid_pre", 6, ProjectOut(direction))],  # remove a direction
]
values, baseline, plan = m.sweep(base, experiments, pair.metric, pair.read)
```

[examples/sae_features.py](examples/sae_features.py) does this with a sparse autoencoder. It removes each of 773 active
features of GPT-2, one at a time, in 1.7 seconds on two CPU cores.

**While generating**, keep interventions switched on for a block of code:

```python
with m.intervene(Do("resid_pre", 6, cw.Add(4 * direction))):
    m.hf.generate(**inputs)
```

## Circuits

A circuit is a small set of connections between heads and MLPs that carries a behaviour on its own. Give
conewise a few dozen prompt pairs, and it searches for one that behaves like the whole model on each of them:

```python
pair = m.pair(clean=prompts, corrupt=twins, answer=answers, foil=foils)
circuit = m.circuit(pair, size=0.01)  # at most 1% of all connections
print(circuit)
circuit.edges()  # [{"source": "a9.h9", "target": "logits", "effect": ...}, ...]
```

[examples/circuit.py](examples/circuit.py) does this for "is" and "are" in GPT-2: 324 of the 32,491 connections keep
96% of the logit difference on held-out prompts. The search takes about a minute on two CPU cores. Supported are
GPT-2, Llama, Mistral, Qwen2, Qwen3, Gemma 2 and GPT-NeoX.

The same search runs on the [Mechanistic Interpretability Benchmark](https://github.com/aaronmueller/MIB) and
writes circuits in the benchmark's own file format:

```bash
conewise bench search --model gpt2 --task ioi --objective match --out circuits/ioi_gpt2
conewise bench score circuits/ioi_gpt2 --model gpt2 --task ioi --split test
```

[How it works](docs/how-it-works.md) explains the method and what it owes to others.

## Without a repository, an editor or a terminal

- `conewise serve` is an MCP server. Connect it to any agent that speaks the protocol and ask in plain
  language.
- `conewise box analysis.py --model openai-community/gpt2` runs code in the sandbox: no network, no writes
  outside its folder, limits on time and memory.
- `conewise pack experiment.py result.cone` writes the experiment, its inputs, its results and conewise itself
  into one file. On any machine with torch and transformers, `python result.cone --verify` runs it again and
  compares the numbers. Nothing to clone.

See [Working with an agent](docs/agents.md), including what the sandbox does not protect against.

## Good to know

- conewise removes repeated work *across* interventions. It does not make a single forward pass faster, and it
  is not a serving system.
- How much it saves depends on your prompts. It helps most when clean and corrupt prompts differ late, and
  least when they differ from the first token on.
- Layers must run one after another. Encoder-decoder models are not supported.
- Circuit searches also run on GPUs: Gemma 2 2B on one with 16 GB, Llama 3.1 8B on one with 24 GB or on two with
  16 GB. Everything else was developed and tested on CPUs. That code is device-agnostic, but its speed on GPUs has
  not been measured or tuned.
- Real weights were tested with GPT-2 and Qwen2.5-0.5B, and the circuit searches also with Gemma 2 2B and Llama 3.1 8B.
  The other model types were tested with small random models. Before its first answer about a model, conewise compares
  itself with full passes on that model.
- Circuits found with `objective="maximise"` do a task more strongly than the model does. That is what one of the
  benchmark's scores asks for, but it does not explain the model. The default, `"match"`, does not do that.

## Development

```bash
pip install -e '.[dev]'
pytest            # about 7 minutes on two cores; -m "not slow" skips tests that need the Hugging Face Hub
ruff check . && ruff format --check .
```

Apache-2.0 licensed. [Compatibility](docs/compatibility.md) lists which model types run at full speed, which save less
work, and which are refused with an error. Please open an issue with the name of the model if

- a number differs from the one that `naive=True` gives by more than rounding,
- `m.verify()` returns something slower than that page says, or
- a decoder model that you need is refused, or fails with an error that does not explain itself.
