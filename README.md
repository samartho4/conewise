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

These are the name movers, inhibition heads and induction heads that took a research paper to find.

- **Exact.** It replays your model's own layers, so results match full forward passes up to rounding. It
  checks this on your model before the first sweep.
- **Fast where it counts.** An edit at layer 8, position 9 cannot change layer 3 or position 2, so those are
  never recomputed. `grid.plan.explain()` shows what was skipped.
- **No porting.** Works on unmodified Hugging Face decoder models: tested on GPT-2, Llama, Mistral, Qwen2,
  Qwen3, Gemma 2, GPT-NeoX, Phi-3 and OLMo 2.
- **Circuits.** A search that finds small sets of edges carrying a behaviour, with the benchmark tooling to
  score them.
- **Made for agents too.** An MCP server, a sandbox that starts code in about 20 ms with the model already
  loaded, and experiments that travel as a single file. No repository, editor or terminal needed.

<!-- RESULTS -->
> **Preview.** The full speed and circuit benchmarks are still running. Numbers will be added here when they
> are final. See [what is measured](benchmarks/sweeps/README.md).
<!-- /RESULTS -->

## Install

conewise is not on PyPI yet. Install the wheel or the source folder:

```bash
pip install ./conewise-0.1.0-py3-none-any.whl     # or: pip install ./conewise
```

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

**While generating**, keep interventions switched on for a block of code:

```python
with m.intervene(Do("resid_pre", 6, cw.Add(4 * direction))):
    m.hf.generate(**inputs)
```

## Circuits

```bash
conewise bench search --model gpt2 --task ioi --objective match --out circuits/ioi_gpt2
conewise bench score circuits/ioi_gpt2 --model gpt2 --task ioi --split test
```

This searches circuits of nine sizes on the [Mechanistic Interpretability Benchmark](https://github.com/aaronmueller/MIB)
and scores them with its two metrics. Files are written in the benchmark's own format. From Python, use
`EdgeKernel` and `CircuitSearch` on your own prompts. [How it works](docs/how-it-works.md) explains the method.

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
- Everything so far was developed and tested on CPUs. The code is device-agnostic, but GPU performance has not
  been measured or tuned.
- A circuit with a high CPR score is not an explanation of the model. It amplifies the behaviour. Use the
  `match` objective when you want faithfulness.

## Development

```bash
pip install -e '.[dev]'
pytest            # about 5 minutes on two cores; -m "not slow" skips tests that need the Hugging Face Hub
ruff check . && ruff format --check .
```

Apache-2.0 licensed. [Compatibility](docs/compatibility.md) lists which model types run at full speed, which save less
work, and which are refused with an error. Please open an issue with the name of the model if

- a number differs from the one that `naive=True` gives by more than rounding,
- `m.verify()` returns something slower than that page says, or
- a decoder model that you need is refused, or fails with an error that does not explain itself.
