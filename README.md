<h1 align="center">conewise</h1>

<p align="center"><b>Interpretability infrastructure that recomputes only what an intervention can change.</b></p>

<p align="center">
  <a href="https://github.com/samartho4/conewise/actions/workflows/ci.yml"><img alt="Tests" src="https://github.com/samartho4/conewise/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://pypi.org/project/conewise/"><img alt="PyPI" src="https://img.shields.io/pypi/v/conewise?color=257de0"></a>
  <a href="https://colab.research.google.com/github/samartho4/conewise/blob/main/examples/tour.ipynb"><img alt="Open in Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
  <a href="https://kaggle.com/kernels/welcome?src=https://github.com/samartho4/conewise/blob/main/examples/tour.ipynb"><img alt="Open in Kaggle" src="https://kaggle.com/static/images/open-in-kaggle.svg"></a>
  <a href="https://huggingface.co/samartho4/conewise-mib-circuits"><img alt="Circuits on Hugging Face" src="https://img.shields.io/badge/circuits-Hugging%20Face-ffd21e?logo=huggingface&logoColor=ffd21e"></a>
  <a href="LICENSE"><img alt="Licence: Apache 2.0" src="https://img.shields.io/badge/licence-Apache%202.0-257de0"></a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/cone-moving-dark.svg">
  <img alt="A grid with the 12 layers of GPT-2 and the words of a sentence. A change at layer 8 and the second John lights up 20 of 168 cells: those above it and to the right of it run again, the others are kept from the first run." src="docs/img/cone-moving-light.svg">
</picture>

To find out how a language model does something, you change its activations and look at what happens to the answer. One
question takes one run of the model, and a study needs thousands. conewise keeps the first run and repeats only the part that a
change can reach. The answers are those of full runs, up to rounding.

- **Patch every layer and word of Llama 3.1 8B in 1.3 seconds.** Other libraries need 18, or about 8 if you leave out by hand the
  words that cannot matter.
- **Find circuits:** the few connections that do a job without the rest of the model. On a public benchmark, they beat the best
  other public entry in 23 of 24 comparisons.
- **Use your own model.** It works on unmodified Hugging Face models, among them Llama, Qwen, Mistral, Gemma, Phi and OLMo.
  [106 types](docs/compatibility.md) gave exact results.

**New:** [GPT-2 looks at gender when it guesses who gets the drink](docs/who-gets-the-drink.md), and so does Llama 3.1. The usual
benchmark can hardly show that, because 715 of its 1,000 test sentences are about two men.

## Try it in your browser

| Notebook | What you will see | You need | |
| --- | --- | --- | --- |
| **[How much can you cut?](examples/cut.ipynb)** | Keep 64 of GPT-2's 32,491 connections and watch it still pick the right name, with your own names | 2 minutes, no GPU | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samartho4/conewise/blob/main/examples/cut.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/samartho4/conewise/blob/main/examples/cut.ipynb) |
| **[Who gets the drink?](examples/drink.ipynb)** | GPT-2 guesses by gender. Try your own names, and see where in the model it happens | 4 minutes, no GPU | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samartho4/conewise/blob/main/examples/drink.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/samartho4/conewise/blob/main/examples/drink.ipynb) |
| **[First steps](examples/tour.ipynb)** | The heads of GPT-2 that keep track of a name, and a circuit that chooses between "is" and "are" | 4 minutes, no GPU | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samartho4/conewise/blob/main/examples/tour.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/samartho4/conewise/blob/main/examples/tour.ipynb) |
| **[Where is Paris?](examples/capitals.ipynb)** | Where Qwen3 keeps the capital of France, and whether the same circuit works when you ask in other words | 3 minutes, a free GPU | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samartho4/conewise/blob/main/examples/capitals.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/samartho4/conewise/blob/main/examples/capitals.ipynb) |
| **[How few connections?](challenge)** | An open challenge: the smallest circuit of GPT-2 that also works in sentences it was not made for | 3 minutes, a free GPU | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samartho4/conewise/blob/main/challenge/challenge.ipynb) [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/samartho4/conewise/blob/main/challenge/challenge.ipynb) |

## Or on your machine

```bash
pip install conewise
```

```python
import conewise as cw

m = cw.load("openai-community/gpt2")
pair = m.pair(
    clean="When John and Mary went to the store, John gave a drink to",
    corrupt="When John and Mary went to the store, Mary gave a drink to",
    answer=" Mary",
    foil=" John",
)
m.patch(pair, "resid_pre")  # every layer and every word
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-dark.svg">
  <img alt="Heatmap of the result, 12 layers and 14 words. Up to layer 7, nearly all of the answer comes back at the word that differs. In layers 8 and 9 it moves to the last word." src="docs/img/sweep-light.svg">
</picture>

Up to layer 7, the answer sits on the name that is different. Then it moves to the last word. Which heads move it?

```python
print(m.patch(pair, "z"))  # every attention head
```

```
Grid(z: 12 layer x 12 head, 1 prompt)
  layer 8, head 10                 effect +0.251
  layer 7, head 3                  effect +0.172
  layer 10, head 7                 effect -0.138
  layer 5, head 5                  effect +0.135
  layer 9, head 9                  effect +0.128
```

[The paper on this task](https://arxiv.org/abs/2211.00593) found these heads by hand.

Heads do not work alone. A circuit is a small set of connections that does the job without the others, and conewise searches for one:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/circuit-dark.svg">
  <img alt="A circuit of GPT-2 for this question. 64 of 32,491 connections run from the input over 13 attention heads and the first six MLPs to the answer." src="docs/img/circuit-light.svg">
</picture>

Nobody told the search about the paper. All 13 heads in [this circuit](https://huggingface.co/samartho4/conewise-mib-circuits) are
among the 26 that the paper describes. But when a man and a woman are in the sentence, a circuit this small loses a part of the
effect, because [GPT-2 also looks at gender](docs/who-gets-the-drink.md). How few connections are enough for *any* sentence? That is
[an open challenge](challenge), and you can take part.

conewise needs Python 3.10, PyTorch 2.4 and transformers 5, or newer.

## What you can do

```python
m.patch(pair, "mlp_out")  # copy activations from one run into another
m.ablate(pair, "z", "mean")  # switch heads off
m.steer(pair, vector, coefficients=[-4, 4])  # push the model in a direction
m.screen(pair, "z", k=20)  # estimate everything with one backward pass, then measure the top 20

circuit = m.circuit(pairs, size=0.01)  # 1% of all connections that do the job alone
m.measure(circuit, other_pairs)  # do they still do it on other prompts?
circuit.push_to_hub("you/my-circuit")  # share them
```

The [guide](docs/guide.md) has all places you can change, your own combinations of changes, sparse autoencoders and changes while
the model writes text. [How it works](docs/how-it-works.md) explains the method and what it owes to others.

## Results

### Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/speed-dark.svg">
  <img alt="Bar chart: patching every layer and word of Llama 3.1 8B takes 1.3 seconds with conewise, 17.8 with nnsight, 17.9 with PyTorch hooks in batches, 18.2 with TransformerLens and 18.4 with pyvene." src="docs/img/speed-light.svg">
</picture>

How much you gain depends on the model, the machine and the prompts:

<!-- RESULTS -->
| Times faster than the fastest other library | GPT-2, CPU | Qwen2.5-0.5B, CPU | GPT-2, GPU | Qwen2.5-0.5B, GPU | Llama 3.1 8B, GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| residual stream, every layer and position | 13x | 16x | 6.3x | 9.0x | 14x |
| MLP outputs, every layer and position | 13x | 16x | 5.7x | 8.4x | 13x |
| attention heads | 4.2x | 4.2x | 2.8x | 3.3x | 4.3x |
| attention heads, every position | – | – | 11x | 15x | – |
<!-- /RESULTS -->

In these prompts, one late word differs. That suits conewise, because it skips the words before that word by itself. If you do that by
hand in the other libraries, the gain in the rows with words or positions is about half as large. When the prompts differ from the
first name on, conewise is 1.8 to 3.8 times faster with GPT-2 on the CPU. It pays with memory: 2.6 GB on top of Llama 3.1 8B, where the others need 0.3 GB.
[All numbers, and how they were measured](benchmarks/sweeps/RESULTS.md)

### Circuits

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/circuits-dark.svg">
  <img alt="Scores of circuits for twelve pairs of a model and a task. conewise has the better score in 23 of 24 comparisons with the best other public entry. The numbers are in the table below." src="docs/img/circuits-light.svg">
</picture>

These are the twelve tests of the [Mechanistic Interpretability Benchmark](https://huggingface.co/spaces/mib-bench/leaderboard),
on its public test prompts, all scored with the same code. CMD says how far circuits are from behaving like the whole model. CPR
rewards circuits that do the task as strongly as possible. They are not leaderboard scores: the leaderboard uses private prompts,
and the entry waits in its queue. [All numbers, and how they were made](benchmarks/mib/README.md)

<details>
<summary>The same as a table</summary>

<!-- MIB -->
| | CMD: conewise | best other entry | CPR: conewise | best other entry |
| --- | ---: | :--- | ---: | :--- |
| GPT-2, IOI | **0.0049** | 0.0087 (Ray edge exchange) | **8.96** | 8.76 (IterReLin) |
| Qwen2.5-0.5B, IOI | 0.0043 | **0.0011** (IterReLin, faithful version) | **4.68** | 4.42 (IterReLin) |
| Qwen2.5-0.5B, multiple choice | **0.0010** | 0.0035 (Response-calibrated matching) | **7.65** | 7.51 (IterReLin) |
| Gemma 2 2B, IOI | **0.0015** | 0.0043 (Ray edge exchange) | **5.24** | 5.00 (MAttr) |
| Gemma 2 2B, multiple choice | **0.0016** | 0.0021 (Ray edge exchange) | **4.96** | 3.93 (MAttr) |
| Gemma 2 2B, ARC Easy | **0.0019** | 0.0057 (Ray edge exchange) | **5.14** | 4.04 (MAttr) |
| Llama 3.1 8B, IOI | **0.0020** | 0.0025 (Ray edge exchange) | **9.22** | 7.25 (MAttr) |
| Llama 3.1 8B, multiple choice | **0.0019** | 0.0157 (Ray edge exchange) | **8.10** | 6.23 (MAttr) |
| Llama 3.1 8B, addition | **0.0008** | 0.0012 (Ray edge exchange) | **5.88** | 4.38 (MAttr) |
| Llama 3.1 8B, subtraction | **0.0004** | 0.0010 (Ray edge exchange) | **7.12** | 4.81 (MAttr) |
| Llama 3.1 8B, ARC Easy | **0.0023** | 0.0080 (Ray edge exchange) | **9.48** | 7.33 (MAttr) |
| Llama 3.1 8B, ARC Challenge | **0.0039** | 0.0130 (Ray edge exchange) | **9.19** | 7.86 (MAttr) |
<!-- /MIB -->

</details>

All of these circuits [are on Hugging Face](https://huggingface.co/samartho4/conewise-mib-circuits).

## Share a circuit

Finding a circuit is half of the work. The other half is to find out whether it holds, and that is easier with more people:

```python
circuit = cw.Circuit.load("somebody/their-circuit")  # opens it, and never runs code from it
m.measure(circuit, pair)  # tests it on your prompts
```

`circuit.push_to_hub("you/my-circuit")` uploads yours with a page that shows its numbers.
[Every shared circuit](https://huggingface.co/models?other=conewise) is one click away.

## Let an agent do it

`conewise serve` is a server for the Model Context Protocol. In Claude Code, for example:

```bash
claude mcp add conewise -- conewise serve
```

Then ask: *"In GPT-2, which heads decide between 'is' and 'are' after 'The keys near the window'?"* The agent gets tools for all of
the above, and a sandbox that starts its code with the model already loaded. Finished experiments fit into one file that others can
run again. [More about agents](docs/agents.md)

## When to use something else

- [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) has the most tutorials and one set of names for the
  parts of every model. It is the better place to learn, and to build small models from scratch.
- [nnsight](https://github.com/ndif-team/nnsight) runs any code of yours inside any PyTorch model, also on remote servers with models
  that do not fit on your machine.
- [pyvene](https://github.com/stanfordnlp/pyvene) trains interventions.

conewise is for asking many questions about the same prompts. It does not make a single run faster, and it is young.

## Good to know

- conewise compares itself with full runs on your model before its first answer. If something does not fit, it says so and takes
  the slow way, or refuses. `naive=True` turns every shortcut off.
- It needs decoder-only models whose layers run one after another.
- Circuit searches support GPT-2, Llama, Mistral, Qwen2, Qwen3, Gemma 2 and GPT-NeoX. Gemma 2 2B needs a GPU with 16 GB, Llama 3.1
  8B one with 24 GB or two with 16 GB.
- GPUs work. For GPT-2 and Qwen3 0.6B on an NVIDIA T4, every function was compared with full runs. In float32, no result was off by
  more than 0.0001 logits. In float16, which rounds more, it was up to 0.1. [This script](benchmarks/exactness.py) does the same for your model.
- Circuits found with `objective="maximise"` do a task more strongly than the model does. One score of the benchmark asks for that,
  but it does not explain the model. The default, `"match"`, looks for circuits that behave like the model.

## Join in

- **Take the challenge:** [how few connections does GPT-2 need?](challenge)
- **Follow an open trail:** [how does GPT-2 get from the giver's name to the other gender?](docs/who-gets-the-drink.md) Nobody knows yet.
- **Ask, or show what you found:** [Discussions](https://github.com/samartho4/conewise/discussions)
- **A number looks wrong, or your model is refused:** [open an issue](https://github.com/samartho4/conewise/issues/new/choose)
- **Write code:** start with a [good first issue](https://github.com/samartho4/conewise/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
  and [CONTRIBUTING.md](CONTRIBUTING.md)

If you like conewise, a star helps others to find it.

## Cite

```bibtex
@software{sharma2026conewise,
  title  = {conewise: interpretability infrastructure that recomputes only what an intervention can change},
  author = {Samarth Sharma},
  year   = {2026},
  url    = {https://github.com/samartho4/conewise}
}
```

conewise is directed and maintained by [Samarth Sharma](https://github.com/samartho4). The code, the tests and the experiments were
written and run with Claude, an AI model. You can check every number here with the scripts in [benchmarks](benchmarks).
Apache 2.0 licence.
