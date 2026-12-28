# How conewise works

conewise answers one kind of question: *what would the model have done if this activation had been
different?* Interpretability work asks that question thousands of times, once per layer, head and
position. Asking it naively costs one full forward pass each time. Almost all of that work is repeated.

## 1. The causal cone

In a decoder-only transformer, information only moves up (to later layers) and to the right (to later
positions). So an edit at layer `l` and position `p` cannot change

- any layer before `l`, or
- any position before `p`, at any layer.

What it *can* change is its **causal cone**: layers from `l` on, positions from `p` on. Everything else is
already known from the run without the edit.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/cone-dark.svg">
  <img alt="A grid of 12 layers and 14 words. After a change at layer 8 and word 9, only the 20 cells above and to the right of it run again." src="img/cone-light.svg">
</picture>

conewise records one base run: the residual stream entering every layer, the keys and values of every
layer, and the exact arguments the model passed to each of its layers. To evaluate an edit it calls the
model's *own* decoder layers on the cone. Attention layers receive the recorded keys and values for the
positions before the cone, through the same cache interface that text generation uses.

No layer is re-implemented. This is why a new Hugging Face architecture usually works on the day it is
released, and why results match a full forward pass up to floating-point rounding.

### What is never computed at all

- **No-ops.** If the patched-in value equals the value already there, nothing changes. With matched prompts
  this is common: every activation before the first differing token is identical in both runs.
- **Dead edits.** An edit after the last attention layer, at a position the metric does not read, cannot
  reach the metric.
- **Unused logits.** A logit difference needs two logits, not fifty thousand. A metric that names its
  tokens only pays for those.

### The planner

What remains is grouped into batches. Interventions that start at the same position share a batch, and each
row *joins* the batch at its own entry layer. Neighbouring start positions are merged when recomputing a few
extra positions costs less than launching another set of layer calls. `Plan.explain()` shows the outcome:

```
168 interventions x 1 prompts, 12 layers, 14 positions
  one full forward pass per intervention           28,224 layer-positions   100.0%
  skip 112 of 168 that cannot matter                9,408 layer-positions    33.3%
  start at the layer that is edited                 4,788 layer-positions    17.0%
  recompute only positions after the edit           1,182 layer-positions     4.2%
  -> 3 replays, 34 layer calls, 23.9x less work
```

This is the output of `examples/names.py`. The numbers depend on the prompts, and this is close to the best case:
only one token differs, and it comes late.

### It checks itself

Before its first answer about a model, conewise compares a few replays with complete forward passes on random
prompts. If they disagree, it turns off position reuse, then layer reuse, and it warns if nothing can be reused.
It would rather be slow than wrong. `Model.verify()` runs the check by hand and returns what is reused, and
every sweep accepts `naive=True` to run the slow path.

## 2. Reaching inside attention without adapters

Current versions of transformers route the attention of nearly every model through one pluggable function.
conewise registers its own. That gives it the queries, keys, values, attention pattern and per-head output
of all these models, with no table of module names to maintain. Attention patterns are only materialised
when an intervention needs them; otherwise the fast built-in attention runs.

Two kinds of models are refused with an error: those with attention code of their own, such as BLOOM, and those
whose attention does something that the built-in function cannot, such as gpt-oss with its attention sinks.
[Compatibility](compatibility.md) lists every model type that was tried.

## 3. Circuits: the edge kernel

A *circuit* is a set of edges between components. Testing one means rebuilding the input of every head and
MLP from its upstream components, taking each from the current run if the edge is in the circuit and from a
counterfactual run if it is not. GPT-2 small has 32,491 such edges, Qwen2.5-0.5B has 179,749.

`EdgeKernel` holds its own copy of the weights in a shape suited to this. Three ideas make it fast:

1. **Active window.** A prompt and its counterfactual share a prefix. Before the first differing token every
   activation is the same in both runs, whatever the circuit is. Those positions only contribute fixed keys
   and values. For the IOI task about 6 of 17 positions remain.
2. **Differences.** With `D[source] = activation - counterfactual activation`, mixing the inputs of a whole
   layer is one matrix product, `M.T @ D`. Working in differences also limits what reduced precision costs,
   because most of the error is relative to the effect and not to the much larger activation it is part of. With
   bfloat16 products on GPT-2 (24 IOI prompts), the effects of circuits were off by less than 2% of the largest
   effect. The counterfactual run is rounded too, which moves single logit differences by up to 0.07. So search
   in bfloat16, and report numbers in float32.
3. **A hand-written reverse pass.** Attention and MLP share the form `norm -> linear -> f -> linear`. Autograd
   only handles the small nonlinear core `f`. The gradient with respect to all edges costs about two extra
   matrix products per layer.

The gradient is taken *at the current circuit*, for edges that are in it and for edges that are not. So it
answers "what would adding this edge do to the circuit I have now?", which is what a search needs.

## 4. Circuits that behave like the model

A circuit can have the right logit difference on average and the wrong one on every single prompt. It will not survive
a change of prompts. So `MatchSearch`, which `m.circuit(pair)` uses, works on the error of each prompt. It starts with
the whole model and goes through rounds:

1. **Measure.** Take a few hundred prompts. At the current circuit, compute how far each prompt is from the model, and
   how much each edge would move each prompt. That is a table with one row per prompt and one column per edge. One
   forward and one reverse pass fill it, because prompts do not interact: the table costs about as much as its average.
2. **Choose.** To first order, switching an edge on or off adds or subtracts its column from the errors. Pick the
   switches that bring all errors closest to zero, one at a time: this is
   [matching pursuit](https://doi.org/10.1109/78.258082). Tens of thousands of edges compete, so some look good by
   luck. The prompts are therefore split into eight groups, and an edge is only credited with the gain that the groups
   agree on: their average minus one standard error.
3. **Check.** The estimate gets worse with every switch. Try none, a few, more and all of the switches on *other*
   prompts, and keep the best. Those prompts are the ones measured in the next round, so the check is nearly free.

On the way to a smaller size, every round also removes a fifth of the edges: those with the smallest effects, with the
choice among them used to cancel errors. Measurements from the last two rounds are used again, since a few swaps hardly
change them. If prompts come in kinds, such as sentence templates, the average error of every kind is kept small as well.

This is what it finds in GPT-2 for the names task, scored on 512 prompts with names and objects that the search never saw. The error
per prompt is the average distance to the model's logit difference, as a share of the average effect:

| size | edges | faithfulness | error per prompt |
| --- | ---: | ---: | ---: |
| 50% | 16,245 | 1.001 | 0.9% |
| 20% | 6,498 | 1.002 | 2.9% |
| 10% | 3,249 | 0.997 | 4.0% |
| 5% | 1,624 | 0.998 | 4.9% |
| 2% | 649 | 0.999 | 6.6% |
| 1% | 324 | 0.981 | 9.9% |
| 0.5% | 162 | 0.953 | 13.9% |
| 0.2% | 64 | 0.945 | 20.2% |
| 0.1% | 32 | 0.747 | 36.0% |

Two other entries of the benchmark also exchange edges and check the exchanges on real prompts:
[Ray edge exchange](https://huggingface.co/GardienNova/mib-ray-edge-exchange) and
[Response-calibrated matching](https://huggingface.co/FugeCantabile/mib-response-calibrated-circuits). They describe their
methods in a few sentences and without code, so we cannot say how similar the methods are.

`m.circuit(pair, size=0.01)` runs this on your own prompts. It holds out every fourth prompt, reports faithfulness on
those, and returns the edges with their estimated effects.

## 5. Circuits that do a task as strongly as possible

The benchmark's other score, CPR, rewards circuits that do the task more strongly than the model does. `CircuitSearch`
(`objective="maximise"`) looks for those:

1. Start with the whole model as the circuit.
2. Take the gradient of the logit difference with respect to every edge, on a small batch, at the current circuit, and
   add it to a running total.
3. Keep the edges with the largest totals. The allowed number of edges shrinks from step to step until it
   reaches the target.
4. Continue to the next smaller size from there.

This loop is not new. [IterReLin](https://huggingface.co/WhyNotZJ/mib-circuits-reline), a submission to the
MIB benchmark, describes the same one. Three details of conewise's version matter:

- **Gradients are scaled to unit size** before they are added. Gradients at large circuits are much larger, and
  would otherwise drown what is learned later.
- **Old evidence gets a fixed share.** When the size changes, the total is scaled so that everything learned at
  earlier sizes weighs a quarter of what the new size will add. Without this, a small circuit is mostly chosen
  by what was true of a large one.
- **The circuits visited near the end vote.** They still flicker around a common core. The edges that are present
  most often form the *consensus circuit*.

What each one is worth, on GPT-2 and the IOI task, as faithfulness (higher is better):

| | circuit size | gradient steps | without | with |
| --- | --- | --- | --- | --- |
| scaled gradients | 20% | 300 | 13.4 | 14.2 |
| fixed share for old evidence | 2% | 250 | 9.6 | 10.8 |
| consensus instead of the last circuit | 50% | 800 | 13.8 | 14.6 |

These are single runs, measured on the same 128 validation prompts that were used to choose the settings, so
take them as a guide and not as a benchmark.

Do not use these circuits to *explain* a model. A circuit with a very high CPR is a subnetwork that does the task much
more strongly than the model does, not a description of what the model does.

## 6. Models that normalise twice

Gemma 2 puts another norm on what each attention layer writes. The heads of a layer are added up first and normalised
together. Every destination keeps other heads, so every destination sees another norm, and the input of a head is no
longer one weighted sum. The kernel does not build all those sums. The norm of a sum of vectors only needs their inner
products, which are a 9 by 9 matrix per layer and token for Gemma 2 2B. From those it computes the weights of a normal
weighted sum, with weights that differ from token to token. On small Gemma 2 models with random weights, the result agrees
with the benchmark's own code to about 0.0000001.

## 7. Large models on a GPU

Every destination reads its own mix of what all components below it wrote, so the kernel keeps the output difference of
every component for every token. In Llama 3.1 8B, these are 1,057 vectors with 4,096 numbers per token, and as many
gradients. On a GPU, the kernel runs in half precision and trades some computing for memory:

- **Layers read in groups.** Going through all those outputs takes long, however few destinations read them. So four layers
  read at once, and the kernel adds what they get from each other afterwards. Their gradients go back the same way.
- **Inputs are computed again** in the reverse pass instead of being kept. That leaves room for more tokens in one pass,
  so one trip through the weights serves more of them.
- **float16 has a small range.** Its largest number is 65,504. In Llama, gradients grow by a factor of 1,000 to 100,000 on
  their way down to the first layers. A single overflow ruins the running total of a search, and our first long run ended
  that way. Now the reverse pass rescales before every layer and keeps track of the factors.
- **Two GPUs can share the layers** of a model that is too large for one: `device=["cuda:0", "cuda:1"]`.

With Llama 3.1 8B, the effect of all 1.6 million edges on 16 prompts of the names task takes 0.7 seconds on one NVIDIA L4
with 24 GB. That is one step of a search.

## What this does not do

- It does not speed up a single forward pass. Serving systems such as vLLM do that; conewise removes
  *repeated* work across many interventions.
- It needs decoder-only models whose layers run one after another. Encoder-decoder models are not supported.
- An edit at the first layer and first position has the whole model as its cone, so there is nothing to save.
- The edge kernel supports GPT-2, Llama, Mistral, Qwen2, Qwen3, Gemma 2 and GPT-NeoX. Sweeps support many more model
  types.
