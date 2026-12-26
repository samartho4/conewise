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

![Only the cone is recomputed](cone.svg)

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
168 interventions x 8 prompts, 12 layers, 14 positions
  one full forward pass per intervention         225,792 layer-positions   100.0%
  skip 1,040 of 1,344 that cannot matter           51,072 layer-positions    22.6%
  start at the layer that is edited                26,656 layer-positions    11.8%
  recompute only positions after the edit           9,712 layer-positions     4.3%
```

(The numbers depend on the prompts. This is the best kind of case: one token differs, late in the prompt.)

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

## 4. Circuit search

One-shot attribution scores every edge on the intact model and keeps the best ones. Those scores go stale as
soon as edges are removed, because an edge's effect depends on what else is there.

`CircuitSearch` keeps asking at the current circuit instead:

1. Start with the whole model as the circuit.
2. Take the gradient of the objective with respect to every edge, on a small batch, at the current circuit.
   Scale it to unit size and add it to a running total. The scaling matters: gradients at large circuits are
   much larger, and would otherwise drown what is learned later.
3. Keep the edges with the largest totals. The allowed number of edges shrinks from step to step until it
   reaches the target.
4. Near the end of each size, let the circuits that are visited vote. The edges present most often form the
   **consensus circuit**. On GPT-2 this scored clearly better on validation prompts than the last circuit
   visited.
5. Continue to the next smaller size from there.

Two objectives are built in. `match` asks for the model's own logit difference on every prompt (what CMD
rewards). `maximise` asks for the largest logit difference (what CPR rewards). Prefer `match` if you want to
*explain* the model: a circuit with a very high CPR is not a faithful description of it, it is a subnetwork
that does the task much more strongly than the model does.

## What this does not do

- It does not speed up a single forward pass. Serving systems such as vLLM do that; conewise removes
  *repeated* work across many interventions.
- It needs decoder-only models whose layers run one after another. Encoder-decoder models are not supported.
- An edit at the first layer and first position has the whole model as its cone, so there is nothing to save.
- The edge kernel supports GPT-2, Llama, Mistral, Qwen2, Qwen3 and GPT-NeoX. Gemma's extra norms after
  attention need a different mixing rule and are not supported there. Sweeps do support Gemma.
