# Compatibility

<!-- Written by benchmarks/architectures.py from benchmarks/_compatibility.md. Change those, not this page. -->

conewise {conewise} was tried on all {total} causal language model types of transformers {transformers}, with
torch {torch} and Python {python}. The names on this page are values of `model_type` in a model's
`config.json`.

| outcome | model types |
| --- | --- |
| [Exact, at full speed](#exact-at-full-speed) | {n_full} |
| [Exact, with partial reuse](#exact-with-partial-reuse) | {n_layers} |
| [Exact, but only with full passes](#exact-but-only-with-full-passes) | {n_none} |
| [Refused with an error](#refused-with-an-error) | {n_refused} |
| [Not tested](#not-tested) | {n_not_tested} |
| Accepted, but wrong | {n_wrong} |

{wrong}

**What was tried.** For each type: a random model with four small layers, and prompts of nine tokens. Every
site was patched in every layer, and the result was compared with complete forward passes that use plain
PyTorch hooks and no code of conewise. The residual stream, attention heads and MLP outputs were also patched
with padded prompts of different lengths. Sliding windows were shorter than the prompts. Multimodal models got
text only. The largest difference between an accepted model and the reference was {error} logits, which is
rounding.

**What this does not show.** Real checkpoints are larger and may use settings that the small ones do not. This
is why conewise also runs `verify()` on your model before it answers anything about it.

## Exact, at full speed

`verify()` returns `"full"`: layers and positions before an edit are reused.

{full}

## Exact, with partial reuse

`verify()` returns `"layers"`: only the layers before an edit are reused. Most of these models cache their
keys and values in another form than attention uses, for example compressed.

{layers}

## Exact, but only with full passes

`verify()` returns `"none"` and warns: every intervention costs a complete forward pass, so there is no gain
in speed. The layers of these models need something that conewise does not replay, such as embeddings for
every layer or a state-space part.

{none}

## Refused with an error

conewise raises an error before it returns a number.

{refused}

## Not tested

The script could not build or follow a small random version of these. They may work: `verify()` tells.

{not_tested}

## Sites that are missing

This is about the models that conewise accepts. Asking for a missing site raises an error.

{sites}

In a mixture of experts each expert sees only some of the tokens, so there is often no set of neurons that all
tokens share.

## Notes on single types

- **Gemma 2** needs transformers 5.21 or newer, or `cw.load(name, attn_implementation="eager")`. Before 5.21
  its default attention left out the limit on attention scores (`attn_logit_softcapping`) that the model was
  trained with. conewise applies the limit, so its numbers would differ from those of the model you loaded.
- **Gemma 4** depends on the settings of the checkpoint. With `hidden_size_per_layer_input: 0` it runs at full
  speed. With embeddings for every layer, as in the model tried here, each intervention is a full pass. With
  `num_kv_shared_layers` above 0 conewise refuses it, and the error message does not say why.
- **Multimodal models** may be refused if their image or audio tower has as many layers as the text model.

## Versions

conewise needs Python 3.10, torch 2.4 and transformers 5.0, or newer. Not every combination of them works, and
pip does not check this, because transformers lists torch only as an optional requirement:

| transformers | needs at least |
| --- | --- |
| 5.0 to 5.14 | torch 2.4, Python 3.10 |
| 5.15 to 5.19 | torch 2.5, Python 3.10 |
| 5.20 | torch 2.6, Python 3.10 |
| 5.21 and newer | torch 2.6, Python 3.11 |

The core tests of conewise pass with the oldest set (Python 3.10, torch 2.4.0, transformers 5.0.0, numpy
1.26.0) and with torch 2.6.0 and transformers 5.27.1. Older versions of transformers support fewer types: with
5.0, for example, `falcon` and `gptj` are refused.

Everything here ran on a CPU in float32. GPUs, quantised models and models that are spread over several
devices were not tried.
