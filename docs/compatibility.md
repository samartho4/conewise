# Compatibility

<!-- Written by benchmarks/architectures.py from benchmarks/_compatibility.md. Change those, not this page. -->

conewise 0.1.0 was tried on all 204 causal language model types of transformers 5.27.1, with
torch 2.16.0+cpu and Python 3.12.3. The names on this page are values of `model_type` in a model's
`config.json`.

| outcome | model types |
| --- | --- |
| [Exact, at full speed](#exact-at-full-speed) | 89 |
| [Exact, with partial reuse](#exact-with-partial-reuse) | 10 |
| [Exact, but only with full passes](#exact-but-only-with-full-passes) | 7 |
| [Refused with an error](#refused-with-an-error) | 83 |
| [Not tested](#not-tested) | 15 |
| Accepted, but wrong | 0 |

No model that conewise accepted gave a wrong number.

**What was tried.** For each type: a random model with four small layers, and prompts of nine tokens. Every
site was patched in every layer, and the result was compared with complete forward passes that use plain
PyTorch hooks and no code of conewise. The residual stream, attention heads and MLP outputs were also patched
with padded prompts of different lengths. Sliding windows were shorter than the prompts. Multimodal models got
text only. The largest difference between an accepted model and the reference was 3e-05 logits, which is
rounding.

**What this does not show.** Real checkpoints are larger and may use settings that the small ones do not. This
is why conewise also runs `verify()` on your model before it answers anything about it.

## Exact, at full speed

`verify()` returns `"full"`: layers and positions before an edit are reused.

`afmoe`, `apertus`, `apertus1p5_text`, `arcee`, `aria_text`, `bitnet`, `codegen`, `cohere`, `cohere2`,
`cohere2_moe`, `cohere_compass_text`, `cwm`, `doge`, `dots1`, `emu3`, `ergo`, `ernie4_5`, `ernie4_5_moe`,
`exaone`, `exaone4`, `exaone_moe`, `falcon`, `flex_olmo`, `fuyu`, `gemma`, `gemma2`, `gemma3`, `gemma3_text`,
`gemma4_unified`, `gemma4_unified_text`, `glm`, `glm4`, `glm4_moe`, `got_ocr2`, `gpt-sw3`, `gpt2`,
`gpt_bigcode`, `gpt_neox`, `gptj`, `granite`, `granitemoe`, `granitemoeshared`, `helium`, `hunyuan_v1_dense`,
`hunyuan_v1_moe`, `hy_v3`, `hyperclovax`, `internlm3`, `iquestcoder`, `jais2`, `kolibri1`, `laguna`, `llama`,
`llama4`, `llama4_text`, `mellum`, `minicpm5_moe`, `minimax_m2`, `minimax_m3_vl_text`, `ministral`,
`ministral3`, `mistral`, `mixtral`, `moshi`, `moss_transcribe_diarize`, `nanochat`, `nemotron`, `olmo`,
`olmo2`, `olmo3`, `olmoe`, `opt`, `param2moe`, `persimmon`, `phi`, `phi3`, `phi4_multimodal`, `phimoe`,
`qwen2`, `qwen2_moe`, `qwen3`, `qwen3_moe`, `sarvam_moe`, `seed_oss`, `smollm3`, `solar_open`, `stablelm`,
`starcoder2`, `vaultgemma`.

## Exact, with partial reuse

`verify()` returns `"layers"`: only the layers before an edit are reused. Most of these models cache their
keys and values in another form than attention uses, for example compressed.

`axk1`, `beam`, `deepseek_v2`, `deepseek_v3`, `diffllama`, `glm4_moe_lite`, `jetmoe`, `minicpm3`,
`sarvam_mla`, `youtu`.

## Exact, but only with full passes

`verify()` returns `"none"` and warns: every intervention costs a complete forward pass, so there is no gain
in speed. The layers of these models need something that conewise does not replay, such as embeddings for
every layer or a state-space part.

`axk2`, `deepseek_v32`, `falcon_h1`, `gemma4`, `gemma4_text`, `glm_moe_dsa`, `zaya`.

## Refused with an error

conewise raises an error before it returns a number.

- No stack of layers that starts with attention, mostly state-space models and hybrids (29): `bamba`,
  `cpmant`, `ctrl`, `dbrx`, `falcon_mamba`, `granitemoehybrid`, `hrm_text`, `jamba`, `lara_mini`, `lfm2`,
  `lfm2_moe`, `lfm3`, `longcat_flash`, `mamba`, `mamba2`, `nemotron_h`, `olmo_hybrid`, `qwen3_5`,
  `qwen3_5_moe`, `qwen3_5_moe_text`, `qwen3_5_text`, `qwen3_next`, `qwen4`, `qwen4_moe`, `qwen4_moe_text`,
  `qwen4_text`, `recurrent_gemma`, `xlm`, `xlstm`.
- No final norm found, mostly encoders and encoder-decoder models (33): `bart`, `bert`, `bert-generation`,
  `big_bird`, `bigbird_pegasus`, `biogpt`, `blenderbot`, `blenderbot-small`, `camembert`, `data2vec-text`,
  `electra`, `ernie`, `git`, `marian`, `mbart`, `megatron-bert`, `mvp`, `openai-gpt`, `pegasus`, `plbart`,
  `prophetnet`, `rembert`, `roberta`, `roberta-prelayernorm`, `roc_bert`, `roformer`, `rwkv`, `trocr`,
  `whisper`, `xglm`, `xlm-roberta`, `xlm-roberta-xl`, `xmod`.
- Attention code of their own, which conewise cannot see (6): `bailing_hybrid`, `bloom`, `gpt_neo`,
  `gpt_neox_japanese`, `kimi_linear`, `minimax`.
- Attention or readout that conewise does not reproduce (10): `deepseek_v4`, `dory`, `flint`, `gpt_oss`,
  `granite_swa`, `granitemoe_swa`, `hy_v4`, `inkling_text`, `mimo_v2_flash`, `modernbert-decoder`.
- Other reasons, which the error message does not explain well (5): `gemma3n_text`, `inkling2_loop_text`,
  `inkling2_text`, `mllama`, `mpt`.

## Not tested

The script could not build or follow a small random version of these. They may work: `verify()` tells.

`blt`, `dots3_note`, `dots3_note_text`, `gemma3n`, `gemma4_assistant`, `gemma4_unified_assistant`,
`kolibri1_1`, `musicgen`, `musicgen_melody`, `qwen4_exp`, `qwen4_exp_text`, `reformer`, `xlnet`, `zamba`,
`zamba2`.

## Sites that are missing

This is about the models that conewise accepts. Asking for a missing site raises an error.

- `mlp_out` (3): `llama4`, `llama4_text`, `opt`.
- `mlp_act` (22): `afmoe`, `beam`, `cohere2_moe`, `ernie4_5_moe`, `flex_olmo`, `granitemoe`,
  `granitemoeshared`, `hy_v3`, `jetmoe`, `laguna`, `llama4`, `llama4_text`, `mellum`, `minimax_m2`,
  `minimax_m3_vl_text`, `mixtral`, `olmoe`, `opt`, `phimoe`, `qwen2_moe`, `qwen3_moe`, `zaya`.
- `mlp_act` works, but in expert layers it holds only the neurons of the shared expert (18): `aria_text`,
  `axk1`, `axk2`, `deepseek_v2`, `deepseek_v3`, `deepseek_v32`, `dots1`, `ergo`, `exaone_moe`, `glm4_moe`,
  `glm4_moe_lite`, `glm_moe_dsa`, `kolibri1`, `minicpm5_moe`, `param2moe`, `sarvam_mla`, `sarvam_moe`,
  `solar_open`.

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

Everything here ran on a CPU in float32. On GPUs, activation patching ran with GPT-2 and Qwen2.5-0.5B in float32 and with
Llama 3.1 8B in bfloat16, and the [circuit searches](how-it-works.md#7-large-models-on-a-gpu) ran in float16, with a model
on one device or spread over two. The other functions were not tried on a GPU, and quantised models were not tried at all.
