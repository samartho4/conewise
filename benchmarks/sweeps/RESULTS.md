# Results, 27 and 28 December 2026

Three sets of runs, all with prompts from the IOI task:

- **One late change**, on two CPU cores. Only one name near the end of the prompt is different between the clean and the
  corrupt prompt. That decides how much conewise can skip, and this is close to the best case.
- **Early changes**, on two CPU cores. All names are different, starting with the first ones. Only for GPT-2.
- **On a GPU**, one NVIDIA L4, with one late change. The largest sweeps are cut short there too, for all but conewise.

The runs on the CPU used `--rounds 3 --budget 10`, which is less than the defaults, and those on the GPU `--budget 20`, with
5 rounds for the small models and 3 for Llama 3.1. With Llama 3.1, `mlp` was a second run on the same machine, and `mlp` with nnsight
a third one. Nothing else was running on either machine.
[README.md](README.md) explains how the benchmark works.

# One late change

Intel(R) Xeon(R) Processor @ 2.10GHz, 2 of 2 cores, float32.
8 prompts per sweep, 3 timed rounds after a warm-up.

## openai-community/gpt2, 15 tokens per prompt

Seconds per sweep: median (min to max) over the rounds. `~` marks an extrapolated time: only the share of the
grid given in brackets was run.

|  | resid (12 x 15) | z (12 x 12) | mlp (12 x 15) |
| --- | ---: | ---: | ---: |
| `hf-hooks` | ~39.5 (30.7 to 40.9) [25%] | ~27.1 (22.0 to 36.0) [42%] | ~38.1 (37.5 to 38.3) [25%] |
| `hf-hooks-batched` | ~26.0 (23.1 to 31.1) [33%] | ~18.6 (15.5 to 19.9) [33%] | ~29.2 (25.7 to 31.8) [33%] |
| `transformer_lens` | ~31.9 (27.5 to 32.9) [33%] | ~17.4 (16.3 to 26.4) [50%] | ~31.0 (26.8 to 35.7) [25%] |
| `nnsight` | ~23.1 (21.3 to 28.8) [42%] | ~16.7 (15.2 to 20.8) [58%] | ~27.8 (22.7 to 29.1) [33%] |
| `pyvene` | ~26.1 (23.0 to 27.5) [33%] | ~17.9 (15.9 to 19.4) [58%] | ~28.4 (24.7 to 37.4) [33%] |
| `conewise` | 1.73 (1.73 to 2.10) | 4.07 (3.61 to 4.21) | 2.00 (1.98 to 2.28) |

How many times faster conewise is, compared within each round: median (min to max). Below 1x it is slower.

|  | resid (12 x 15) | z (12 x 12) | mlp (12 x 15) |
| --- | ---: | ---: | ---: |
| `hf-hooks` | ~19.5x (17.8 to 22.8) | ~6.7x (6.1 to 8.5) | ~18.7x (16.8 to 19.3) |
| `hf-hooks-batched` | ~14.8x (13.4 to 15.0) | ~4.6x (4.3 to 4.7) | ~13.9x (12.8 to 14.8) |
| `transformer_lens` | ~15.9x (15.7 to 18.5) | ~4.5x (4.1 to 6.5) | ~13.6x (13.6 to 17.8) |
| `nnsight` | ~13.4x (12.3 to 13.8) | ~4.2x (4.1 to 4.9) | ~12.8x (11.5 to 13.9) |
| `pyvene` | ~13.3x (12.4 to 15.9) | ~4.4x (4.4 to 4.6) | ~14.2x (12.5 to 16.4) |

Largest absolute difference from `hf-hooks` in the logit difference, over the cells that both ran:

|  | resid (12 x 15) | z (12 x 12) | mlp (12 x 15) |
| --- | ---: | ---: | ---: |
| `hf-hooks-batched` | 8e-05 (45 cells) | 2e-04 (48 cells) | 1e-04 (45 cells) |
| `transformer_lens` | 1e-04 (45 cells) | 2e-04 (60 cells) | 1e-04 (45 cells) |
| `nnsight` | 8e-05 (45 cells) | 2e-04 (60 cells) | 1e-04 (45 cells) |
| `pyvene` | 8e-05 (45 cells) | 2e-04 (60 cells) | 1e-04 (45 cells) |
| `conewise` | 2e-05 (45 cells) | 3e-05 (60 cells) | 2e-05 (45 cells) |

What conewise leaves out on these prompts (counted, not timed). The other contenders compute all of it:

|  | patches that cannot change the metric | layers x positions computed, of one full pass per cell |
| --- | ---: | ---: |
| resid | 64% | 4.3% |
| z | 0% | 20.8% |
| mlp | 64% | 4.8% |

Versions, time to wrap the loaded model (once per model, not part of the sweep times above; for conewise this includes
`m.verify()`), and the most memory a sweep needed on top of the loaded model:

|  | versions | set-up | memory |
| --- | --- | --- | --- |
| `hf-hooks` | torch 2.16.0+cpu, transformers 5.23.0 | 0.0 s | 16 MB |
| `hf-hooks-batched` | torch 2.16.0+cpu, transformers 5.23.0 | 0.0 s | 92 MB |
| `transformer_lens` | torch 2.16.0+cpu, transformer-lens 4.5.0, transformers 5.23.0 | 1.7 s | 122 MB |
| `nnsight` | torch 2.16.0+cpu, nnsight 0.8.4, transformers 5.23.0 | 0.2 s | 186 MB |
| `pyvene` | torch 2.16.0+cpu, pyvene 0.1.8, transformers 5.23.0 | 2.1 s | 109 MB |
| `conewise` | torch 2.16.0+cpu, transformers 5.23.0, conewise 0.1.0 (git b5972d6) | 0.7 s | 157 MB |

Variants that were tried, in short runs on the first sweep. The fastest one of each contender was used:

|  | variant | ms per cell | used |
| --- | --- | --- | --- |
| `hf-hooks` | one forward pass per cell | 149 | yes |
| `hf-hooks-batched` | 4 cells per forward pass | 120 |  |
| `hf-hooks-batched` | 8 cells per forward pass | 107 | yes |
| `hf-hooks-batched` | 16 cells per forward pass | 129 |  |
| `transformer_lens` | patching.get_act_patch_* | 209 |  |
| `transformer_lens` | run_with_hooks, 4 cells per forward pass | 133 |  |
| `transformer_lens` | run_with_hooks, 8 cells per forward pass | 126 | yes |
| `transformer_lens` | run_with_hooks, 16 cells per forward pass | 151 |  |
| `nnsight` | one trace per cell | 156 |  |
| `nnsight` | 4 invokes per trace | 126 |  |
| `nnsight` | 8 invokes per trace | 117 |  |
| `nnsight` | 16 invokes per trace | 115 | yes |
| `pyvene` | interchange, source run for every cell | 355 |  |
| `pyvene` | recorded source, one cell per forward pass | 174 |  |
| `pyvene` | recorded source, 4 cells per forward pass | 136 |  |
| `pyvene` | recorded source, 8 cells per forward pass | 125 | yes |
| `pyvene` | recorded source, 16 cells per forward pass | 142 |  |

## Qwen/Qwen2.5-0.5B, 15 tokens per prompt

Seconds per sweep: median (min to max) over the rounds. `~` marks an extrapolated time: only the share of the
grid given in brackets was run.

|  | resid (24 x 15) | z (24 x 14) | mlp (24 x 15) |
| --- | ---: | ---: | ---: |
| `hf-hooks` | ~274 (258 to 275) [4%] | ~257 (250 to 275) [4%] | ~236 (218 to 272) [4%] |
| `hf-hooks-batched` | ~221 (189 to 221) [4%] | ~218 (153 to 240) [4%] | ~172 (163 to 243) [4%] |
| `transformer_lens` | ~209 (196 to 212) [4%] | ~207 (192 to 224) [4%] | ~195 (166 to 202) [4%] |
| `nnsight` | ~231 (207 to 237) [4%] | ~222 (168 to 228) [4%] | ~195 (186 to 257) [4%] |
| `pyvene` | ~247 (193 to 304) [4%] | ~183 (180 to 200) [4%] | ~240 (170 to 296) [4%] |
| `conewise` | 13.3 (12.0 to 18.2) | 43.1 (42.5 to 44.4) | 10.8 (9.77 to 10.9) |

How many times faster conewise is, compared within each round: median (min to max). Below 1x it is slower.

|  | resid (24 x 15) | z (24 x 14) | mlp (24 x 15) |
| --- | ---: | ---: | ---: |
| `hf-hooks` | ~20.6x (15.1 to 21.4) | ~6.0x (5.6 to 6.5) | ~24.2x (20.0 to 25.3) |
| `hf-hooks-batched` | ~15.7x (12.1 to 16.6) | ~4.9x (3.5 to 5.6) | ~15.7x (15.1 to 24.9) |
| `transformer_lens` | ~15.9x (11.5 to 16.3) | ~4.9x (4.5 to 5.0) | ~18.1x (17.0 to 18.5) |
| `nnsight` | ~17.3x (11.4 to 19.7) | ~5.0x (3.9 to 5.3) | ~20.0x (17.1 to 23.8) |
| `pyvene` | ~20.6x (10.6 to 22.8) | ~4.2x (4.1 to 4.6) | ~24.6x (15.8 to 27.1) |

Largest absolute difference from `hf-hooks` in the logit difference, over the cells that both ran:

|  | resid (24 x 15) | z (24 x 14) | mlp (24 x 15) |
| --- | ---: | ---: | ---: |
| `hf-hooks-batched` | 3e-05 (15 cells) | 4e-05 (14 cells) | 3e-05 (15 cells) |
| `transformer_lens` | 4e-05 (15 cells) | 3e-05 (14 cells) | 3e-05 (15 cells) |
| `nnsight` | 2e-05 (15 cells) | 3e-05 (14 cells) | 2e-05 (15 cells) |
| `pyvene` | 2e-05 (15 cells) | 3e-05 (14 cells) | 2e-05 (15 cells) |
| `conewise` | 2e-05 (15 cells) | 2e-05 (14 cells) | 1e-05 (15 cells) |

What conewise leaves out on these prompts (counted, not timed). The other contenders compute all of it:

|  | patches that cannot change the metric | layers x positions computed, of one full pass per cell |
| --- | ---: | ---: |
| resid | 63% | 4.4% |
| z | 0% | 20.0% |
| mlp | 63% | 4.6% |

Versions, time to wrap the loaded model (once per model, not part of the sweep times above; for conewise this includes
`m.verify()`), and the most memory a sweep needed on top of the loaded model:

|  | versions | set-up | memory |
| --- | --- | --- | --- |
| `hf-hooks` | torch 2.16.0+cpu, transformers 5.23.0 | 0.0 s | 25 MB |
| `hf-hooks-batched` | torch 2.16.0+cpu, transformers 5.23.0 | 0.0 s | 218 MB |
| `transformer_lens` | torch 2.16.0+cpu, transformer-lens 4.5.0, transformers 5.23.0 | 1.4 s | 194 MB |
| `nnsight` | torch 2.16.0+cpu, nnsight 0.8.4, transformers 5.23.0 | 0.2 s | 60 MB |
| `pyvene` | torch 2.16.0+cpu, pyvene 0.1.8, transformers 5.23.0 | 1.5 s | 86 MB |
| `conewise` | torch 2.16.0+cpu, transformers 5.23.0, conewise 0.1.0 (git b5972d6 with local changes) | 3.0 s | 151 MB |

Variants that were tried, in short runs on the first sweep. The fastest one of each contender was used:

|  | variant | ms per cell | used |
| --- | --- | --- | --- |
| `hf-hooks` | one forward pass per cell | 759 | yes |
| `hf-hooks-batched` | 4 cells per forward pass | 608 |  |
| `hf-hooks-batched` | 8 cells per forward pass | 593 |  |
| `hf-hooks-batched` | 16 cells per forward pass | 529 | yes |
| `transformer_lens` | patching.get_act_patch_* | 851 |  |
| `transformer_lens` | run_with_hooks, 4 cells per forward pass | 571 |  |
| `transformer_lens` | run_with_hooks, 8 cells per forward pass | 593 |  |
| `transformer_lens` | run_with_hooks, 16 cells per forward pass | 527 | yes |
| `nnsight` | one trace per cell | 643 |  |
| `nnsight` | 4 invokes per trace | 478 | yes |
| `nnsight` | 8 invokes per trace | 484 |  |
| `nnsight` | 16 invokes per trace | 551 |  |
| `pyvene` | interchange, source run for every cell | 1498 |  |
| `pyvene` | recorded source, one cell per forward pass | 762 |  |
| `pyvene` | recorded source, 4 cells per forward pass | 497 | yes |
| `pyvene` | recorded source, 8 cells per forward pass | 514 |  |
| `pyvene` | recorded source, 16 cells per forward pass | 550 |  |


# Early changes

Intel(R) Xeon(R) Processor @ 2.10GHz, 2 of 2 cores, float32.
8 prompts per sweep, 3 timed rounds after a warm-up.

## openai-community/gpt2, 15 tokens per prompt

Seconds per sweep: median (min to max) over the rounds. `~` marks an extrapolated time: only the share of the
grid given in brackets was run.

|  | resid (12 x 15) | z (12 x 12) | mlp (12 x 15) |
| --- | ---: | ---: | ---: |
| `hf-hooks` | ~38.8 (37.4 to 44.6) [25%] | ~29.3 (24.7 to 30.5) [25%] | ~26.5 (26.3 to 28.5) [25%] |
| `hf-hooks-batched` | ~32.1 (31.7 to 34.9) [33%] | ~23.4 (17.5 to 23.7) [42%] | ~21.4 (19.8 to 22.8) [33%] |
| `transformer_lens` | ~32.3 (31.8 to 36.0) [33%] | ~20.4 (20.3 to 25.1) [42%] | ~24.4 (21.8 to 26.2) [25%] |
| `nnsight` | ~30.0 (28.4 to 30.5) [33%] | ~19.6 (16.8 to 25.4) [50%] | ~21.6 (19.5 to 23.4) [42%] |
| `pyvene` | ~28.1 (25.8 to 28.5) [25%] | ~18.2 (17.5 to 18.8) [33%] | ~19.8 (18.8 to 23.5) [33%] |
| `conewise` | 6.85 (6.56 to 8.37) | 10.2 (9.54 to 10.5) | 6.60 (5.45 to 7.24) |

How many times faster conewise is, compared within each round: median (min to max). Below 1x it is slower.

|  | resid (12 x 15) | z (12 x 12) | mlp (12 x 15) |
| --- | ---: | ---: | ---: |
| `hf-hooks` | ~5.7x (5.3 to 5.7) | ~2.8x (2.4 to 3.2) | ~4.3x (3.6 to 4.9) |
| `hf-hooks-batched` | ~4.7x (3.8 to 5.3) | ~2.2x (1.7 to 2.5) | ~3.0x (3.0 to 4.2) |
| `transformer_lens` | ~4.8x (3.9 to 5.3) | ~2.1x (2.0 to 2.4) | ~3.6x (3.3 to 4.5) |
| `nnsight` | ~4.5x (3.4 to 4.6) | ~1.9x (1.8 to 2.5) | ~3.3x (3.2 to 3.6) |
| `pyvene` | ~3.8x (3.4 to 4.3) | ~1.8x (1.7 to 1.8) | ~2.9x (2.7 to 4.3) |

Largest absolute difference from `hf-hooks` in the logit difference, over the cells that both ran:

|  | resid (12 x 15) | z (12 x 12) | mlp (12 x 15) |
| --- | ---: | ---: | ---: |
| `hf-hooks-batched` | 1e-04 (45 cells) | 8e-05 (36 cells) | 8e-05 (45 cells) |
| `transformer_lens` | 1e-04 (45 cells) | 1e-04 (36 cells) | 1e-04 (45 cells) |
| `nnsight` | 1e-04 (45 cells) | 8e-05 (36 cells) | 8e-05 (45 cells) |
| `pyvene` | 1e-04 (45 cells) | 8e-05 (36 cells) | 8e-05 (45 cells) |
| `conewise` | 2e-05 (45 cells) | 4e-05 (36 cells) | 2e-05 (45 cells) |

What conewise leaves out on these prompts (counted, not timed). The other contenders compute all of it:

|  | patches that cannot change the metric | layers x positions computed, of one full pass per cell |
| --- | ---: | ---: |
| resid | 14% | 21.8% |
| z | 0% | 49.7% |
| mlp | 15% | 24.1% |

Versions, time to wrap the loaded model (once per model, not part of the sweep times above; for conewise this includes
`m.verify()`), and the most memory a sweep needed on top of the loaded model:

|  | versions | set-up | memory |
| --- | --- | --- | --- |
| `hf-hooks` | torch 2.16.0+cpu, transformers 5.23.0 | 0.0 s | 16 MB |
| `hf-hooks-batched` | torch 2.16.0+cpu, transformers 5.23.0 | 0.0 s | 92 MB |
| `transformer_lens` | torch 2.16.0+cpu, transformer-lens 4.5.0, transformers 5.23.0 | 1.7 s | 71 MB |
| `nnsight` | torch 2.16.0+cpu, nnsight 0.8.4, transformers 5.23.0 | 0.2 s | 97 MB |
| `pyvene` | torch 2.16.0+cpu, pyvene 0.1.8, transformers 5.23.0 | 1.3 s | 186 MB |
| `conewise` | torch 2.16.0+cpu, transformers 5.23.0, conewise 0.1.0 (git b5972d6 with local changes) | 1.1 s | 157 MB |

Variants that were tried, in short runs on the first sweep. The fastest one of each contender was used:

|  | variant | ms per cell | used |
| --- | --- | --- | --- |
| `hf-hooks` | one forward pass per cell | 151 | yes |
| `hf-hooks-batched` | 4 cells per forward pass | 126 |  |
| `hf-hooks-batched` | 8 cells per forward pass | 121 | yes |
| `hf-hooks-batched` | 16 cells per forward pass | 149 |  |
| `transformer_lens` | patching.get_act_patch_* | 214 |  |
| `transformer_lens` | run_with_hooks, 4 cells per forward pass | 132 | yes |
| `transformer_lens` | run_with_hooks, 8 cells per forward pass | 157 |  |
| `transformer_lens` | run_with_hooks, 16 cells per forward pass | 142 |  |
| `nnsight` | one trace per cell | 167 |  |
| `nnsight` | 4 invokes per trace | 123 |  |
| `nnsight` | 8 invokes per trace | 113 | yes |
| `nnsight` | 16 invokes per trace | 116 |  |
| `pyvene` | interchange, source run for every cell | 407 |  |
| `pyvene` | recorded source, one cell per forward pass | 202 |  |
| `pyvene` | recorded source, 4 cells per forward pass | 163 |  |
| `pyvene` | recorded source, 8 cells per forward pass | 116 |  |
| `pyvene` | recorded source, 16 cells per forward pass | 116 | yes |

# On a GPU

NVIDIA L4, float32.
8 prompts per sweep, 5 timed rounds after a warm-up.

## openai-community/gpt2, 15 tokens per prompt

Seconds per sweep: median (min to max) over the rounds. `~` marks an extrapolated time: only the share of the
grid given in brackets was run.

|  | resid (12 x 15) | z (12 x 12) | mlp (12 x 15) | z_pos (12 x 12 x 15) |
| --- | ---: | ---: | ---: | ---: |
| `hf-hooks` | 1.50 (1.48 to 1.50) | 1.19 (1.17 to 1.21) | 1.49 (1.47 to 1.51) | 17.7 (17.6 to 17.8) |
| `hf-hooks-batched` | 0.575 (0.574 to 0.581) | 0.458 (0.457 to 0.461) | 0.577 (0.572 to 0.580) | 6.95 (6.93 to 6.96) |
| `transformer_lens` | 0.625 (0.622 to 0.630) | 0.497 (0.495 to 0.499) | 0.627 (0.623 to 0.629) | 7.29 (7.27 to 7.29) |
| `nnsight` | 0.591 (0.589 to 0.593) | 0.472 (0.468 to 0.473) | 0.590 (0.589 to 0.591) | 7.05 (7.03 to 7.05) |
| `pyvene` | 0.600 (0.597 to 0.606) | 0.495 (0.495 to 0.505) | 0.600 (0.597 to 0.605) | 7.24 (7.22 to 7.26) |
| `conewise` | 0.091 (0.091 to 0.094) | 0.165 (0.163 to 0.166) | 0.101 (0.100 to 0.104) | 0.627 (0.625 to 0.627) |

How many times faster conewise is, compared within each round: median (min to max). Below 1x it is slower.

|  | resid (12 x 15) | z (12 x 12) | mlp (12 x 15) | z_pos (12 x 12 x 15) |
| --- | ---: | ---: | ---: | ---: |
| `hf-hooks` | 16.3x (16.0 to 16.5) | 7.2x (7.1 to 7.4) | 14.6x (14.6 to 14.8) | 28.2x (28.1 to 28.5) |
| `hf-hooks-batched` | 6.3x (6.2 to 6.3) | 2.8x (2.7 to 2.8) | 5.7x (5.5 to 5.8) | 11.1x (11.1 to 11.1) |
| `transformer_lens` | 6.9x (6.7 to 6.9) | 3.0x (3.0 to 3.0) | 6.2x (6.0 to 6.3) | 11.6x (11.6 to 11.7) |
| `nnsight` | 6.5x (6.3 to 6.5) | 2.9x (2.8 to 2.9) | 5.8x (5.7 to 5.9) | 11.2x (11.2 to 11.3) |
| `pyvene` | 6.6x (6.5 to 6.6) | 3.0x (3.0 to 3.1) | 5.9x (5.8 to 6.1) | 11.6x (11.5 to 11.6) |

Largest absolute difference from `hf-hooks` in the logit difference, over the cells that both ran:

|  | resid (12 x 15) | z (12 x 12) | mlp (12 x 15) | z_pos (12 x 12 x 15) |
| --- | ---: | ---: | ---: | ---: |
| `hf-hooks-batched` | 2e-04 (180 cells) | 2e-04 (144 cells) | 2e-04 (180 cells) | 2e-04 (2160 cells) |
| `transformer_lens` | 2e-04 (180 cells) | 2e-04 (144 cells) | 2e-04 (180 cells) | 2e-04 (2160 cells) |
| `nnsight` | 2e-04 (180 cells) | 2e-04 (144 cells) | 2e-04 (180 cells) | 2e-04 (2160 cells) |
| `pyvene` | 2e-04 (180 cells) | 2e-04 (144 cells) | 2e-04 (180 cells) | 2e-04 (2160 cells) |
| `conewise` | 7e-05 (180 cells) | 7e-05 (144 cells) | 7e-05 (180 cells) | 8e-05 (2160 cells) |

What conewise leaves out on these prompts (counted, not timed). The other contenders compute all of it:

|  | patches that cannot change the metric | layers x positions computed, of one full pass per cell |
| --- | ---: | ---: |
| resid | 64% | 8.5% |
| z | 0% | 25.3% |
| mlp | 64% | 9.6% |
| z_pos | 64% | 5.8% |

Versions, time to wrap the loaded model (once per model, not part of the sweep times above; for conewise this includes
`m.verify()`), and the most memory a sweep needed on top of the loaded model:

|  | versions | set-up | memory |
| --- | --- | --- | --- |
| `hf-hooks` | torch 2.14.1+cu130, transformers 5.23.0 | 0.0 s | 15 MB |
| `hf-hooks-batched` | torch 2.14.1+cu130, transformers 5.23.0 | 0.0 s | 122 MB |
| `transformer_lens` | torch 2.14.1+cu130, transformer-lens 4.5.0, transformers 5.23.0 | 2.2 s | 149 MB |
| `nnsight` | torch 2.14.1+cu130, nnsight 0.8.4, transformers 5.23.0 | 0.7 s | 123 MB |
| `pyvene` | torch 2.14.1+cu130, pyvene 0.1.8, transformers 5.23.0 | 1.6 s | 147 MB |
| `conewise` | torch 2.14.1+cu130, transformers 5.23.0, conewise 0.2.0 (git ?) | 0.5 s | 832 MB |

Variants that were tried, in short runs on the first sweep. The fastest one of each contender was used:

|  | variant | ms per cell | used |
| --- | --- | --- | --- |
| `hf-hooks` | one forward pass per cell | 5.91 | yes |
| `hf-hooks-batched` | 16 cells per forward pass | 2.19 | yes |
| `hf-hooks-batched` | 64 cells per forward pass | 2.35 |  |
| `hf-hooks-batched` | 256 cells per forward pass | 2.32 |  |
| `transformer_lens` | patching.get_act_patch_* | 15.72 |  |
| `transformer_lens` | run_with_hooks, 16 cells per forward pass | 2.35 | yes |
| `transformer_lens` | run_with_hooks, 64 cells per forward pass | 2.55 |  |
| `transformer_lens` | run_with_hooks, 256 cells per forward pass | 2.67 |  |
| `nnsight` | one trace per cell | 7.29 |  |
| `nnsight` | 16 invokes per trace | 2.27 | yes |
| `nnsight` | 64 invokes per trace | 2.45 |  |
| `nnsight` | 256 invokes per trace | 2.52 |  |
| `pyvene` | interchange, source run for every cell | 12.61 |  |
| `pyvene` | recorded source, one cell per forward pass | 6.74 |  |
| `pyvene` | recorded source, 16 cells per forward pass | 2.29 | yes |
| `pyvene` | recorded source, 64 cells per forward pass | 2.29 |  |
| `pyvene` | recorded source, 256 cells per forward pass | 2.30 |  |

## Qwen/Qwen2.5-0.5B, 15 tokens per prompt

Seconds per sweep: median (min to max) over the rounds. `~` marks an extrapolated time: only the share of the
grid given in brackets was run.

|  | resid (24 x 15) | z (24 x 14) | mlp (24 x 15) | z_pos (24 x 14 x 15) |
| --- | ---: | ---: | ---: | ---: |
| `hf-hooks` | 9.15 (9.03 to 9.22) | 8.53 (8.44 to 8.65) | 9.13 (9.05 to 9.16) | ~127 (127 to 128) [15%] |
| `hf-hooks-batched` | 4.13 (4.12 to 4.14) | 3.84 (3.84 to 3.92) | 4.13 (4.13 to 4.20) | ~58.5 (57.4 to 58.8) [35%] |
| `transformer_lens` | 4.18 (4.11 to 4.21) | 3.84 (3.84 to 3.92) | 4.15 (4.13 to 4.21) | ~58.5 (57.2 to 58.7) [35%] |
| `nnsight` | 4.20 (4.15 to 4.21) | 3.91 (3.84 to 3.94) | 4.20 (4.15 to 4.21) | ~58.6 (58.6 to 58.8) [34%] |
| `pyvene` | 4.50 (4.48 to 4.54) | 4.27 (4.19 to 4.28) | 4.53 (4.49 to 4.55) | ~61.9 (61.5 to 62.2) [32%] |
| `conewise` | 0.461 (0.459 to 0.465) | 1.16 (1.16 to 1.17) | 0.490 (0.489 to 0.490) | 3.85 (3.84 to 3.87) |

How many times faster conewise is, compared within each round: median (min to max). Below 1x it is slower.

|  | resid (24 x 15) | z (24 x 14) | mlp (24 x 15) | z_pos (24 x 14 x 15) |
| --- | ---: | ---: | ---: | ---: |
| `hf-hooks` | 19.9x (19.5 to 20.0) | 7.3x (7.3 to 7.5) | 18.6x (18.5 to 18.8) | ~33.0x (32.9 to 33.3) |
| `hf-hooks-batched` | 9.0x (8.9 to 9.0) | 3.3x (3.3 to 3.4) | 8.4x (8.4 to 8.6) | ~15.1x (14.9 to 15.3) |
| `transformer_lens` | 9.0x (8.9 to 9.1) | 3.3x (3.3 to 3.4) | 8.5x (8.4 to 8.6) | ~15.1x (14.9 to 15.3) |
| `nnsight` | 9.1x (9.0 to 9.2) | 3.4x (3.3 to 3.4) | 8.6x (8.5 to 8.6) | ~15.2x (15.2 to 15.3) |
| `pyvene` | 9.8x (9.7 to 9.8) | 3.7x (3.6 to 3.7) | 9.2x (9.2 to 9.3) | ~16.1x (16.0 to 16.2) |

Largest absolute difference from `hf-hooks` in the logit difference, over the cells that both ran:

|  | resid (24 x 15) | z (24 x 14) | mlp (24 x 15) | z_pos (24 x 14 x 15) |
| --- | ---: | ---: | ---: | ---: |
| `hf-hooks-batched` | 7e-05 (360 cells) | 9e-05 (336 cells) | 8e-05 (360 cells) | 8e-05 (780 cells) |
| `transformer_lens` | 6e-05 (360 cells) | 8e-05 (336 cells) | 7e-05 (360 cells) | 6e-05 (780 cells) |
| `nnsight` | 7e-05 (360 cells) | 9e-05 (336 cells) | 8e-05 (360 cells) | 8e-05 (780 cells) |
| `pyvene` | 6e-05 (360 cells) | 7e-05 (336 cells) | 7e-05 (360 cells) | 8e-05 (780 cells) |
| `conewise` | 3e-05 (360 cells) | 4e-05 (336 cells) | 3e-05 (360 cells) | 4e-05 (780 cells) |

What conewise leaves out on these prompts (counted, not timed). The other contenders compute all of it:

|  | patches that cannot change the metric | layers x positions computed, of one full pass per cell |
| --- | ---: | ---: |
| resid | 63% | 8.7% |
| z | 0% | 24.3% |
| mlp | 63% | 9.3% |
| z_pos | 63% | 5.2% |

Versions, time to wrap the loaded model (once per model, not part of the sweep times above; for conewise this includes
`m.verify()`), and the most memory a sweep needed on top of the loaded model:

|  | versions | set-up | memory |
| --- | --- | --- | --- |
| `hf-hooks` | torch 2.14.1+cu130, transformers 5.23.0 | 0.0 s | 19 MB |
| `hf-hooks-batched` | torch 2.14.1+cu130, transformers 5.23.0 | 0.0 s | 144 MB |
| `transformer_lens` | torch 2.14.1+cu130, transformer-lens 4.5.0, transformers 5.23.0 | 1.2 s | 220 MB |
| `nnsight` | torch 2.14.1+cu130, nnsight 0.8.4, transformers 5.23.0 | 0.5 s | 145 MB |
| `pyvene` | torch 2.14.1+cu130, pyvene 0.1.8, transformers 5.23.0 | 1.7 s | 1037 MB |
| `conewise` | torch 2.14.1+cu130, transformers 5.23.0, conewise 0.2.0 (git ?) | 0.7 s | 1679 MB |

Variants that were tried, in short runs on the first sweep. The fastest one of each contender was used:

|  | variant | ms per cell | used |
| --- | --- | --- | --- |
| `hf-hooks` | one forward pass per cell | 25 | yes |
| `hf-hooks-batched` | 16 cells per forward pass | 11.44 | yes |
| `hf-hooks-batched` | 64 cells per forward pass | 12.68 |  |
| `hf-hooks-batched` | 256 cells per forward pass | 12.18 |  |
| `transformer_lens` | patching.get_act_patch_* | 44 |  |
| `transformer_lens` | run_with_hooks, 16 cells per forward pass | 11.38 | yes |
| `transformer_lens` | run_with_hooks, 64 cells per forward pass | 12.64 |  |
| `transformer_lens` | run_with_hooks, 256 cells per forward pass | 12.19 |  |
| `nnsight` | one trace per cell | 31 |  |
| `nnsight` | 16 invokes per trace | 11.49 | yes |
| `nnsight` | 64 invokes per trace | 12.54 |  |
| `nnsight` | 256 invokes per trace | 12.41 |  |
| `pyvene` | interchange, source run for every cell | 52 |  |
| `pyvene` | recorded source, one cell per forward pass | 28 |  |
| `pyvene` | recorded source, 16 cells per forward pass | 12.37 |  |
| `pyvene` | recorded source, 64 cells per forward pass | 12.55 |  |
| `pyvene` | recorded source, 256 cells per forward pass | 12.37 | yes |

NVIDIA L4, bfloat16.
8 prompts per sweep, 3 timed rounds after a warm-up.

## NousResearch/Meta-Llama-3.1-8B, 15 tokens per prompt

Seconds per sweep: median (min to max) over the rounds. `~` marks an extrapolated time: only the share of the
grid given in brackets was run.

|  | resid (32 x 15) | z (32 x 32) | mlp (32 x 15) |
| --- | ---: | ---: | ---: |
| `hf-hooks` | ~38.6 (38.5 to 38.7) [50%] | ~82.1 (82.0 to 82.2) [22%] | ~38.3 (38.3 to 38.4) [50%] |
| `hf-hooks-batched` | 17.9 (17.6 to 18.1) | ~37.9 (37.9 to 38.0) [50%] | 17.7 (17.5 to 17.8) |
| `transformer_lens` | 18.2 (18.1 to 18.4) | ~39.1 (39.0 to 40.0) [50%] | 18.3 (18.3 to 18.4) |
| `nnsight` | 17.8 (17.7 to 18.2) | ~38.1 (38.0 to 38.2) [50%] | 17.6 (17.5 to 17.7) |
| `pyvene` | 18.4 (18.4 to 18.4) | ~38.5 (38.3 to 38.6) [50%] | 18.5 (18.5 to 18.6) |
| `conewise` | 1.28 (1.28 to 1.28) | 8.73 (8.68 to 8.76) | 1.31 (1.31 to 1.32) |

How many times faster conewise is, compared within each round: median (min to max). Below 1x it is slower.

|  | resid (32 x 15) | z (32 x 32) | mlp (32 x 15) |
| --- | ---: | ---: | ---: |
| `hf-hooks` | ~30.1x (30.1 to 30.2) | ~9.4x (9.4 to 9.4) | ~29.1x (29.1 to 29.2) |
| `hf-hooks-batched` | 14.0x (13.8 to 14.1) | ~4.3x (4.3 to 4.4) | 13.4x (13.3 to 13.5) |
| `transformer_lens` | 14.2x (14.2 to 14.4) | ~4.5x (4.5 to 4.6) | 13.9x (13.8 to 14.0) |
| `nnsight` | 13.9x (13.8 to 14.2) | ~4.4x (4.3 to 4.4) | 13.3x (13.3 to 13.5) |
| `pyvene` | 14.4x (14.3 to 14.4) | ~4.4x (4.4 to 4.4) | 14.1x (14.0 to 14.2) |

Largest absolute difference from `hf-hooks` in the logit difference, over the cells that both ran:

|  | resid (32 x 15) | z (32 x 32) | mlp (32 x 15) |
| --- | ---: | ---: | ---: |
| `hf-hooks-batched` | 2e-01 (240 cells) | 2e-01 (224 cells) | 2e-01 (240 cells) |
| `transformer_lens` | 2e-01 (240 cells) | 2e-01 (224 cells) | 3e-01 (240 cells) |
| `nnsight` | 2e-01 (240 cells) | 2e-01 (224 cells) | n/a |
| `pyvene` | 2e-01 (240 cells) | 2e-01 (224 cells) | 2e-01 (240 cells) |
| `conewise` | 2e-01 (240 cells) | 2e-01 (224 cells) | 2e-01 (240 cells) |

What conewise leaves out on these prompts (counted, not timed). The other contenders compute all of it:

|  | patches that cannot change the metric | layers x positions computed, of one full pass per cell |
| --- | ---: | ---: |
| resid | 63% | 5.3% |
| z | 0% | 19.8% |
| mlp | 63% | 5.5% |

Versions, time to wrap the loaded model (once per model, not part of the sweep times above; for conewise this includes
`m.verify()`), and the most memory a sweep needed on top of the loaded model:

|  | versions | set-up | memory |
| --- | --- | --- | --- |
| `hf-hooks` | torch 2.14.1+cu130, transformers 5.23.0 | 0.0 s | 46 MB |
| `hf-hooks-batched` | torch 2.14.1+cu130, transformers 5.23.0 | 0.0 s | 250 MB |
| `transformer_lens` | torch 2.14.1+cu130, transformer-lens 4.5.0, transformers 5.23.0 | 3.0 s | 282 MB |
| `nnsight` | torch 2.14.1+cu130, nnsight 0.8.4, transformers 5.23.0 | 0.8 s | 250 MB |
| `pyvene` | torch 2.14.1+cu130, pyvene 0.1.8, transformers 5.23.0 | 1.7 s | 282 MB |
| `conewise` | torch 2.14.1+cu130, transformers 5.23.0, conewise 0.2.0 (git ?) | 1.9 s | 2588 MB |

Variants that were tried, in short runs on the first sweep. The fastest one of each contender was used:

|  | variant | ms per cell | used |
| --- | --- | --- | --- |
| `hf-hooks` | one forward pass per cell | 80 | yes |
| `hf-hooks-batched` | 4 cells per forward pass | 45 |  |
| `hf-hooks-batched` | 16 cells per forward pass | 37 | yes |
| `hf-hooks-batched` | 64 cells per forward pass | 38 |  |
| `transformer_lens` | patching.get_act_patch_* | 82 |  |
| `transformer_lens` | run_with_hooks, 4 cells per forward pass | 46 |  |
| `transformer_lens` | run_with_hooks, 16 cells per forward pass | 38 | yes |
| `transformer_lens` | run_with_hooks, 64 cells per forward pass | 39 |  |
| `nnsight` | one trace per cell | 81 |  |
| `nnsight` | 4 invokes per trace | 45 |  |
| `nnsight` | 16 invokes per trace | 37 | yes |
| `nnsight` | 64 invokes per trace | 38 |  |
| `pyvene` | interchange, source run for every cell | 162 |  |
| `pyvene` | recorded source, one cell per forward pass | 82 |  |
| `pyvene` | recorded source, 4 cells per forward pass | 47 |  |
| `pyvene` | recorded source, 16 cells per forward pass | 39 | yes |
| `pyvene` | recorded source, 64 cells per forward pass | 40 |  |
