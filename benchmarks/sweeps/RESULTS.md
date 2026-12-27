# Results, 27 December 2026

Two CPU cores, no GPU, nothing else running. Both sets of prompts are from the IOI task, and differ in where the clean
and the corrupt prompt are different. That decides how much conewise can skip:

- **One late change:** only one name near the end of the prompt is different. This is close to the best case.
- **Early changes:** all names are different, starting with the first ones.

The second set was run for GPT-2 only. Both runs used `--rounds 3 --budget 10`, which is less than the defaults.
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

