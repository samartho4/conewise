# Changelog

## 0.2.0

- Circuit searches on GPUs, tried with Gemma 2 2B and Llama 3.1 8B. Layers read in groups, the reverse pass computes its
  inputs again instead of keeping them, float16 no longer overflows, and two GPUs can share a model.
- `benchmarks/mib/large.py` has the searches for the two large models. There are now circuits for all twelve pairs of the
  Mechanistic Interpretability Benchmark.
- `m.circuit(pair, device="cuda")` searches on a GPU while the model stays in main memory. `conewise bench` takes
  `--device cuda`, also with two GPUs, and `--fast` means half precision there.
- The speed benchmark can run on a GPU, and has results for GPT-2, Qwen2.5-0.5B and Llama 3.1 8B on one.
- A tour of the library as a notebook.

## 0.1.0

First version.

- Replay engine: activation patching, ablation and steering sweeps that recompute only the causal cone.
- Attribution patching, and `screen`, which measures the strongest estimates exactly.
- Edge kernel with exact gradients for every edge, also per prompt, for GPT-2, Llama, Mistral, Qwen2, Qwen3, Gemma 2 and
  GPT-NeoX.
- Circuit search: `MatchSearch` for circuits that behave like the model, `CircuitSearch` for circuits that do a task as
  strongly as possible. Reads and writes the files of the Mechanistic Interpretability Benchmark.
- MCP server, warm sandbox, and single-file experiments (`.cone`).
- Command line: `patch`, `ablate`, `serve`, `box`, `pack`, `show`, `run`, `verify`, `bench`, `doctor`.
