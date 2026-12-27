# Changelog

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
