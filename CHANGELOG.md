# Changelog

## Not released yet

- [GPT-2 looks at gender when it guesses who gets the drink](docs/who-gets-the-drink.md): a finding, with scripts to check it in
  GPT-2 and eleven other models.
- The front page says how much of the speed you could get by hand in other libraries.

## 0.3.1

- conewise is on PyPI: `pip install conewise`.
- The page of a shared circuit says how to install conewise. The rest is the same as in 0.3.0.

## 0.3.0

- Circuits can be kept, shared and opened: `circuit.save`, `circuit.push_to_hub` and `Circuit.load` with the Hugging Face Hub.
  `m.measure(circuit, pair)` tests a circuit on other prompts, and `m.circuit_from(edges)` makes one from a list of connections.
- Circuits draw themselves: in a notebook, or with `circuit.to_svg()`.
- `m.pair(..., kind=...)` says which kind each prompt is, for example its sentence. Circuit searches then fit every kind.
- `benchmarks/exactness.py` compares every function with full runs of your model. Tried on an NVIDIA T4 with GPT-2 and Qwen3 0.6B.
- Notebooks that open in Colab and Kaggle: first steps, capitals in Qwen3 on a free GPU, and an open challenge.
- Sandbox: if the set-up code had put large tensors into shared memory, a run could be stopped for using too much memory without
  having used it. Fixed.
- A [guide](docs/guide.md), and a shorter README with pictures.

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
