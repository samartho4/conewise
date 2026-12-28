# Activation-patching sweeps: conewise next to other libraries

[RESULTS.md](RESULTS.md) has the latest numbers.

This benchmark runs the same activation-patching sweeps in several libraries, times them, and checks that they
all return the same numbers. It was written by the authors of conewise, so the setup below explains each choice
that could favour one side. If you maintain one of the other libraries and know a faster way to do these sweeps
with its public API, change its file in `contenders/`. The harness times every variant and keeps the fastest.

## What is measured

Each sweep runs a batch of corrupt prompts, replaces one activation by its value on the clean prompts, and
records the logit difference between the two candidate names at the last position. One such replacement is a
*cell*, and a sweep covers a whole grid of them:

| name | what is patched | grid |
| --- | --- | --- |
| `resid` | the residual stream entering a layer, at one position | layer x position |
| `z` | the output of one attention head (the input of the attention output projection), at all positions | layer x head |
| `mlp` | the output of one MLP, at one position | layer x position |
| `z_pos` | the output of one attention head, at one position | layer x head x position |

Models: GPT-2 small and Qwen2.5-0.5B in float32, and Llama 3.1 8B in bfloat16 on a GPU. Prompts: the test split of
[mib-bench/ioi](https://huggingface.co/datasets/mib-bench/ioi), each paired with its
`s2_io_flip_counterfactual`. The 8 prompts of a sweep are the first ones that have the most common token length
(15 tokens for all three models), so that every library can batch them without padding.

## Running it

```bash
uv venv --python 3.12 bench-env && source bench-env/bin/activate
uv pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu   # CPU only
uv pip install -r benchmarks/sweeps/requirements.txt

python benchmarks/sweeps/run.py --smoke          # a minute or two, checks that everything works
python benchmarks/sweeps/run.py --models gpt2 qwen --workloads resid z mlp z_pos --prompts 8 --rounds 5 --out results.json
python benchmarks/sweeps/table.py results.json   # prints the tables again
```

conewise itself does not have to be installed. If it is missing, the version in this checkout is used.

Run it on an idle machine. The full run should take about two hours on two CPU cores (an estimate, not a
measurement). It needs about 5 GB of free memory and 2 GB of space for temporary files. With less memory the
weights have to be read from disk again and again and the times become useless; the run prints a warning when
that happens. Useful options:

* `--budget S`: seconds per contender, workload and round (default 30). A sweep that does not fit is cut short.
* `--counterfactual random_names_counterfactual`: other corrupt prompts. This matters, see the limitations.
* `--contenders`, `--models`, `--workloads`: run only a part. `--max-rows N` runs only `N` rows of every grid.
* `--batch-sizes 16 64 256`: other batch sizes to try, for example on a larger machine.
* `--interpreter pyvene=/path/to/python`: run one library in another environment.
* `--threads N`: the default is `OMP_NUM_THREADS` if it is set, otherwise all cores.
* `--device cuda`: run on a GPU, where 16, 64 and 256 cells per forward pass are tried. Install a torch that fits the GPU
  instead of the one for CPUs. Every contender keeps its own copy of the model on the GPU.
* `--one-at-a-time`: start a library only when the one before it is done. For models that fit into the GPU once. A slow spell
  of the machine can then hit one library and not the others, so look at the spread of the rounds.
* `--dtype bfloat16`: for models that are used in half precision. Values then differ by up to a few tenths between
  batch sizes, whatever the library, so the table on agreement says less.

## How the timing works

* Every contender runs in a process of its own and loads its library only there. All processes stay alive, and
  sleep while another one is being timed. They share one copy of the weights through memory-mapped files.
* A sweep includes everything a user would run for it: recording the activations of the clean prompts, all
  patched forward passes, and the metric. Loading the model and tokenising the prompts are not included. Work
  that is done once per model, such as wrapping it, is not included either but is shown in the results. For
  conewise that is `m.verify()`, which compares a few replays with full forward passes.
* First every variant of a contender is timed on a few cells of the first workload, twice and in turns, and the
  fastest is kept for that model. Then come a warm-up round that is thrown away and the timed rounds. In every
  round each contender runs each sweep once, one after the other, and the order moves on by one place per round.
  A slow spell of the machine therefore hits all of them and not only one.
* The tables show the median, minimum and maximum over the rounds. Speed-ups are computed within each round
  first, for the same reason.
* If a contender would need more than about the budget for a sweep, it runs some rows of the grid, spread evenly
  over the layers, and the time is scaled up. The one-off part, recording the activations, is not scaled. Such
  numbers are marked with `~` and the share that was run. conewise always runs the full grid.
* The results file has every single timing, the CPU time, the load of the machine, page faults that had to be
  served from disk (a sign of too little memory), versions, the CPU, thread count, prompts and token length.

Agreement is checked against `hf-hooks`: the largest absolute difference in the logit difference over all cells
that both ran. Up to 1e-3 is accepted. Differences up to about 1e-4 are normal in float32, because the libraries
use different attention code.

## The contenders

All of them get the same model loaded by transformers, the same token ids and the same number of threads, and run
without gradients. Wherever the library lets the user do so, only the last position is unembedded
(`logits_to_keep=1`) and no key-value cache is built. No contender uses private functions of its library.

* **`hf-hooks`**: the plain Hugging Face model with PyTorch hooks that edit activations in place. One forward
  pass per cell. It is the reference for the values.
* **`hf-hooks-batched`**: the same, but several cells share a forward pass: the prompts are repeated and each
  copy gets its own patch. Batches of 4, 8 and 16 cells are tried.
* **`transformer_lens`** (4.5.0): `TransformerBridge`, the recommended model class since version 3 and the only
  one since version 4, which removed `HookedTransformer`. It is used as loaded, without
  `enable_compatibility_mode()`, so weights are not folded or centred and activations equal those of the Hugging
  Face model. Two ways are tried: the built-in `patching.get_act_patch_*` functions, and a batched sweep written
  with `run_with_hooks`. The built-in functions run one cell at a time and always unembed every position, so the
  second was faster in all test runs. `start_at_layer` is not used because in version 4 the earlier layers still run.
* **`nnsight`** (0.8.4): the two patterns in its documentation on activation patching and ablation: one trace per
  cell, and one trace with one `tracer.invoke` per cell, which nnsight joins into a single forward pass.
* **`pyvene`** (0.1.8): one `IntervenableModel` per layer, as in its tutorials. Three ways are tried: base and
  source prompts for every cell, which is the documented interchange intervention and costs two forward passes
  per cell; source activations collected once and passed in as `source_representations`; and the latter with
  several cells of a layer per forward pass. pyvene reads the size of an attention head from `config.head_dim`,
  which Qwen2.5 does not define, so the contender sets that field.
* **`conewise`**: `m.patch(pair, site)`, one call per sweep.

Checked while writing this, on GPT-2: giving TransformerLens the loaded model is as fast as loading it by name,
and in nnsight one invoke over repeated prompts is as fast as many invokes, within the noise.

## What to keep in mind when reading the results

* **The default prompts suit conewise.** `s2_io_flip_counterfactual` changes one word, in the second half of the
  prompt (positions 8 to 11 of 0 to 14 for GPT-2). Patching an earlier position replaces an activation by the
  same activation. conewise notices and skips those cells, the others run them. Patches in the last layer that
  cannot reach the last position are skipped too. On GPT-2 that is 64% of the patches in `resid`, `mlp` and
  `z_pos` and none in `z`. With `--counterfactual random_names_counterfactual` the prompts differ from the first
  name on, and conewise has much less to skip. The table shows the share of the layer computations that it has
  to do, counted on GPT-2. Report both if you can.

  | | `resid` | `z` | `mlp` | `z_pos` |
  | --- | ---: | ---: | ---: | ---: |
  | `s2_io_flip_counterfactual` (default) | 4.3% | 20.8% | 4.8% | 4.8% |
  | `random_names_counterfactual` | 21.8% | 49.7% | 24.1% | 24.1% |

* **Reuse by hand is not covered.** In any of these libraries, and with plain hooks, you can leave out cells that
  cannot matter, and with plain PyTorch you can also start at the patched layer from saved activations. None of
  the libraries documents a sweep that does this, so no contender does. conewise's speed comes from doing it.
* The metric needs two logits. conewise computes only those two, the others the whole last position.
* The prompts are short and the models small. On a GPU, starting an operation costs more than a little extra work, so the
  batched contenders do better there relative to the rest, and the gain grows with the size of the model.
* Extrapolated times assume that all rows cost the same. In a check with GPT-2, scaling up 3 of 12 rows gave the
  time of the full sweep to within 12%.
* The batch size is chosen from short runs. If two sizes are nearly equally fast, noise decides between them.
* TransformerLens computes attention explicitly so that attention patterns can be hooked, which costs some time
  and explains its small differences in value.

## Files

* `run.py`: command line, order of the runs, time budget, comparison of the values.
* `worker.py`: one contender in its own process. `prepare.py`: prompts and weights for all of them.
* `grids.py`: the sweeps, and which rows are run when time is short. `table.py`: the tables.
* `contenders/`: one file per library.
