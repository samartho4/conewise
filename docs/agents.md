# Working with an agent

You can use conewise from a chat window or a cloud agent, without a repository, an editor or a terminal of your own:

- an agent asks its questions through the Model Context Protocol (MCP);
- code that the agent writes runs in a sandbox that already has the model loaded;
- a finished experiment is one file that runs on any machine with torch and transformers.

## Connect the MCP server

`conewise serve` speaks MCP on stdin and stdout. Most clients take a configuration like this:

```json
{
  "mcpServers": {
    "conewise": {
      "command": "conewise",
      "args": ["serve", "--workspace", "/path/to/results"],
      "env": {"HF_HOME": "/path/to/huggingface"}
    }
  }
}
```

- If the client cannot find `conewise`, use the full path of the command, or `python` with `["-m", "conewise.cli", "serve"]`.
- Clients usually hand only a few environment variables to a server. Put what you need into `env`: `HF_HOME` if your models are not in the default cache, `HF_TOKEN` for gated models.
- The workspace gets the complete results, the files that code writes, and capsules. Without `--workspace` it is a new temporary folder; the `status` tool says where.

Then ask something, for example:

> Load openai-community/gpt2. After "When John and Mary went to the store, John gave a drink to", which attention heads make the next word Mary and not John? Save what you find as a capsule.

### Tools

| Tool | What it does |
|---|---|
| `load_model(name, dtype?)` | Loads a model from the Hugging Face Hub or a local folder. |
| `make_pair(clean, corrupt, answer, foil, bos?)` | Sets up a question. Returns a `pair_id`, the tokens with the positions that differ, and the metric, logit(answer) - logit(foil), on both prompts. If the prompts have different lengths, it says which words cause it. |
| `patch(pair_id, site, direction?, positions?, layers?, heads?, top_k?)` | Copies activations from one run into the other, one place at a time. |
| `ablate(pair_id, site, value?, positions?, layers?, heads?, top_k?)` | Replaces activations by zero, their mean or a number. |
| `steer(pair_id, layer, from_pair?, coefficients?, layers?, top_k?)` | Adds the mean clean minus corrupt residual of a layer, times each coefficient. |
| `run_python(code, timeout?)` | Runs code in the sandbox. In scope: `m`, `cw`, `torch`, every pair by its id, and `results` with the numbers of earlier calls. |
| `save_capsule(path, title, check?)` | Writes the session as one file that repeats the calls. With `check` it is run once more to make sure. |
| `status()` | Model, pairs, results, workspace, and what the sandbox does on this machine. |

Answers are short: the strongest effects, a line on the work that was saved, and the path of a JSON file with every value.

## Hand an experiment over: capsules

A capsule is a `.cone` file. It holds a script, its inputs, the results its author got, the exact model revision, and the source of conewise. An agent makes one with `save_capsule`. You can make one from any script that defines `main(cw)`:

```python
"""Which heads name the right person in GPT-2?"""


def main(cw):
    m = cw.load("openai-community/gpt2")
    pair = m.pair(
        "When John and Mary went to the store, John gave a drink to",
        "When John and Mary went to the store, Mary gave a drink to",
        " Mary",
        " John",
    )
    grid = m.patch(pair, "z")
    return {"top": grid.top(5), "effect": grid.effect()}
```

```bash
conewise pack experiment.py names.cone     # runs it once, from the packed copy, and stores the results
conewise show names.cone                   # looks inside without running it
conewise verify names.cone                 # runs it again and compares the numbers
conewise run names.cone --out rerun        # runs it and keeps the folder
```

On a machine without conewise, Python runs the file as it is:

```bash
python names.cone --verify
```

So the way from one cloud box to the next is: save the capsule, download one file, upload it, run it. There is nothing to clone and nothing to install besides torch and transformers. The model itself is not in the file; it is downloaded again unless it is in the cache.

- A script with data goes into a folder as `experiment.py`, next to a folder `inputs/`. Pack the folder.
- Load models with `cw.load`. The capsule then records the revision and loads the same one again, even if the model has been updated since.
- Numbers may differ by 0.0001 plus 0.1 percent, because processors and versions round differently. `--rtol` and `--atol` change that.
- **Running a capsule runs its author's code with your rights.** Read it first with `conewise show --code`. The checksums inside detect damage, not bad intentions. Unpacking is safe: links, odd paths, extra files and oversized content are refused.

## The sandbox

`run_python` and `conewise box` run code in a copy of a process that has the model loaded already. The copy shares the memory of the original, so it starts at once, and whatever the code breaks is gone when it ends.

```bash
conewise box --model openai-community/gpt2 analysis.py
conewise doctor                            # shows what the sandbox can do on this machine
```

```python
from conewise.sandbox import Limits, WarmSandbox

with WarmSandbox("import conewise as cw; m = cw.load('openai-community/gpt2')", Limits(seconds=30)) as box:
    r = box.run("result = m.n_layers")
    print(r.value, r.exit, r.startup_ms, r.isolation)
```

With GPT-2 on our two-core test machine, which was busy with other work, a new Python process took 3 to 6 seconds until the model was ready. A run in the sandbox started in about 20 milliseconds (median of 40 runs; the fastest took 12).

**What it contains.** It is made for the mistakes of an agent:

- The code has no network. It cannot reach Unix sockets such as the one of the Docker daemon either.
- It can write only to its own folder. It cannot change, move or delete other files.
- It cannot see or signal other processes. Everything it started ends with it.
- Time, memory, disk space and the number of processes are limited: 60 seconds, 4 GB on top of the model, 1 GB, and 64, unless you say otherwise.
- Environment variables that look like tokens, keys or passwords are removed.
- Crashes, endless loops and running out of memory end the run, not the sandbox. After a timeout you see the line where the code was.

**What it does not contain:**

- It is not a boundary against somebody who has an exploit for the Linux kernel. Put code that you do not trust into a container or a virtual machine as well.
- The code can read every file that you can read, including credentials in your home folder. What it prints goes back to the agent.
- The `setup` code of `WarmSandbox` is trusted. It runs with your rights and with the network.
- Not every machine offers every protection. Where namespaces are not allowed, which is common inside containers, two other mechanisms of the kernel take over (Landlock and seccomp). The network and the content of files stay protected. Permissions and times of your files do not, and before Linux 6.12 neither do your other processes. `conewise doctor` shows what is active, and so does every result.
- If the network or files cannot be confined at all, nothing runs. `--no-strict` runs it anyway and reports what is missing.

**What does not work inside:** GPUs, and a PyTorch `DataLoader` with worker processes (use `num_workers=0`). Threads work, and so do `multiprocessing` pools where namespaces are allowed.

**What was tested:** Linux 6.18 on x86-64 with Python 3.12, torch 2.16 and transformers 5.27, as root and as an ordinary user, and with each layer of protection switched off in turn. The MCP server was tested with the official Python SDK, version 2.4.1. Nothing here was tested on ARM, inside Docker, or on macOS and Windows. The sandbox refuses to start on the last two.
