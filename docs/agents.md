# Working with an agent

You can use conewise from a chat window or a cloud agent, without a repository, an editor or a terminal of your own:

- an agent asks its questions through the Model Context Protocol (MCP);
- code that the agent writes runs in a sandbox that already has the model loaded;
- a finished experiment is one file. It runs on another machine that has torch, transformers and access to the model.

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

- If the client cannot find `conewise`, use the full path of the command, or `python` with `["-m", "conewise", "serve"]`.
- Clients usually hand only a few environment variables to a server. Put what you need into `env`: `HF_HOME` if your models are not in the default cache, `HF_TOKEN` for gated models.
- Every result goes into a JSON file in the workspace, next to the files that code writes and the capsules. Several conversations can share a workspace, also at the same time: new files get new names, and nothing is replaced. Without `--workspace` it is a new temporary folder; the `status` tool says where.
- Clients may ask for your permission before a tool runs, because all tools except `status` write files: results, or a downloaded model.
- The server answers one call after the other. A call cannot be cancelled: it runs to its end, or to the time limit of `run_python`. On Linux the server stops when the client is gone.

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
| `save_capsule(path, title, check?)` | Writes the session as one file that repeats the calls. With `check` it is run once more on this machine. |
| `status()` | Model, pairs, results, workspace, and what the sandbox can do on this machine. |

Answers are short: the strongest effects, a line on the work that was saved, and the path of a JSON file with every value.

## Hand an experiment over: capsules

A capsule is a `.cone` file. It holds a script, its inputs, the results its author got, the exact revision of every model that the script loads with `cw.load`, and the source of conewise. An agent makes one with `save_capsule`. You can make one from any script that defines `main(cw)`:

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

So the way from one cloud box to the next is: save the capsule, download one file, upload it, run it. There is nothing to clone and nothing to install besides torch and transformers. The model itself is not in the file. It is downloaded again unless it is in the cache, and a model from a local folder has to be at the same path.

- A script with data goes into a folder as `experiment.py`, next to a folder `inputs/`. Pack the folder. A link to a file is packed as that file; links to folders are left out.
- Load models with `cw.load`. The capsule then records the revision and loads the same one again, even if the model has been updated since.
- Numbers may differ by 0.0001 plus 0.1 percent, because processors and versions round differently. `--rtol` and `--atol` change that. Lower `--atol` if your numbers are themselves smaller than 0.001. Whole numbers have to be equal.
- A capsule from an MCP session repeats the calls in one process. Each `run_python` step works on its own copy of the model, so such a capsule needs memory for two copies.
- `save_capsule` points out full paths in the code of `run_python`, because files outside the capsule will be missing elsewhere. The check cannot notice this: it runs where these files exist.

**Running a capsule runs its author's code with your rights**, and `python names.cone` starts right away. If you do not know the author, look at it first:

- `conewise show` warns if the capsule contains files that differ from the conewise you have installed. That can be another version, or something that was put there.
- `conewise show --code` prints the script, the code in `inputs/`, and those files. Files that are not Python source are only listed. It shows the code; it cannot tell you whether the code is harmless.
- The checksums inside detect damage, not bad intentions. Unpacking alone is safe: links, odd paths, extra files and oversized content are refused.

## The sandbox

`run_python` and `conewise box` run code in a copy of a process that has the model loaded already. The copy shares the memory of the original, so nothing is loaded again, and whatever the code breaks is gone when it ends. The sandbox needs Linux.

```bash
conewise box --model openai-community/gpt2 analysis.py
conewise doctor                            # shows what the sandbox can do on this machine
```

- The script starts in an empty folder of its own. It can import modules that are next to it, and `__file__` is its real path. So `Path(__file__).parent / "data.csv"` finds a file next to the script, and `"data.csv"` alone does not.
- What the script writes is deleted at the end, unless you say `--out FOLDER`.
- For a gated model, `HF_TOKEN` is used to load the model. The script does not see it.

```python
from conewise.sandbox import Limits, WarmSandbox

with WarmSandbox("import conewise as cw; m = cw.load('openai-community/gpt2')", Limits(seconds=30)) as box:
    r = box.run("result = m.n_layers")
    print(r.value, r.exit, r.startup_ms, r.isolation)
```

**How fast it starts.** With GPT-2 on our two-core test machine, which was busy with other work, a new Python process took 3 to 6 seconds until the model was ready. A run in the sandbox started in about 20 milliseconds (median of 40 runs), and the whole call took about 30. This depends on large memory pages, which Linux can create on request from version 6.1 on. When we switched that step off, GPT-2 took 45 milliseconds. Starting also takes longer with a larger model: with 1.5 GB loaded we measured 26 milliseconds with large pages and 143 without. We have not measured more than that.

**What it contains.** It is made for the mistakes of an agent:

- The code has no network. It cannot reach Unix sockets such as the one of the Docker daemon either.
- It can write only to its own folder and to a private `/dev/shm`. It cannot change, move or delete other files.
- It cannot see or signal other processes. Everything it started ends with it, also when you interrupt it.
- Time, memory, disk space and the number of processes are limited: 60 seconds, 4 GB on top of the model, 1 GB, and 64, unless you say otherwise. Memory and disk space are checked several times a second, so a run can go over for a moment. A program that tries to hide memory can do so.
- Environment variables that look like tokens, keys or passwords are removed. This goes by usual names and patterns, and it can miss an unusual one.
- Crashes, endless loops and running out of memory end the run, not the sandbox. After a timeout you see the line where the code was.

**What it does not contain:**

- It is not a boundary against somebody who has an exploit for the Linux kernel. Put code that you do not trust into a container or a virtual machine as well.
- The code can read every file that you can read, including credentials in your home folder. What it prints goes back to the agent.
- The `setup` code of `WarmSandbox` is trusted. It runs with your rights and with the network.
- Not every machine offers every protection. Where namespaces are not allowed, which is common inside containers, two other mechanisms of the kernel take over (Landlock and seccomp). The network, Unix sockets and the content of files stay protected. Permissions, times and extended attributes of your files do not. The code can then see the command lines of your other processes, and before Linux 6.12 it can also end them.
- If the network, Unix sockets or files cannot be confined at all, nothing runs. `--no-strict` runs the code anyway. Every answer of `run_python` and `conewise box` then says what is not confined, and the agent finds a warning in the description of `run_python`.

`conewise doctor` and the `status` tool show which mechanisms are active. So do `conewise box --json` and `Result.isolation` in Python.

**What does not work inside:** GPUs, and a PyTorch `DataLoader` with worker processes, which hangs until the time limit (use `num_workers=0`). Threads work, and so do `multiprocessing` pools where namespaces are allowed.

**What was tested:** Linux 6.18 on x86-64 with Python 3.12, torch 2.16 and transformers 5.27, as root, with Landlock and with namespaces switched off in turn. The sandbox without torch was also tried as an ordinary user and with Python 3.10, 3.11, 3.13 and 3.14. The MCP server was tested with the official Python SDK, version 2.4.1. Nothing here was tested on ARM, inside Docker, or on macOS and Windows. The sandbox refuses to start on the last two. Capsules and the other commands are meant to work there, but we have not tried them.
