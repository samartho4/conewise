"""A Model Context Protocol server: an agent asks causal questions about a model by calling tools.

The protocol is JSON-RPC 2.0, one message per line on stdin and stdout.  The part of it that a server with
tools needs is small enough to be written out here, without another dependency.

A :class:`Session` is the state behind the tools.  Every call that computes something is one line of Python
that is evaluated and kept, so ``save_capsule`` can write down exactly what was done as a script that anybody
can read and run again.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import os
import random
import re
import select
import stat
import sys
import tempfile
import threading
import time
import traceback
import types
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, BinaryIO, Optional, Union

import numpy as np
import torch

from . import capsule
from ._names import HEAD_SITES, SITES, ToolError, plural
from .capsule import claim_stdout
from .model import Model, Pair, load
from .sandbox import Limits, WarmSandbox, open_doors, plain, plain_data, probe
from .sweep import Grid

VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")  # of the protocol, oldest first
MAX_INTERVENTIONS = 50_000
MOST = 6000  # characters of any one part of an answer
INSTRUCTIONS = (
    "Causal experiments on transformer language models. Call load_model, then make_pair with two prompts that differ in "
    "one detail, then patch, ablate or steer. Use run_python for anything else and save_capsule to hand the work over."
)


# --------------------------------------------------------------------------------------------------
# What saved experiments import
# --------------------------------------------------------------------------------------------------
def metric(m: Model, pair: Pair) -> dict:
    """The metric of a pair on its clean and on its corrupt prompts."""
    grid = m.patch(pair, layers=[0], positions=[0])
    return plain_data({"clean": grid.target, "corrupt": grid.base})


def numbers(grid: Grid) -> dict:
    """The part of a grid that a rerun is compared on."""
    return plain_data({"base": grid.base, "target": grid.target, "mean": grid.mean()})


def difference(m: Model, pair: Pair, layer: int) -> torch.Tensor:
    """Mean over prompts of clean minus corrupt residual stream entering ``layer``, at the last token."""
    clean, corrupt = (m.run(ids, mask=pair.mask).resid[layer] for ids in (pair.clean, pair.corrupt))
    return (clean - corrupt)[torch.arange(len(pair), device=pair.read.device), pair.read].float().mean(0)


def snippet(name: str, **scope: Any) -> Any:
    """Run ``inputs/<name>.py`` as run_python did, and return its ``result``.

    There it had a process and a folder of its own.  Here it gets copies of the model and the pairs, an empty folder, output
    streams of its own, and a ``__main__`` module, and global settings are put back.  So what it changes does not reach the
    steps after it.
    """
    source = Path("inputs", f"{name}.py").read_text(encoding="utf-8")
    module = types.ModuleType("__main__")  # where pickle, and so a pool of processes, looks for its functions
    module.__dict__.update({k: _copy(v) for k, v in scope.items()})
    home, streams, threads = os.getcwd(), (sys.stdout, sys.stderr), threading.enumerate()
    before, grad, dtype = sys.modules["__main__"], torch.is_grad_enabled(), torch.get_default_dtype()
    folder = tempfile.mkdtemp(prefix=f"{name}-", dir=home if os.access(home, os.W_OK) else None)
    with open(os.dup(2), "w", encoding="utf-8", errors="backslashreplace", buffering=1) as out:
        try:
            sys.modules["__main__"], sys.stdout, sys.stderr = module, out, out
            os.chdir(folder)
            seed()
            exec(compile(source, f"{name}.py", "exec", dont_inherit=True), module.__dict__)
            for t in threading.enumerate():
                if t not in threads and not t.daemon:
                    t.join()
        except SystemExit as e:
            if e.code not in (None, 0):
                raise RuntimeError(f"{name} ended with {e.code!r}") from None
        finally:
            sys.modules["__main__"], (sys.stdout, sys.stderr) = before, streams
            os.chdir(home)
            torch.set_grad_enabled(grad)
            torch.set_default_dtype(dtype)
    try:
        text = json.dumps(module.__dict__.get("result"), default=plain)
    except (TypeError, ValueError, RecursionError):
        return None  # as the sandbox did, with a note
    return plain_data(json.loads(text)) if len(text) <= Limits.value_bytes else None


def _copy(x: Any) -> Any:
    """What a snippet may change without an effect on the steps after it: the model and its tokenizer, pairs, results."""
    if isinstance(x, Model):
        try:
            fresh = Model(copy.deepcopy(x.hf), copy.deepcopy(x.tokenizer))
        except Exception as e:  # it holds something that cannot be copied
            print(f"note: this model cannot be copied, so changes to it reach later steps: {e}", file=sys.stderr)
            return x
        fresh._reuse = x._reuse
        return fresh
    return copy.deepcopy(x) if isinstance(x, (Pair, dict)) else x


def seed() -> None:
    """The random state that every run_python call starts from."""
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


# --------------------------------------------------------------------------------------------------
# Results as text and as data
# --------------------------------------------------------------------------------------------------
def grid_data(grid: Grid) -> dict:
    """Everything in a grid, as plain data."""
    axes = {name: labels for name, labels in grid.axes}
    return plain_data({"site": grid.site, "axes": axes, "base": grid.base, "target": grid.target, "effect": grid.effect(),
                       "values": grid.values})  # fmt: skip


def grid_table(grid: Grid, k: int = 10, tokens: Sequence[str] = ()) -> str:
    """The ``k`` strongest interventions, one per line.  ``tokens`` of the first prompt label positions."""
    names, rows = [name for name, _ in grid.axes], []
    for row in grid.top(k):
        cells = [f"{row[n]:>{max(6, len(n))}}" for n in names]
        token = f"  {tokens[row['position']]}" if "position" in row and row["position"] < len(tokens) else ""
        rows.append("  ".join(cells) + f"  {row['effect']:+8.3f}{token}")
    head = "  ".join(f"{n:>{max(6, len(n))}}" for n in names) + f"  {'effect':>8}"
    if "position" in names and tokens:
        head += "  token" if grid.values.shape[-1] == 1 else "  token in the first prompt"
    return "\n".join([head, *rows])


def _clip(text: str, limit: int = MOST) -> str:
    if len(text) <= limit:
        return text
    return f"{text[: limit // 2]}\n[... {len(text) - limit:,} characters ...]\n{text[-limit // 2 :]}"


# --------------------------------------------------------------------------------------------------
# The tools
# --------------------------------------------------------------------------------------------------
class Session:
    """One model, the pairs made for it, and a record of what was computed."""

    def __init__(self, workspace: Union[str, Path, None] = None, *, device: Optional[str] = None, strict: bool = True,
                 limits: Optional[Limits] = None):  # fmt: skip
        self.workspace = Path(workspace or tempfile.mkdtemp(prefix="conewise-")).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.device, self.strict, self.limits = device, strict, limits or Limits(output_bytes=MOST)
        self.m: Optional[Model] = None
        self.models: list[dict] = []
        self.tokens: dict[str, list[str]] = {}  # pair id -> tokens of its first clean prompt
        self.scope: dict[str, Any] = {"torch": torch, "difference": difference}
        self.script: list[str] = []  # the body of main(cw)
        self.results: dict[str, Any] = {}  # what that main returns
        self.snippets: dict[str, str] = {}
        numbered = (re.fullmatch(r"[a-z]+_(\d+)\.json", f.name) for f in self.workspace.iterdir())
        self.count = max((int(n[1]) for n in numbered if n), default=0)  # go on after earlier sessions
        self.box: Optional[WarmSandbox] = None
        self.support: Optional[dict] = None  # what the sandbox could do here, asked before it is needed
        self.warm: list[str] = []  # what the sandbox runs before the first snippet
        self.fed = 0  # how many of these lines it has run

    def close(self) -> None:
        if self.box is not None:
            self.box.close()
        self.box, self.fed = None, 0

    def _next(self, kind: str) -> str:
        """A name for a result and its file that no other session in this workspace has, also none that runs right now."""
        while True:
            self.count += 1
            name = f"{kind}_{self.count}"
            try:
                (self.workspace / f"{name}.json").touch(exist_ok=False)
                return name
            except FileExistsError:
                pass

    def _evaluate(self, kind: str, source: str) -> tuple[str, Any]:
        """Evaluate a line, name its value, and keep the line if it worked.

        Arguments get into ``source`` as the ``repr`` of JSON values that :func:`check` has accepted.
        """
        value = eval(source, self.scope)
        name = self._next(kind)
        self.scope[name] = value
        self.script.append(f"{name} = {source}")
        return name, value

    def _record(self, name: str, source: str, value: Any, everything: dict) -> str:
        """Keep a value for the next capsule, and ``everything`` in a file of the workspace; returns its path."""
        self.script.append(f"out[{name!r}] = {source}")
        self.results[name] = plain_data(value)
        path = self.workspace / f"{name}.json"
        path.write_text(json.dumps({"id": name} | everything))
        return str(path)

    def _model(self) -> Model:
        if self.m is None:
            raise ToolError("no model is loaded; call load_model first")
        return self.m

    def _pair(self, pair_id: str) -> str:
        self._model()
        if pair_id not in self.tokens:
            known = ", ".join(self.tokens) or "none yet; call make_pair first"
            raise ToolError(f"there is no pair {pair_id!r} (pairs: {known})")
        return pair_id

    # ---- tools ---------------------------------------------------------------------------------
    def load_model(self, name: str, dtype: str = "auto") -> tuple[str, dict]:
        name = os.path.abspath(name) if os.path.isdir(name) else name  # a capsule runs in another folder
        m = load(name, dtype=dtype, device=self.device)
        self.close()
        self.m = self.scope["m"] = m
        self.tokens = {}
        source = f"m = cw.load({name!r}, dtype={dtype!r})"
        self.script.append(source)
        self.warm = [source, "m.verify()"]  # once here instead of once in every run
        about = {"model": name, "revision": capsule.commit(name), "layers": m.n_layers, "heads": m.n_heads,
                 "d_model": m.d_model, "dtype": str(m.hf.dtype).removeprefix("torch."), "device": str(m.device)}  # fmt: skip
        self.models.append({"id": name, "revision": about["revision"]})
        text = "loaded {model}: {layers} layers, {heads} heads, d_model {d_model}, {dtype} on {device}".format(**about)
        return text, about

    def make_pair(self, clean, corrupt, answer, foil, bos: Optional[bool] = None) -> tuple[str, dict]:
        m = self._model()
        prompts = [[x] if isinstance(x, str) else x for x in (clean, corrupt)]
        n = len(prompts[0])
        if n != len(prompts[1]):
            raise ToolError(f"clean has {n} prompts and corrupt has {len(prompts[1])}; they are compared one by one")
        ids = [[m.tokenizer(t, add_special_tokens=bos is None)["input_ids"] for t in side] for side in prompts]
        for i, (a, b) in enumerate(zip(*ids, strict=True)):
            if len(a) != len(b):
                raise ToolError(f"prompt {i + 1}: {self._explain_lengths(a, b)}")
            if a == b:
                raise ToolError(f"prompt {i + 1} has the same tokens in clean and corrupt, so there is nothing to patch")
        most = getattr(m.engine.config, "max_position_embeddings", None)
        longest = max(len(x) for side in ids for x in side) + bool(bos)
        if most and longest > most:
            raise ToolError(
                f"the longest prompt has {longest:,} tokens, and this model takes at most {most:,}; use a shorter one"
            )
        notes = self._check_answers(n, answer, foil)

        options = "" if bos is None else f", bos={bos}"
        source = f"m.pair({clean!r}, {corrupt!r}, {answer!r}, {foil!r}{options})"
        values = metric(m, eval(source, self.scope))
        if any(isinstance(x, str) for side in values.values() for x in side):
            raise ToolError("the logits of this model are not finite (NaN or infinity) on these prompts; try dtype float32")
        name, pair = self._evaluate("pair", source)
        self.warm.append(self.script[-1])
        path = self._record(name, f"metric(m, {name})", values, {"call": source, "metric": values})
        on_clean, on_corrupt = np.mean(values["clean"]), np.mean(values["corrupt"])
        if on_clean <= on_corrupt:
            notes.append("the clean prompts do not favour the answer more than the corrupt ones do; check answer and foil")

        length = int(pair.read[0]) + 1  # the first prompt without padding
        first = [side[0, :length].tolist() for side in (pair.clean, pair.corrupt)]
        self.tokens[name] = [repr(m.tokenizer.decode([t])) for t in first[0]]
        differs = sorted(set((pair.clean != pair.corrupt).nonzero()[:, 1].tolist()))[:200]
        text = [f"{name}: {n} prompt(s), {pair.clean.shape[1]} tokens, metric = logit(answer) - logit(foil)",
                f"metric on clean {on_clean:+.3f}, on corrupt {on_corrupt:+.3f}", *(f"note: {x}" for x in notes),
                self._token_table(*first)]  # fmt: skip
        if n > 1:
            text.append(f"these are the tokens of the first prompt; positions that differ in any prompt: {differs}")
        about = {"pair_id": name, "prompts": n, "tokens": self.tokens[name][:200], "differs": differs,
                 "clean": float(on_clean), "corrupt": float(on_corrupt), "notes": notes, "file": path}  # fmt: skip
        return "\n".join(text), about

    def _explain_lengths(self, a: list[int], b: list[int]) -> str:
        """Which words of two prompts have different numbers of tokens."""
        shorter = min(len(a), len(b))
        start = next((i for i in range(shorter) if a[i] != b[i]), shorter)
        end = next((i for i in range(shorter - start) if a[-1 - i] != b[-1 - i]), shorter - start)
        parts = [[self.m.tokenizer.decode([t]) for t in x[start : len(x) - end]] or "nothing" for x in (a, b)]
        return (
            f"clean has {len(a)} tokens and corrupt has {len(b)}, but patching works position by position and needs the same "
            f"number. From position {start} on, clean has {parts[0]} where corrupt has {parts[1]}. Use words with equally "
            "many tokens."
        )

    def _check_answers(self, n: int, answer, foil) -> list[str]:
        """Things to know about the two next tokens; a ``ToolError`` if they cannot work."""
        notes, first = [], []
        for name, x in (("answer", answer), ("foil", foil)):
            texts = [x] * n if isinstance(x, str) else x
            if len(texts) != n:
                raise ToolError(
                    f"{name} has {len(x)} entries for {plural(n, 'prompt')}; give one for each prompt, or a single string"
                )
            ids = [self.m.tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]
            if not all(ids):
                raise ToolError(f"{name} is empty")
            long = next((t for t in ids if len(t) > 1), None)
            if long:
                parts = [self.m.tokenizer.decode([t]) for t in long[:6]]
                notes.append(
                    f"{name} is more than one token ({len(long):,}), {parts}{' ...' * (len(long) > 6)}; only the first counts"
                )
            first.append([t[0] for t in ids])
        if any(a == b for a, b in zip(*first, strict=True)):
            raise ToolError("answer and foil begin with the same token, so the metric would always be 0")
        return notes

    def _token_table(self, clean: Sequence[int], corrupt: Sequence[int], most: int = 60) -> str:
        """Tokens side by side.  Of long prompts, only what is near a difference."""
        n = max(len(clean), len(corrupt))
        a, b = ([repr(self.m.tokenizer.decode([t])) for t in side] + [""] * (n - len(side)) for side in (clean, corrupt))
        differs = [
            i >= min(len(clean), len(corrupt)) or clean[i] != corrupt[i] for i in range(n)
        ]  # part of a character has no text
        shown = [i for i in range(n) if n <= most or any(differs[max(0, i - 2) : i + 3])][:most]
        width = max([5, *(len(a[i]) for i in shown)])
        lines = [f"{'pos':>5}  {'clean':<{width}}  corrupt"]
        for last, i in zip([-1, *shown], shown):
            lines += ["  ..."] if i > last + 1 else []
            lines.append(f"{i:>5}  {a[i]:<{width}}  {b[i]}  <- differs" if differs[i] else f"{i:>5}  {a[i]}")
        return "\n".join(lines + (["  ..."] if shown[-1] < n - 1 else []))

    def patch(self, pair_id: str, site: str, direction: str = "denoise", top_k: int = 10, **where) -> tuple[str, dict]:
        where = {"positions": "all" if site in HEAD_SITES else "each"} | where
        source = f"m.patch({self._pair(pair_id)}, {site!r}, direction={direction!r}{self._where(pair_id, site, **where)})"
        what = "clean activations put into the corrupt run"
        if direction == "noise":
            what = "corrupt activations put into the clean run"
        return self._sweep("patch", source, pair_id, top_k, f"{what}; effect = share of the gap closed (1 = all of it)")

    def ablate(self, pair_id: str, site: str, value: Union[str, float] = "zero", top_k: int = 10, **where) -> tuple[str, dict]:
        where = {"positions": "all"} | where
        source = f"m.ablate({self._pair(pair_id)}, {site!r}, {value!r}{self._where(pair_id, site, **where)})"
        return self._sweep("ablate", source, pair_id, top_k, "on the clean prompts; effect = change of the metric")

    def steer(self, pair_id: str, layer: int, from_pair: Optional[str] = None, coefficients: Sequence[float] = (-1.0,),
              layers: Optional[list[int]] = None, top_k: int = 10) -> tuple[str, dict]:  # fmt: skip
        self._layers(pair_id, [layer, *(layers or [])])
        vector = f"difference(m, {self._pair(from_pair or pair_id)}, {layer})"
        source = f"m.steer({pair_id}, {vector}, {list(coefficients)!r}, layers={layers or [layer]!r})"
        return self._sweep("steer", source, pair_id, top_k, "on the clean prompts; effect = change of the metric")

    def _layers(self, pair_id: str, layers: Sequence[int]) -> None:
        self._pair(pair_id)
        if any(l >= self.m.n_layers for l in layers):
            raise ToolError(f"layers go from 0 to {self.m.n_layers - 1}")

    def check_places(self, pair_id: str, site: str, positions, layers=None, heads=None) -> int:
        """The number of interventions; a ``ToolError`` if one of the places does not exist."""
        self._layers(pair_id, layers or [])
        T, by_head = self.scope[pair_id].clean.shape[1], site in HEAD_SITES
        if heads is not None and not by_head:
            raise ToolError(f"{site} has no heads; sites with heads are {', '.join(HEAD_SITES)}")
        if any(h >= self.m.n_heads for h in heads or ()):
            raise ToolError(f"heads go from 0 to {self.m.n_heads - 1}")
        if isinstance(positions, list) and any(p >= T for p in positions):
            raise ToolError(f"positions go from 0 to {T - 1}")
        n = len(layers or range(self.m.n_layers)) * (len(heads or range(self.m.n_heads)) if by_head else 1)
        return n * ({"each": T, "all": 1}[positions] if isinstance(positions, str) else len(positions))

    def _where(self, pair_id: str, site: str, positions, layers=None, heads=None) -> str:
        """The arguments that say where to intervene, as source."""
        n = self.check_places(pair_id, site, positions, layers, heads)
        if n > MAX_INTERVENTIONS:
            raise ToolError(f"that is {n:,} interventions, more than {MAX_INTERVENTIONS:,}; choose layers, heads or positions")
        given = {"positions": positions, "layers": layers, "units": heads}
        return "".join(f", {k}={v!r}" for k, v in given.items() if v is not None)

    def _sweep(self, kind: str, source: str, pair_id: str, top_k: int, meaning: str) -> tuple[str, dict]:
        name, grid = self._evaluate(kind, source)
        path = self._record(name, f"numbers({name})", numbers(grid), {"call": source} | grid_data(grid))
        base, target = float(grid.base.mean()), None if grid.target is None else float(grid.target.detach().mean())
        n, work = grid.effect().numel(), grid.plan.explain().splitlines()[-1].removeprefix("  -> ")
        gap = "" if target is None else f", {target:+.3f} in the run patched from"
        if target is not None and bool(grid.effect().isnan().all()):
            gap += "; there is no gap to close, so a share of it is not defined and all effects are nan"
        text = [f"{name}: {source}", meaning, f"metric {base:+.3f} before{gap}", grid_table(grid, top_k, self.tokens[pair_id]),
                f"{min(top_k, n)} of {n:,} interventions; {work}", f"all values: {path}"]  # fmt: skip
        about = {"id": name, "call": source, "base": base, "target": target, "top": grid.top(top_k), "interventions": n,
                 "work": work, "file": path}  # fmt: skip
        return "\n".join(text), plain_data(about)

    def run_python(self, code: str, timeout: float = 60.0) -> tuple[str, dict]:
        self._model()
        lines = self.warm[self.fed :]
        if self.box is None:
            first = "import torch\nimport conewise as cw\nfrom conewise.mcp import seed"
            self.box = WarmSandbox("\n".join([first, *lines, "seed()"]), self.limits, self.strict,
                                   workdir=self.workspace / "runs", env={"HF_HUB_OFFLINE": "1"})  # fmt: skip
        elif lines:
            self.box.setup("\n".join([*lines, "seed()"]))
        self.fed = len(self.warm)
        r = self.box.run(code, timeout, data={"results": self.results})
        text = [f"exit: {r.exit} after {r.seconds:.2f} s"]
        value = json.dumps(plain_data(r.value))
        parts = {"stdout": r.stdout, "stderr": r.stderr, "result": "" if r.value is None else _clip(value)}
        text += [f"--- {k}\n{v.rstrip()}" for k, v in parts.items() if v]
        many = f" (the first 50 of {len(r.files):,})" if len(r.files) > 50 else ""
        text += [f"--- files{many}\n" + "\n".join(r.files[:50])] if r.files else []
        doors = open_doors(r.isolation)
        text += [f"WARNING, not confined on this machine: {'; '.join(doors)}"] if doors else []
        about = {"exit": r.exit, "seconds": round(r.seconds, 3), "startup_ms": round(r.startup_ms, 1), "stdout": r.stdout,
                 "stderr": r.stderr, "result": json.loads(value) if len(value) <= MOST else None,
                 "files": r.files[:50], "warnings": doors}  # fmt: skip
        if not r.ok:
            raise ToolError("\n".join(text), about)
        name = self._next("run")
        scope = ", ".join(f"{k}={k}" for k in ["torch", "m", *self.tokens])
        self.snippets[name] = code
        call = f"snippet({name!r}, cw=cw, {scope}, results=dict(out))"
        path = self._record(name, call, r.value, {"code": code, "result": plain_data(r.value), "files": r.files})
        text[0] = f"{name}: {text[0]}"
        return "\n".join([*text, f"all values: {path}"]), {"id": name} | about | {"file": path}

    def save_capsule(self, path: str, title: str, check: bool = False) -> tuple[str, dict]:
        if not self.results:
            raise ToolError("there is nothing to save yet")
        out = self.workspace / (path if path.endswith(".cone") else path + ".cone")
        if out.exists():
            raise ToolError(f"{out} exists already; choose another name")
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="conewise-save-") as tmp:
            (Path(tmp) / "inputs").mkdir()
            (Path(tmp) / "experiment.py").write_text(self.as_script(title), encoding="utf-8")
            (Path(tmp) / "results.json").write_text(json.dumps(self.results, indent=1), encoding="utf-8")
            for name, code in self.snippets.items():
                (Path(tmp) / "inputs" / f"{name}.py").write_text(code, encoding="utf-8")
            capsule.pack(tmp, out, run=False, title=title, models=self.models)
        about = {"path": str(out), "calls": list(self.results), "command": f"python {out.name}"}
        text = f"saved {len(self.results)} results to {out}\nanybody with torch and transformers can run it: python {out.name}"
        for model in self.models:
            if model["revision"] is None:
                text += f"\nnote: {model['id']} is not from the Hugging Face Hub, so the capsule needs it at this path"
        for name, code in self.snippets.items():
            for path in _local_paths(code):
                text += f"\nnote: {name} uses {path}, which is not in the capsule, so it works only where that exists"
        if check:
            try:
                outcome = capsule.verify(out)
            except capsule.CapsuleError as e:
                out.unlink()
                raise ToolError(f"nothing was saved, because the capsule does not run: {e}") from None
            text += f"\nran it once more in a new process: {outcome}"
            about["verified"] = outcome.ok
        return text, about

    def as_script(self, title: str) -> str:
        """The session as a Python script that defines ``main(cw)``."""
        doc = " ".join(title.replace("\\", "/").replace('"', "'").split())
        body = "".join(f"    {line}\n" for line in self.script)
        used = ", ".join(n for n in ("difference", "metric", "numbers", "snippet") if f"{n}(" in body)
        return (
            f'"""{doc}\n\nWritten by a conewise MCP session.  Each step of main() repeats one tool call.\n"""\n\n'
            + ("import torch\n\n" if "torch=torch" in body else "")
            + f"from conewise.mcp import {used}\n\n\ndef main(cw):\n    out = {{}}\n{body}    return out\n"
        )

    def status(self) -> tuple[str, dict]:
        if self.box is None and self.support is None:
            self.support = probe()
        box = self.support if self.box is None else self.box.isolation
        about = {"model": self.models[-1] if self.m is not None else None, "pairs": list(self.tokens),
                 "results": list(self.results), "workspace": str(self.workspace), "sandbox": box}  # fmt: skip
        return "\n".join(f"{k}: {json.dumps(v)}" for k, v in about.items()), about


def _local_paths(code: str) -> list[str]:
    """Absolute paths in Python source that exist on this machine."""
    texts = {n.value for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    paths = [x for x in texts if x.startswith(("/", "~/")) and not x.startswith(("/dev/", "/proc/", "/sys/"))]
    return sorted(x for x in paths if x not in ("/", "/tmp") and os.path.exists(os.path.expanduser(x)))


_TEXT = {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 256}]}
_INDICES = {"type": "array", "items": {"type": "integer", "minimum": 0}, "minItems": 1}


def _one_of(*values: str) -> dict:
    return {"type": "string", "enum": list(values)}


def _with(schema: dict, description: str) -> dict:
    return schema | {"description": description}


_PAIR_ID = _with({"type": "string"}, "From make_pair, such as pair_1.")
_SITE = _with(
    _one_of(*SITES),
    "What to change: resid_pre (residual stream entering a layer), z (output of each attention head), q, k, v, pattern "
    "(inputs and pattern of each head), attn_out, mlp_out, mlp_act (MLP neurons).",
)
_TOP_K = _with({"type": "integer", "minimum": 1, "maximum": 100}, "Rows to return, default 10. A file gets all of them.")
_POSITIONS = {"anyOf": [_one_of("each", "all"), _INDICES]}
_WHERE = {
    "layers": _with(_INDICES, "Default: every layer."),
    "heads": _with(_INDICES, "Only for q, k, v, pattern and z. Default: every head, one by one."),
    "top_k": _TOP_K,
}


def _tool(name: str, description: str, /, required: Sequence[str] = (), **properties: dict) -> dict:
    schema = {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}
    # All but status add files to the workspace, and none of them changes one that is there.
    hints = {"readOnlyHint": name == "status", "destructiveHint": False, "openWorldHint": name == "load_model"}
    return {"name": name, "description": description, "inputSchema": schema, "annotations": hints}


TOOLS = [
    _tool(
        "load_model",
        "Load a causal language model. Do this first. It replaces the current model and forgets its pairs.",
        required=["name"],
        name=_with({"type": "string", "minLength": 1}, "Hugging Face id, such as openai-community/gpt2, or a local folder."),
        dtype=_with(_one_of("auto", "float32", "bfloat16", "float16"), "Default auto: as stored."),
    ),
    _tool(
        "make_pair",
        "Set up a question: clean prompts, corrupt prompts that differ in one detail, and two possible next tokens. The "
        "metric is logit(answer) - logit(foil). A prompt and its counterpart need the same number of tokens. Returns a "
        "pair_id, the tokens with the positions that differ, and the metric on both sides.",
        required=["clean", "corrupt", "answer", "foil"],
        clean=_with(_TEXT, "Prompt, or list of prompts, for which answer is right."),
        corrupt=_with(_TEXT, "The same with the detail changed, so that foil is right."),
        answer=_with(_TEXT, "Next token after clean, usually with a leading space, such as ' Mary'. One, or one per prompt."),
        foil=_with(_TEXT, "Next token after corrupt, such as ' John'."),
        bos=_with({"type": "boolean"}, "Force or forbid a start token. Default: what the tokenizer does."),
    ),
    _tool(
        "patch",
        "Activation patching: copy activations from one run into the other, one place at a time, to find where the difference "
        "between the prompts is carried. Returns the places with the largest effect.",
        required=["pair_id", "site"],
        pair_id=_PAIR_ID,
        site=_SITE,
        direction=_with(
            _one_of("denoise", "noise"),
            "denoise (default) puts clean into corrupt and finds what is sufficient; noise puts corrupt into clean and finds "
            "what is necessary.",
        ),
        positions=_with(
            _POSITIONS, "One by one (each), together (all), or a list. Default: all for sites with heads, else each."
        ),
        **_WHERE,
    ),
    _tool(
        "ablate",
        "Remove activations on the clean prompts, one place at a time, and see how the metric changes.",
        required=["pair_id", "site"],
        pair_id=_PAIR_ID,
        site=_SITE,
        value=_with({"anyOf": [_one_of("zero", "mean"), {"type": "number"}]}, "What to put there. Default zero."),
        positions=_with(_POSITIONS, "One by one (each), together (all, the default), or a list."),
        **_WHERE,
    ),
    _tool(
        "steer",
        "Add a direction to the residual stream on the clean prompts of a pair. The direction is the mean clean minus corrupt "
        "residual at the last token, so -1 takes the difference away and 1 doubles it.",
        required=["pair_id", "layer"],
        pair_id=_PAIR_ID,
        layer=_with({"type": "integer", "minimum": 0}, "The layer at whose input the direction is taken."),
        from_pair=_with({"type": "string"}, "The pair to take the direction from. Default: pair_id."),
        coefficients=_with({"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": 100}, "Default [-1]."),
        layers=_with(_INDICES, "Layers to add it to, one at a time. Default: layer."),
        top_k=_TOP_K,
    ),
    _tool(
        "run_python",
        "Run Python with the model loaded. In scope: m (conewise Model; m.hf is the Hugging Face model), cw, torch, every "
        "pair by its id, and results, a dictionary with the numbers of earlier calls by id. Leave what you want back in a "
        "variable named result. Every call starts fresh in its own folder, has no network and cannot change other files. "
        "There is no __file__, and a DataLoader needs num_workers=0. The first call loads the model once more; later ones "
        "start in milliseconds.",
        required=["code"],
        code={"type": "string", "minLength": 1},
        timeout=_with({"type": "number", "exclusiveMinimum": 0, "maximum": 3600}, "Seconds, default 60."),
    ),
    _tool(
        "save_capsule",
        "Write the results so far, with a script that repeats the calls, into one .cone file that runs on any machine with "
        "torch and transformers.",
        required=["path", "title"],
        path=_with({"type": "string", "minLength": 1}, "File name. A relative name goes to the workspace."),
        title=_with({"type": "string", "minLength": 1, "maxLength": 200}, "What the experiment shows, in one line."),
        check=_with({"type": "boolean"}, "Run it once more in a new process to make sure. Loads the model again."),
    ),
    _tool("status", "The model, pairs and results of this session, and where files go."),
]


# --------------------------------------------------------------------------------------------------
# The protocol
# --------------------------------------------------------------------------------------------------
_KINDS = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


def check(schema: dict, value: Any, where: str = "arguments") -> None:
    """Validate against the part of JSON Schema that the tools use; ``ValueError`` says what is wrong."""
    if "anyOf" in schema:
        problems = []
        for option in schema["anyOf"]:
            try:
                return check(option, value, where)
            except ValueError as e:
                problems.append(str(e))
        raise ValueError(", or ".join(problems))
    kind = schema.get("type")
    if kind and (not isinstance(value, _KINDS[kind]) or (kind in ("integer", "number") and isinstance(value, bool))):
        raise ValueError(f"{where} must be of type {kind}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{where} must be finite")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{where} must be one of {', '.join(map(str, schema['enum']))}")
    for key, holds, text in (
        ("minimum", lambda n: value >= n, "at least"),
        ("exclusiveMinimum", lambda n: value > n, "more than"),
        ("maximum", lambda n: value <= n, "at most"),
        ("minLength", lambda n: len(value) >= n, "longer: its length must be at least"),
        ("maxLength", lambda n: len(value) <= n, "shorter: its length must be at most"),
        ("minItems", lambda n: len(value) >= n, "longer: its length must be at least"),
        ("maxItems", lambda n: len(value) <= n, "shorter: its length must be at most"),
    ):
        if key in schema and not holds(schema[key]):
            raise ValueError(f"{where} must be {text} {schema[key]}")
    if kind == "array":
        for i, item in enumerate(value):
            check(schema.get("items", {}), item, f"{where}[{i}]")
    if kind == "object":
        properties = schema.get("properties", {})
        for name in schema.get("required", ()):
            if name not in value:
                raise ValueError(f"{where} must have {name!r}")
        for name, item in value.items():
            if name not in properties:
                raise ValueError(f"{where} has no {name!r}; it has {', '.join(properties) or 'none'}")
            check(properties[name], item, name)


def _unconfined(tool: dict) -> dict:
    """The description of a tool for a server that was started with --no-strict: what run_python promises may not hold."""
    if tool["name"] != "run_python":
        return tool
    promise = "has no network and cannot change other files"
    truth = "MAY have the network and MAY change files of the user, so be careful"
    text, hints = tool["description"].replace(promise, truth), {"destructiveHint": True, "openWorldHint": True}
    return tool | {"description": text, "annotations": tool["annotations"] | hints}


class _RpcError(Exception):
    def __init__(self, code: int, message: str):
        self.code, self.message = code, message


def _strict(x: Any, depth: int = 0) -> Any:
    """Data that strict JSON parsers accept, too: no half characters, and not nested very deeply."""
    if isinstance(x, str):
        return x.encode("utf-8", "replace").decode() if not x.isascii() else x
    if isinstance(x, (dict, list)) and depth > 60:
        return "[nested too deeply]"
    if isinstance(x, dict):
        return {_strict(k): _strict(v, depth + 1) for k, v in x.items()}
    return [_strict(v, depth + 1) for v in x] if isinstance(x, (list, tuple)) else x


def _call_tool(session: Session, params: dict) -> dict:
    """Run a tool.  Whatever goes wrong with it is an answer that the model can read, not a protocol error."""
    if not isinstance(params.get("name"), str):
        raise _RpcError(-32602, "Invalid params: name is missing")
    schema = next((t["inputSchema"] for t in TOOLS if t["name"] == params["name"]), None)
    arguments = params.get("arguments") or {}
    try:
        if schema is None:
            raise ValueError(f"there is no tool {params['name']!r}; the tools are {', '.join(t['name'] for t in TOOLS)}")
        check(schema, arguments)
    except ValueError as e:
        text = f"Invalid arguments for {params['name']}: {e}" if schema else str(e)
        return {"content": [{"type": "text", "text": _strict(text)}], "isError": True}
    began, data = time.monotonic(), None
    try:
        text, data = getattr(session, params["name"])(**arguments)
        failed = False
    except ToolError as e:
        text, failed = str(e.args[0]), True
        data = e.args[1] if len(e.args) > 1 else None
    except (Exception, SystemExit) as e:
        traceback.print_exc()
        text, failed = f"{type(e).__name__}: {e}", True
    print(f"{params['name']}: {'failed' if failed else 'ok'} in {time.monotonic() - began:.2f} s", file=sys.stderr)
    answer = {"content": [{"type": "text", "text": _clip(text, 20_000)}], "isError": failed}
    return _strict(answer if data is None else answer | {"structuredContent": data})


def _answer(session: Session, message: Any) -> Optional[dict]:
    """The reply to one message; ``None`` for notifications and for replies, which we never asked for."""
    reply: dict = {"jsonrpc": "2.0", "id": None}
    try:
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            raise _RpcError(-32600, "Invalid Request: expected a JSON-RPC 2.0 message")
        if "method" not in message and ("result" in message or "error" in message):
            return None
        method, params, known = message.get("method"), message.get("params", {}), message.get("id")
        if not isinstance(method, str) or ("id" in message and (isinstance(known, bool) or not isinstance(known, (str, int)))):
            raise _RpcError(-32600, "Invalid Request: needs a method, and an id that is a string or an integer")
        if "id" not in message:
            return None
        reply["id"] = known
        if not isinstance(params, dict) or not isinstance(params.get("arguments") or {}, dict):
            raise _RpcError(-32602, "Invalid params: expected an object")
        if method == "initialize":
            asked = params.get("protocolVersion")
            if not isinstance(asked, str):
                raise _RpcError(-32602, "Invalid params: protocolVersion is missing")
            return reply | {"result": {
                "protocolVersion": asked if asked in VERSIONS else VERSIONS[-1],
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "conewise", "version": sys.modules[__package__].__version__},
                "instructions": INSTRUCTIONS,
            }}  # fmt: skip
        if method == "ping":
            return reply | {"result": {}}
        if method == "tools/list":
            return reply | {"result": {"tools": TOOLS if session.strict else [_unconfined(t) for t in TOOLS]}}
        if method == "tools/call":
            return reply | {"result": _call_tool(session, params)}
        raise _RpcError(-32601, f"Method not found: {method}")
    except _RpcError as e:
        return reply | {"error": {"code": e.code, "message": e.message}}


def handle(session: Session, line: bytes) -> Optional[bytes]:
    """One line in, at most one line out."""
    if not line.strip():
        return None
    try:
        message = json.loads(line, parse_constant=str)
    except (ValueError, RecursionError) as e:
        out: Any = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {e}"}}
    else:
        if isinstance(message, list) and message:  # a batch, which protocol version 2025-03-26 allows
            out = [r for r in (_answer(session, m) for m in message) if r is not None] or None
        else:
            out = _answer(session, message)
    return None if out is None else json.dumps(out, allow_nan=False).encode() + b"\n"


def _end_with_client(session: Session, fd: int) -> None:
    """Stop when nobody can read our answers any more, also in the middle of a call.  Until then nobody looks at stdin."""
    kind = os.fstat(fd).st_mode
    if sys.platform != "linux" or not (stat.S_ISFIFO(kind) or stat.S_ISSOCK(kind)):
        return  # a terminal or a file, which has no other end; on other systems poll() reports other things

    def wait() -> None:
        other_end = select.poll()
        other_end.register(fd, 0)  # reports only that the other end was closed, or an error
        while not any(event & (select.POLLERR | select.POLLHUP) for _, event in other_end.poll()):
            time.sleep(1)
        if session.box is not None:
            session.box.close()
        os._exit(0)

    threading.Thread(target=wait, name="client", daemon=True).start()


def serve(session: Session, source: Optional[Iterable[bytes]] = None, sink: Optional[BinaryIO] = None) -> None:
    """Answer messages until the client closes stdin.

    Before anything else, stdin and stdout are taken out of reach of libraries and child processes, so that
    nothing but protocol messages can get into the stream.
    """
    if sink is None:
        sink = claim_stdout()
        _end_with_client(session, sink.fileno())
    if source is None:
        source = os.fdopen(os.dup(0), "rb")
        with open(os.devnull, "rb") as nothing:
            os.dup2(nothing.fileno(), 0)
    try:
        for line in source:
            reply = handle(session, line)
            if reply is not None:
                sink.write(reply)
                sink.flush()
    except BrokenPipeError:
        pass  # the client is gone
    finally:
        session.close()


__all__ = ["Session", "TOOLS", "ToolError", "difference", "metric", "numbers", "serve", "snippet"]
