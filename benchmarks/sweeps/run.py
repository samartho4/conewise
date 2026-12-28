"""Time activation-patching sweeps in several libraries and check that they agree.

    python benchmarks/sweeps/run.py --models gpt2 qwen --workloads resid z mlp z_pos --prompts 8 --rounds 5 --out results.json
    python benchmarks/sweeps/run.py --smoke

Every contender runs in its own process, all processes stay alive, and the timed sweeps take turns: one sweep
of each contender per round.  See README.md for what is measured and why it is set up this way.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import platform
import select
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from array import array
from datetime import datetime, timezone
from pathlib import Path

import table
from grids import WORKLOADS, Work, grid_shape, some_rows

HERE = Path(__file__).resolve().parent
MODELS = {"gpt2": "openai-community/gpt2", "qwen": "Qwen/Qwen2.5-0.5B"}
CONTENDERS = ("hf-hooks", "hf-hooks-batched", "transformer_lens", "nnsight", "pyvene", "conewise")
REFERENCE = "hf-hooks"
TOLERANCE = {"float32": 1e-3}  # in half precision, passes with other batch sizes differ much more


class Failed(Exception):
    pass


class Worker:
    """A contender's process and the pipe to it."""

    def __init__(self, name: str, python: str, inputs: Path, args):
        self.timeout, self.batch_sizes = args.timeout, args.batch_sizes
        self.log = tempfile.TemporaryFile("w+")
        env = {
            **os.environ,
            **{k: str(args.threads) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
            "TQDM_DISABLE": "1",  # no progress bars inside timed code
            "TOKENIZERS_PARALLELISM": "false",
        }
        self.process = subprocess.Popen(
            [python, str(HERE / "worker.py"), name, str(inputs), str(args.threads), args.device, args.dtype],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, env=env,
        )  # fmt: skip
        self.about = self._answer()

    def variants(self) -> list:
        return self._ask(do="list variants")["variants"]

    def sweep(self, variant: str, work: Work, measure_memory: bool = False) -> dict:
        what = {"workload": work.name, "shape": work.shape, "rows": work.rows, "limit": work.limit}
        return self._ask(do="sweep", variant=variant, memory=measure_memory, **what)

    def _ask(self, **request) -> dict:
        try:
            self.process.stdin.write(json.dumps({**request, "batch_sizes": self.batch_sizes}) + "\n")
            self.process.stdin.flush()
        except BrokenPipeError:
            pass  # the process died; _answer reports why
        return self._answer()

    def _answer(self) -> dict:
        if not select.select([self.process.stdout], [], [], self.timeout)[0]:
            self.stop()
            raise Failed(f"no answer within {self.timeout:.0f} s")
        line = self.process.stdout.readline()
        if not line:
            self.log.seek(0)
            raise Failed("the process ended:\n" + self.log.read()[-2000:].strip())
        answer = json.loads(line)
        if "error" in answer:
            raise Failed(answer["error"].strip())
        return answer

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def last_line(error) -> str:
    return str(error).splitlines()[-1]


def say(text: str) -> None:
    print(text, flush=True)


# --------------------------------------------------------------------------------------------------
# How much to run, and what it says about the whole grid
# --------------------------------------------------------------------------------------------------
def rows_in_budget(per_cell: float, fixed: float, shape: tuple, budget: float, max_rows: int | None) -> int | None:
    """How many rows fit the time budget; None for all of them."""
    if max_rows is not None:
        return max_rows
    if fixed + per_cell * math.prod(shape) <= 1.2 * budget:  # nearly fits: finish the grid instead of extrapolating
        return None
    return max(1, int((budget - fixed) / (per_cell * shape[-1])))


def seconds_for_all(answer: dict, cells_run: int, cells: int) -> float:
    """Time for the whole grid: one-off work once, the rest in proportion to the cells."""
    return answer["fixed_s"] + (answer["wall_s"] - answer["fixed_s"]) * cells / cells_run


def choose_variant(worker: Worker, workload: str, shape: tuple, args) -> dict:
    """Time every variant on a few cells, twice and in turns, and keep the one with the lowest time per cell.

    A variant that needs more memory than there is drops out.
    """
    variants = worker.variants()
    if worker.about["always_full"]:
        return {"variant": variants[0], "per_cell_s": 0.0, "fixed_s": 0.0, "tried_s_per_cell": {}}
    cells = max(8, *args.batch_sizes)  # at least one full batch of every size
    rows = some_rows(workload, shape, math.ceil(cells / shape[-1])).rows
    times: dict = {v: [] for v in variants}
    fixed = []
    for _ in range(1 if args.smoke else 2):
        for v in list(times):
            try:
                answer = worker.sweep(v, Work(workload, shape, rows, limit=cells))
            except Failed as error:
                if "out of memory" not in str(error).lower() or len(times) == 1:
                    raise
                del times[v]
                continue
            times[v].append((answer["wall_s"] - answer["fixed_s"]) / cells)
            fixed.append(answer["fixed_s"])
    best = min(times, key=lambda v: min(times[v]))
    return {"variant": best, "per_cell_s": min(times[best]), "fixed_s": min(fixed), "tried_s_per_cell": times}


# --------------------------------------------------------------------------------------------------
# Agreement
# --------------------------------------------------------------------------------------------------
def decode(values: str, prompts: int) -> list:
    flat = array("f", base64.b64decode(values))
    return [flat[i : i + prompts] for i in range(0, len(flat), prompts)]


def disagreement(a: dict, b: dict) -> tuple:
    """Largest absolute difference over the cells both have, and how many those are."""
    common = a.keys() & b.keys()
    return max(abs(x - y) for c in common for x, y in zip(a[c], b[c], strict=True)), len(common)


# --------------------------------------------------------------------------------------------------
# The benchmark
# --------------------------------------------------------------------------------------------------
def run_workload(workload: str, workers: dict, chosen: dict, inputs: dict, reference: dict, args) -> list:
    """``reference`` keeps the values of the reference for contenders that run after it."""
    shape = grid_shape(workload, inputs["n_layers"], inputs["n_heads"], inputs["token_length"])
    cells = math.prod(shape)
    same = {"model": inputs["model"], "workload": workload, "grid": shape, "cells": cells}
    results = {name: {**same, "contender": name, "variant": chosen[name]["variant"], "rounds": []} for name in workers}
    cost = {name: (chosen[name]["per_cell_s"], chosen[name]["fixed_s"]) for name in workers}
    work: dict = {}
    grids: dict = {}
    alive = list(workers)
    for r in range(args.rounds + 1):  # round 0 warms up and is not counted
        first = r % max(1, len(alive))
        for turn, name in enumerate(alive[first:] + alive[:first]):
            worker, result = workers[name], results[name]
            if r <= 1:  # set the amount of work again after the warm-up, which measured the cost on this workload
                budget = math.inf if worker.about["always_full"] else args.budget
                work[name] = some_rows(workload, shape, rows_in_budget(*cost[name], shape, budget, args.max_rows))
            try:
                answer = worker.sweep(result["variant"], work[name], measure_memory=r == 0)
            except Failed as error:
                result["failed"] = str(error)
                alive.remove(name)
                say(f"    {name} failed: {last_line(error)}")
                continue
            if answer["major_faults"] > 100:
                say(f"    warning: too little memory, {name} had to read {answer['major_faults']} pages from disk")
            values = dict(zip(work[name].cells(), decode(answer.pop("values"), len(inputs["clean"])), strict=True))
            for key in ("plan", "memory_mb"):
                if key in answer:
                    result[key] = answer.pop(key)
            whole = seconds_for_all(answer, len(values), cells)
            timing = {"round": r, "warm_up": r == 0, "turn": turn, "cells_run": len(values), "sweep_s": whole}
            result["rounds"].append({**timing, **answer, "load_average": os.getloadavg()[0]})
            result |= {"cells_run": len(values), "extrapolated": len(values) < cells}
            if r == 0:
                cost[name] = ((answer["wall_s"] - answer["fixed_s"]) / len(values), answer["fixed_s"])
            elif name not in grids:
                grids[name], result["change_between_rounds"] = values, 0.0
            else:
                result["change_between_rounds"] = max(result["change_between_rounds"], disagreement(values, grids[name])[0])
        took = ", ".join(f"{name} {results[name]['rounds'][-1]['sweep_s']:.1f} s" for name in alive)
        say(f"    {f'round {r}' if r else 'warm-up'}: {took}")

    if REFERENCE in grids:
        reference[workload] = grids[REFERENCE]
    for name, grid in grids.items():
        timed = [x["sweep_s"] for x in results[name]["rounds"] if not x["warm_up"]]
        results[name]["seconds"] = {"median": statistics.median(timed), "min": min(timed), "max": max(timed)}
        results[name]["largest_value"] = max(abs(x) for row in grid.values() for x in row)
        if name != REFERENCE and workload in reference:
            worst, compared = disagreement(grid, reference[workload])
            ok = worst <= TOLERANCE.get(args.dtype, 0.5)
            results[name]["agreement"] = {"cells_compared": compared, "max_abs_difference": worst, "ok": ok}
    return list(results.values())


def prepare(model: str, folder: str, args) -> dict:
    command = [args.python, str(HERE / "prepare.py"), "--model", model, "--out", folder]
    command += ["--prompts", str(args.prompts), "--counterfactual", args.counterfactual, "--dtype", args.dtype]
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"could not prepare the inputs:\n{done.stderr[-2000:]}")
    return json.loads((Path(folder) / "inputs.json").read_text())


def run_model(model: str, args, report: dict, save) -> None:
    say(model)
    with tempfile.TemporaryDirectory(prefix="conewise-sweeps-", dir=args.scratch) as folder:
        inputs = prepare(model, folder, args)
        report["inputs"][model] = {k: v for k, v in inputs.items() if k not in ("weights", "clean", "corrupt")}
        report["contenders"][model] = {}
        reference: dict = {}
        for group in [[name] for name in args.contenders] if args.one_at_a_time else [args.contenders]:
            run_group(group, model, inputs, folder, reference, args, report, save)


def run_group(names: list, model: str, inputs: dict, folder: str, reference: dict, args, report: dict, save) -> None:
    """Contenders that are in memory together and take turns."""
    workers: dict = {}
    about = report["contenders"][model]
    first = args.workloads[0]
    shape = grid_shape(first, inputs["n_layers"], inputs["n_heads"], inputs["token_length"])
    try:
        for name in names:
            about[name] = {"interpreter": args.interpreter.get(name, args.python)}
            try:
                workers[name] = Worker(name, about[name]["interpreter"], Path(folder) / "inputs.json", args)
                about[name] |= workers[name].about
            except Failed as error:
                about[name]["failed"] = str(error)
                say(f"  {name} could not start: {last_line(error)}")
        chosen = {}
        for name in list(workers):
            try:
                chosen[name] = about[name]["tuning"] = choose_variant(workers[name], first, shape, args)
            except Failed as error:
                about[name]["failed"] = str(error)
                say(f"  {name} failed while choosing a variant: {last_line(error)}")
                workers.pop(name).stop()
                continue
            per_cell = f", {1e3 * chosen[name]['per_cell_s']:.0f} ms per cell" if chosen[name]["per_cell_s"] else ""
            say(f"  {name}: {chosen[name]['variant']}{per_cell}")
        for workload in args.workloads if workers else ():
            say(f"  {workload}: {WORKLOADS[workload][2]}")
            report["results"] += run_workload(workload, workers, chosen, inputs, reference, args)
            save()
    finally:
        for worker in workers.values():
            worker.stop()


def machine(threads: int) -> dict:
    lines = Path("/proc/cpuinfo").read_text().splitlines()
    cpu = next((line.partition(":")[2].strip() for line in lines if line.startswith("model name")), platform.processor())
    memory = int(Path("/proc/meminfo").read_text().split()[1]) / 2**20
    return {
        "cpu": cpu,
        "cores": os.cpu_count(),
        "threads": threads,
        "memory_gb": round(memory, 1),
        "platform": platform.platform(),
        "load_average": os.getloadavg()[0],
    }


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add = ap.add_argument
    add("--models", nargs="+", help=f"{', '.join(MODELS)}, or a Hugging Face id with the same layout (default: gpt2 qwen)")
    add("--workloads", nargs="+", default=list(WORKLOADS), choices=list(WORKLOADS))
    add("--contenders", nargs="+", default=list(CONTENDERS), choices=CONTENDERS)
    add("--prompts", type=int, help="prompts per sweep, all with the same number of tokens (default 8)")
    add("--rounds", type=int, help="timed rounds, after one warm-up round (default 5)")
    add("--budget", type=float, default=30, metavar="S",
        help="seconds per contender, workload and round (default 30); longer sweeps are extrapolated")  # fmt: skip
    add("--batch-sizes", type=int, nargs="+", metavar="N",
        help="cells per forward pass to try (default 4 8 16, on a GPU 16 64 256)")  # fmt: skip
    add("--max-rows", type=int, metavar="N", help="run only this many rows of every grid, in every contender")
    add("--counterfactual", default="s2_io_flip_counterfactual", help="column of mib-bench/ioi with the corrupt prompts")
    add("--device", default="cpu", help="cpu (default) or cuda")
    add("--dtype", default="float32", choices=("float32", "bfloat16", "float16"), help="number format of the model")
    add("--one-at-a-time", action="store_true",
        help="start a contender only when the one before it is done, for models that fit in memory once")  # fmt: skip
    add("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS") or os.cpu_count()),
        help="default: OMP_NUM_THREADS if it is set, else all cores")  # fmt: skip
    add("--python", default=sys.executable, help="interpreter for all contenders")
    add("--interpreter", nargs="*", default=[], metavar="NAME=PATH", help="another interpreter for one contender")
    add("--scratch", help="folder for a temporary copy of the weights (default: the system's temporary folder)")
    add("--timeout", type=float, default=3600, metavar="S", help="give up on a contender after this long without an answer")
    add("--out", type=Path, default=Path("results.json"))
    add("--smoke", action="store_true", help="a very small run that only checks that everything works")
    args = ap.parse_args(argv)
    sizes = [4, 8, 16] if args.device == "cpu" else [16, 64, 256]
    usual = {"models": ["gpt2", "qwen"], "prompts": 8, "rounds": 5, "batch_sizes": sizes, "max_rows": None}
    small = {"models": ["gpt2"], "prompts": 2, "rounds": 1, "batch_sizes": [4], "max_rows": 1}
    for key, value in (small if args.smoke else usual).items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    args.models = [MODELS.get(m, m) for m in args.models]
    args.interpreter = dict(item.split("=", 1) for item in args.interpreter)
    return args


def main() -> None:
    args = parse()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))  # so that workers and temporary weights are cleaned up
    started = time.time()
    report = {
        "schema": 1,
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": sys.argv,
        "settings": {k: v for k, v in vars(args).items() if k not in ("out", "scratch")},
        "machine": machine(args.threads),
        "inputs": {},
        "contenders": {},
        "results": [],
    }
    load = report["machine"]["load_average"]
    if load > 0.3 * os.cpu_count():
        say(f"warning: the machine is busy (load average {load:.1f}), so the timings will not be reliable")

    def save():
        report["minutes"] = round((time.time() - started) / 60, 1)
        args.out.write_text(json.dumps(report, indent=1))

    save()
    for model in args.models:
        run_model(model, args, report, save)
    save()
    say(f"\nraw results in {args.out}, {report['minutes']} minutes\n\n{table.render(report)}")


if __name__ == "__main__":
    main()
