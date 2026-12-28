"""One contender in a process of its own: load the model once, then run sweeps when told to.

Started by ``run.py``.  Requests are JSON lines on stdin, answers JSON lines on stdout; whatever a library
prints goes to stderr.  Between requests the process sleeps, so it takes no time from the others.
"""

from __future__ import annotations

import base64
import ctypes
import gc
import json
import os
import resource
import subprocess
import sys
import time
import traceback
from importlib import metadata
from importlib.util import find_spec
from pathlib import Path

ANSWERS = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)
REPO = Path(__file__).resolve().parents[2]


def send(answer: dict) -> None:
    ANSWERS.write(json.dumps(answer) + "\n")
    ANSWERS.flush()


def memory_mb() -> dict:
    lines = Path("/proc/self/status").read_text().splitlines()
    fields = {k: v for k, _, v in (line.partition(":") for line in lines)}
    return {k: int(fields[k].split()[0]) / 1024 for k in ("VmRSS", "VmHWM", "RssAnon", "RssFile")}


def forget_peak_memory() -> None:
    """Give freed memory back and make the kernel's peak counter start from the current size."""
    ctypes.CDLL(None).malloc_trim(0)
    Path("/proc/self/clear_refs").write_text("5")


def versions(contender) -> dict:
    found = {"python": sys.version.split()[0]}
    for package in ("torch", *contender.packages):
        found[package] = metadata.version(package)
    if "conewise" in sys.modules:
        git = lambda *a: subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
        changed = " with local changes" if git("status", "--porcelain", "--", "src") else ""
        found["conewise"] = f"{sys.modules['conewise'].__version__} (git {git('rev-parse', '--short', 'HEAD') or '?'}{changed})"
    return found


def sweep(run, work, measure_memory: bool, gpu: bool) -> dict:
    import torch
    from contenders import Clock

    gc.collect()
    if gpu:
        torch.cuda.empty_cache()
    if measure_memory:
        forget_peak_memory()
        idle = memory_mb()
        if gpu:
            torch.cuda.reset_peak_memory_stats()
            on_gpu = torch.cuda.memory_allocated()
    before = resource.getrusage(resource.RUSAGE_SELF)
    clock = Clock(torch.cuda.synchronize if gpu else None)
    values = run(work, clock)
    wall = clock.now() - clock.start
    after = resource.getrusage(resource.RUSAGE_SELF)
    answer = {
        "wall_s": wall,
        "fixed_s": clock.fixed,
        "cpu_s": after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime,
        "major_faults": after.ru_majflt - before.ru_majflt,
        "values": base64.b64encode(values.float().cpu().contiguous().numpy().tobytes()).decode(),
    }
    if measure_memory:
        # Weights are shared, file-backed pages.  The kernel drops and maps them as it likes, so they do not count.
        now = memory_mb()
        extra = now["VmHWM"] - idle["VmRSS"] - max(0, now["RssFile"] - idle["RssFile"])
        if gpu:
            extra = (torch.cuda.max_memory_allocated() - on_gpu) / 2**20
        answer["memory_mb"] = {"idle_private": idle["RssAnon"], "sweep_extra": max(0, extra), "peak_rss": now["VmHWM"]}
    if gpu:  # the others need the memory while this one sleeps
        del values
        torch.cuda.empty_cache()
    return answer


def main() -> None:
    name, inputs, threads = sys.argv[1], json.loads(Path(sys.argv[2]).read_text()), int(sys.argv[3])
    device, dtype = sys.argv[4:6]

    import torch

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if name == "conewise" and find_spec("conewise") is None:  # not installed in this environment: use the checkout
        sys.path.append(str(REPO / "src"))
    from contenders import Data, create
    from grids import Work

    ids = {k: torch.tensor(inputs[k], device=device) for k in ("clean", "corrupt", "answer", "foil")}
    start = time.perf_counter()
    hf = AutoModelForCausalLM.from_pretrained(inputs["weights"], dtype=getattr(torch, dtype)).eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(inputs["model"])
    loaded = time.perf_counter()
    contender = create(name, hf, tokenizer, Data(model=inputs["model"], **ids))
    send({
        "versions": versions(contender),
        "always_full": contender.always_full,
        "load_s": loaded - start,
        "setup_s": time.perf_counter() - loaded,
        "threads": torch.get_num_threads(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "gpu": torch.cuda.get_device_name() if device != "cpu" else None,
    })  # fmt: skip

    for line in sys.stdin:
        ask = json.loads(line)
        try:
            runs = contender.variants(ask["batch_sizes"])
            if ask["do"] == "list variants":
                send({"variants": list(runs)})
                continue
            work = Work(ask["workload"], tuple(ask["shape"]), tuple(map(tuple, ask["rows"])), ask.get("limit"))
            answer = sweep(runs[ask["variant"]], work, ask.get("memory", False), device != "cpu")
            plan = getattr(contender, "plan", None)
            if plan is not None:  # conewise says how much work it avoided
                counts = ("n_cells", "n_examples", "no_op", "dead", "naive_work", "work")
                answer["plan"] = {k: int(getattr(plan, k)) for k in counts}
            send(answer)
        except Exception:
            send({"error": traceback.format_exc(limit=-6)})


if __name__ == "__main__":
    main()
