"""The ``conewise`` command: sweeps, sandbox, capsules and the MCP server from a shell.

Every command returns an exit status, its results as data and the same as text; :func:`main` prints one of
the two.  Exit status 0 means done, 1 that code failed or results differ, 2 wrong usage or a machine that
cannot do it.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import re
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional, Union

from . import __version__, capsule
from ._names import HEAD_SITES, SITES, ToolError
from .sandbox import Limits, SandboxError, WarmSandbox, open_doors, plain_data, probe

# torch and transformers take seconds to import, so commands import what needs them when they run.

Outcome = tuple[int, Any, str]  # exit status, data for --json, text


# --------------------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------------------
def _sweep(args: argparse.Namespace) -> Outcome:
    from .mcp import Session, grid_data, grid_table

    if args.heads and args.site not in HEAD_SITES:
        raise ValueError(f"--heads needs a site with heads: {', '.join(HEAD_SITES)}")
    with tempfile.TemporaryDirectory() as tmp, contextlib.closing(Session(tmp, device=args.device)) as session:
        _, about = session.load_model(args.model, args.dtype)
        text, pair = session.make_pair(args.clean, args.corrupt, args.answer, args.foil, args.bos)
        where = {"positions": args.positions, "layers": args.layers, "units": args.heads}
        where = {k: v for k, v in where.items() if v is not None}
        pick = session.scope[pair["pair_id"]]
        session.check_places(pair["pair_id"], args.site, args.positions or "all", args.layers, args.heads)
        if args.command == "patch":
            grid = session.m.patch(pick, args.site, direction=args.direction, **where)
        else:
            grid = session.m.ablate(pick, args.site, args.value, **where)
    plan = {"work": grid.plan.work, "naive_work": grid.plan.naive_work, "layer_calls": grid.plan.layer_calls}
    data = {"model": about, "pair": pair} | grid_data(grid) | {"top": grid.top(args.top), "plan": plan}
    return 0, data, "\n\n".join([text, grid_table(grid, args.top, pair["tokens"]), grid.plan.explain()])


def _serve(args: argparse.Namespace) -> Outcome:
    from .mcp import Session, serve

    limits = Limits(memory_mb=args.memory_mb, output_bytes=6000)
    serve(Session(args.workspace, device=args.device, strict=args.strict, limits=limits))
    return 0, None, ""


def _box(args: argparse.Namespace) -> Outcome:
    sources = [sys.stdin.read() if f == "-" else Path(f).read_text(encoding="utf-8") for f in args.files]
    setup, token = "", {}
    if args.model:
        setup = f"import torch\nimport conewise as cw\nm = cw.load({args.model!r}, dtype={args.dtype!r})"
        token = {k: os.environ[k] for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") if k in os.environ}
    limits = Limits(seconds=args.timeout, memory_mb=args.memory_mb, threads=args.threads)
    runs, text = [], []
    with WarmSandbox(setup, limits, args.strict, workdir=args.out, setup_env=token) as box:
        for name, source in zip(args.files, sources, strict=True):
            r = box.run(source, data={} if name == "-" else {"__file__": str(Path(name).resolve())})
            runs.append({"file": name, **asdict(r)})
            for door in open_doors(r.isolation):
                print(f"[{name}: NOT confined, {door}]", file=sys.stderr)
            if r.files and not args.out:
                print(f"[{name}: wrote {len(r.files)} file(s), deleted at the end; --out FOLDER keeps them]", file=sys.stderr)
            if args.json:
                continue
            sys.stderr.write(r.stderr)
            text += [f"== {name}"] if len(sources) > 1 else []
            text += [r.stdout.rstrip("\n")] if r.stdout else []
            text += [f"result = {json.dumps(plain_data(r.value))}"] if r.value is not None else []
            text += [f"wrote {f}" for f in r.files] if args.out else []
            print(f"[{name}: {r.exit}, started in {r.startup_ms:.0f} ms, ran {r.seconds:.2f} s]", file=sys.stderr)
        about = {"ok": all(r["ok"] for r in runs), "warm_seconds": box.warm_seconds, "runs": runs}
    return 0 if about["ok"] else 1, about, "\n".join(text)


def _pack(args: argparse.Namespace) -> Outcome:
    manifest = capsule.pack(args.source, args.out, run=args.run, title=args.title)
    for model in manifest["models"]:
        if model["revision"] is None:
            print(f"note: {model['id']} is not from the Hugging Face Hub; the capsule needs it at this path", file=sys.stderr)
    size = Path(args.out).stat().st_size
    about = {"path": args.out, "bytes": size} | {k: v for k, v in manifest.items() if k != "sha256"}
    return 0, about, f"wrote {args.out} ({size / 1024:.0f} KB): {manifest['title']}"


def _show(args: argparse.Namespace) -> Outcome:
    about = capsule.show(args.file)
    if args.code:
        parts = about["code"]
        text = parts["experiment.py"] if len(parts) == 1 else "\n".join(f"# ==== {n}\n{c}" for n, c in parts.items())
        return 0, about, _printable(text)
    lines = [about["title"], f"made {about['created']} on {about['platform']}"]
    lines.append("with " + ", ".join(f"{k} {v}" for k, v in about["versions"].items()))
    lines += [f"model {m['id']}" + (f" at {m['revision']}" if m["revision"] else "") for m in about["models"]]
    lines += ["", *(f"{size:>12,}  {name}" for name, size in about["files"].items()), ""]
    if about["unknown"]:
        yours = f"conewise {about['versions'].get('conewise')}, and you have {__version__}"
        lines += [f"WARNING: these files run as well and are not those of the conewise that you have (made with {yours}):",
                  *(f"  {n}" for n in about["unknown"]), ""]  # fmt: skip
    lines.append("no results" if about["results"] is None else "results")
    for key, value in (about["results"] or {}).items():
        text = json.dumps(value)
        lines.append(f"  {key}: {text if len(text) <= 160 else text[:160] + ' ...'}")
    lines.append("(--code prints all code that is not part of your conewise, --json everything)")
    return 0, about, _printable("\n".join(lines))


def _run(args: argparse.Namespace) -> Outcome:
    with tempfile.TemporaryDirectory() as tmp:
        results = capsule.run(args.file, args.out or Path(tmp, "run"))
    return 0, results, json.dumps(results, indent=1)


def _verify(args: argparse.Namespace) -> Outcome:
    outcome = capsule.verify(args.file, args.rtol, args.atol)
    return 0 if outcome.ok else 1, {"ok": outcome.ok, **asdict(outcome)}, str(outcome)


def _doctor(args: argparse.Namespace) -> Outcome:
    import torch

    flags = ""
    with contextlib.suppress(OSError):
        cpu = Path("/proc/cpuinfo").read_text()
        flags = (re.search(r"^(?:flags|Features)\s*:(.*)$", cpu, re.M) or [""] * 2)[1]
    wanted = r"avx2|avx512f|avx512_\w+|avx_vnni|amx_\w+|asimd|sve2?|i8mm|bf16|sme"
    devices = ["cpu"] + [f"cuda:{i} {torch.cuda.get_device_name(i)}" for i in range(torch.cuda.device_count())]
    devices += ["mps"] if torch.backends.mps.is_available() else []
    about = {
        "versions": capsule.versions(),
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "cpu": {"count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
                "torch_uses": torch.backends.cpu.get_cpu_capability(),
                "features": [f for f in flags.split() if re.fullmatch(wanted, f)]},
        "devices": devices,
        "sandbox": probe(),
    }  # fmt: skip
    box = about["sandbox"]
    lines = [", ".join(f"{k} {v}" for k, v in about["versions"].items()), about["platform"], "devices: " + ", ".join(devices)]
    lines.append("cpu: {count} cores, torch uses {torch_threads} threads and {torch_uses}; has ".format(**about["cpu"]))
    lines[-1] += " ".join(about["cpu"]["features"]) or "no vector extension that we know of"
    lines.append("sandbox: " + ("ready" if box["strict"] else "NOT able to confine code, so it needs --no-strict here"))
    for key in ("network", "filesystem", "processes", "privileges"):
        lines.append(f"  {key:<11} {', '.join(box.get(key) or ['not confined'])}")
    lines += [f"  without {k}: {v}" for k, v in box["missing"].items()]
    return 0, about, "\n".join(lines)


def _printable(text: str) -> str:
    """Without control characters: a capsule may come from anybody, and this goes to a terminal."""
    # Characters that nobody sees, or that change the order in which a terminal shows the others.
    invisible = r"[\u00ad\u061c\u180e\u200b-\u200f\u2028-\u202e\u2060-\u206f\ufeff\U000e0000-\U000e007f]"
    text = re.sub(invisible, lambda m: f"<U+{ord(m[0]):04X}>", text)
    return re.sub(r"[^\n\t\x20-\x7e\xa0-\U0010ffff]", "?", text)


# --------------------------------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------------------------------
def _indices(text: str) -> list[int]:
    """``0-3,7`` as a list."""
    out: list[int] = []
    for part in text.split(","):
        low, dash, high = part.partition("-")
        if not low.isdigit() or (dash and not high.isdigit()) or (dash and int(high) < int(low)):
            raise argparse.ArgumentTypeError(f"{text!r} is not a list such as 0-3,7")
        out += range(int(low), int(high or low) + 1)
    return out


def _seconds(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = 0.0
    if not 0 < value <= 1e8:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of seconds")
    return value


def _count(text: str) -> int:
    if not text.isdigit() or not int(text):
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number from 1 on")
    return int(text)


def _positions(text: str) -> Union[str, list[int]]:
    return text if text in ("each", "all") else _indices(text)


def _value(text: str) -> Union[str, float]:
    if text in ("zero", "mean"):
        return text
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not zero, mean or a number") from None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="conewise", description="Causal experiments on transformer language models.",
                                     epilog="Exit status: 0 done, 1 code failed or results differ, 2 wrong usage.")  # fmt: skip
    parser.add_argument("--version", action="version", version=f"conewise {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name: str, func, help: str, as_json: bool = True) -> argparse.ArgumentParser:
        p = commands.add_parser(name, help=help, description=help[0].upper() + help[1:] + ".")
        p.set_defaults(func=func, json=False)
        if as_json:
            p.add_argument("--json", action="store_true", help="print one line of JSON")
        return p

    def model_options(p: argparse.ArgumentParser, required: bool) -> None:
        p.add_argument("--model", required=required, help="Hugging Face id or local folder")
        p.add_argument("--dtype", default="auto", choices=("auto", "float32", "bfloat16", "float16"))

    for name, what in (("patch", "copy activations from one run into another"), ("ablate", "remove activations")):
        p = command(name, _sweep, f"{what}, one place at a time, and rank the effects")
        model_options(p, required=True)
        p.add_argument("--device", help="such as cuda (default: cpu)")
        p.add_argument("--clean", required=True, nargs="+", metavar="PROMPT", help="prompts for which --answer is right")
        p.add_argument("--corrupt", required=True, nargs="+", metavar="PROMPT", help="the same with one detail changed")
        p.add_argument("--answer", required=True, help="next token after --clean, mostly with a space: ' Mary'")
        p.add_argument("--foil", required=True, help="next token after --corrupt")
        p.add_argument("--site", default="resid_pre" if name == "patch" else "z", choices=SITES, help="default: %(default)s")
        p.add_argument("--layers", type=_indices, help="such as 0-3,7 (default: every layer)")
        p.add_argument("--heads", type=_indices, help="such as 0-3,7 (default: every head)")
        default = "each, but all for sites with heads" if name == "patch" else "all"
        p.add_argument("--positions", type=_positions, help=f"each, all, or a list such as 0-3,7 (default: {default})")
        p.add_argument("--bos", action=argparse.BooleanOptionalAction, help="force or forbid a start token")
        p.add_argument("--top", type=_count, default=10, help="rows to print (default: %(default)s)")
        if name == "patch":
            p.add_argument("--direction", default="denoise", choices=("denoise", "noise"), help="default: %(default)s")
        else:
            p.add_argument("--value", type=_value, default="zero", help="zero, mean or a number (default: %(default)s)")

    p = command("serve", _serve, "answer an agent over the Model Context Protocol on stdin and stdout", as_json=False)
    p.add_argument("--workspace", help="folder for results (default: a new temporary one)")
    p.add_argument("--device", help="such as cuda (default: cpu); run_python always uses the CPU")
    box = command("box", _box, "run Python files in the sandbox, each in a fresh copy of one warm process")
    model_options(box, required=False)
    box.add_argument("files", nargs="+", metavar="FILE", help="Python file, or - for stdin; with --model, m is the model")
    box.add_argument("--out", help="keep the files that the code writes in this folder")
    box.add_argument("--timeout", type=_seconds, default=60.0, help="seconds for each file (default: %(default)s)")
    box.add_argument("--threads", type=int, help="torch threads (default: OMP_NUM_THREADS or all cores)")
    for each in (p, box):
        each.add_argument("--memory-mb", type=int, default=4096, help="memory on top of the model (default: %(default)s)")
        each.add_argument("--no-strict", dest="strict", action="store_false", help="run even if code cannot be confined")

    p = command("pack", _pack, "write an experiment, its results and conewise itself into one file")
    p.add_argument("source", help="script that defines main(cw), or folder with experiment.py and inputs/")
    p.add_argument("out", help="file to write, such as ioi.cone")
    p.add_argument("--title")
    p.add_argument("--no-run", dest="run", action="store_false", help="do not run it; take results.json from the folder")
    p = command("show", _show, "say what is in a capsule, without running it")
    p.add_argument("file")
    p.add_argument("--code", action="store_true", help="print the script and all other code that is not part of your conewise")
    p = command("run", _run, "run a capsule with the conewise inside it and print its results")
    p.add_argument("file")
    p.add_argument("--out", help="unpack to this new folder and keep it")
    p = command("verify", _verify, "run a capsule and compare with the results of its author")
    p.add_argument("file")
    p.add_argument("--rtol", type=float, default=1e-3, help="relative tolerance (default: %(default)s)")
    p.add_argument("--atol", type=float, default=1e-4, help="absolute tolerance (default: %(default)s)")
    command("doctor", _doctor, "report versions, devices, CPU features and what the sandbox can do here")

    try:
        from .bench import add_parser
    except ImportError:
        pass  # this installation has no benchmarks
    else:
        add_parser(commands)  # its parser sets `func` to a function that takes the arguments and returns an Outcome
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    try:
        with contextlib.redirect_stdout(sys.stderr):  # what libraries print does not belong to the results
            status, data, text = args.func(args)
    except (ToolError, SandboxError, ValueError, OSError) as e:
        print(f"conewise {args.command}: {e}", file=sys.stderr)
        return 1 if isinstance(e, capsule.ExperimentFailed) else 2
    except KeyboardInterrupt:
        return 130
    try:
        if getattr(args, "json", False):
            print(json.dumps(plain_data(data)))
        elif text:
            print(text)
        sys.stdout.flush()
    except BrokenPipeError:  # `| head` has seen enough
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    return status


if __name__ == "__main__":
    sys.exit(main())
