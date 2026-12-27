"""An experiment as one portable file.

A ``.cone`` file is a zip archive with everything needed to run an experiment again somewhere else: the
script, its inputs, the results its author got, and the source of conewise itself.  Python runs it as it is::

    python experiment.cone            # needs torch and transformers, and nothing else

The script defines ``main(cw)``, which gets the conewise module, may read files below ``inputs/`` and returns
a dictionary of results.  Load models with ``cw.load``: the capsule then records their exact revision, and
loads that revision again.

Checksums protect against damage, not against a malicious author: running a capsule runs its code with your
rights.  :func:`show` looks inside without running anything.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import datetime
import hashlib
import importlib
import io
import json
import math
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib
from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Optional, Union

# `python x.cone` loads this file straight from the archive, before the package around it can be imported.
# It must not import anything from conewise, or torch, at the top.

FORMAT = 1
MAX_BYTES, MAX_FILES, MAX_TEXT = 2 << 30, 10_000, 64 << 20  # MAX_TEXT: what is read into memory at once
AnyPath = Union[str, Path]

_MAIN = '''"""Runs this capsule: python FILE.cone [--out FOLDER] [--verify]"""

import sys

sys.path.insert(0, sys.path[0] + "/conewise")  # capsule.py alone, without importing the package around it
import capsule  # noqa: E402

del sys.path[0]
sys.exit(capsule.main(sys.path[0]))
'''


class CapsuleError(ValueError):
    """The file is not a sound capsule, or the experiment cannot be packed or run."""


class ExperimentFailed(CapsuleError):
    """The code of the experiment raised an exception or ended the process."""


# --------------------------------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------------------------------
def pack(source: AnyPath, out: AnyPath, run: bool = True, *, title: Optional[str] = None, models: Sequence[dict] = ()) -> dict:
    """Write a capsule and return its manifest.

    ``source`` is a script that defines ``main(cw)``, or a folder with such a script named ``experiment.py``
    and, if needed, a folder ``inputs``.  With ``run`` the packed copy is run once in a new process, so that a
    capsule which exists is known to work, and the results are stored in it.  Without ``run`` they are taken
    from ``results.json`` in the folder, if there is one, and ``models`` says which models were used.
    """
    source, out = Path(source), Path(out)
    script = source / "experiment.py" if source.is_dir() else source
    if not out.name or out.is_dir() or not os.access(out.parent, os.W_OK):  # before an experiment that may take hours
        raise CapsuleError(f"cannot write {out}: give the name of a file in a folder that exists and that you may write to")
    if out.exists() and not _is_capsule(out):
        raise CapsuleError(f"{out} exists and is not a capsule; choose another name")
    members: dict[str, Union[bytes, Path]] = {"__main__.py": _MAIN.encode(), "experiment.py": script, **_own_source()}
    doc = _check_script(script)
    if source.is_dir():
        for p in sorted((source / "inputs").rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                members[p.relative_to(source).as_posix()] = p
    manifest = {
        "format": FORMAT,
        "title": title or doc or source.resolve().stem,
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "versions": versions(),
        "platform": f"{platform.system()} {platform.machine()}",
        "models": list(models),
    }
    if run:
        with tempfile.TemporaryDirectory(prefix="conewise-pack-") as tmp:
            _write(Path(tmp, "trial.cone"), members, manifest)
            record = _launch(extract(Path(tmp, "trial.cone"), Path(tmp, "run")))
        members["results.json"] = json.dumps(record["results"], indent=1).encode()
        manifest |= {"models": record["models"], "seconds": record["seconds"]}
    elif source.is_dir() and (source / "results.json").is_file():
        try:
            results = json.loads((source / "results.json").read_text(encoding="utf-8"), parse_constant=str)
        except ValueError as e:
            raise CapsuleError(f"results.json is not JSON: {e}") from None
        if not isinstance(results, dict):
            raise CapsuleError("results.json must hold a dictionary")
        members["results.json"] = json.dumps(results, indent=1).encode()
    _write(out, members, manifest)
    return manifest


def _is_capsule(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            return "manifest.json" in z.namelist()
    except (OSError, zipfile.BadZipFile):
        return False


def _check_script(script: Path) -> str:
    """Make sure that the script can be an experiment; returns the first line of its docstring."""
    if not script.is_file():
        raise CapsuleError(f"there is no {script}")
    try:
        tree = ast.parse(script.read_text(encoding="utf-8"))
    except SyntaxError as e:
        raise CapsuleError(f"{script.name} is not valid Python: {e}") from None
    if not any(isinstance(node, ast.FunctionDef) and node.name == "main" and node.args.args for node in tree.body):
        raise CapsuleError(f"{script.name} must define main(cw), which returns a dictionary of results")
    return (ast.get_docstring(tree) or "").partition("\n")[0]


def _own_source() -> dict[str, Union[bytes, Path]]:
    here = Path(__file__).resolve().parent
    files: dict[str, Union[bytes, Path]] = {
        f"conewise/{p.relative_to(here).as_posix()}": p for p in sorted(here.rglob("*.py")) if "__pycache__" not in p.parts
    }
    # The license goes along: from an unpacked capsule, a checkout, or an installed package.
    places = [here / "LICENSE"] + ([here.parents[1] / "LICENSE"] if here.parent.name == "src" else [])
    found: list[Union[bytes, Path]] = [p for p in places if p.is_file()]
    if not found:
        with contextlib.suppress(metadata.PackageNotFoundError):
            text = metadata.distribution("conewise").read_text("licenses/LICENSE")
            found += [text.encode()] if text else []
    return files | ({"conewise/LICENSE": found[0]} if found else {})


def versions() -> dict[str, str]:
    """What results may depend on: Python, conewise, torch and transformers."""
    out = {"python": platform.python_version(), "conewise": importlib.import_module("conewise").__version__}
    for name in ("torch", "transformers"):
        with contextlib.suppress(metadata.PackageNotFoundError):
            out[name] = metadata.version(name)
    return out


def _write(out: Path, members: dict[str, Union[bytes, Path]], manifest: dict) -> None:
    hashes, size, folded = {}, 0, {}
    for name in members:
        if folded.setdefault(name.casefold(), name) != name:
            raise CapsuleError(f"refused: {folded[name.casefold()]!r} and {name!r} are the same file on macOS and Windows")
    partial = out.with_name(out.name + ".part")
    try:
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as z:
            for name, content in members.items():
                _check_entry(zipfile.ZipInfo(name))  # or nobody could open it
                digest = hashlib.sha256()
                with open(content, "rb") if isinstance(content, Path) else io.BytesIO(content) as src, z.open(name, "w") as dst:
                    while chunk := src.read(1 << 20):
                        digest.update(chunk)
                        dst.write(chunk)
                        size += len(chunk)
                hashes[name] = digest.hexdigest()
                if name in ("experiment.py", "results.json") and z.getinfo(name).file_size > MAX_TEXT:
                    raise CapsuleError(f"{name} is larger than {MAX_TEXT >> 20} MB; let the script write large arrays to files")
                if size > MAX_BYTES or len(hashes) >= MAX_FILES:
                    raise CapsuleError(f"a capsule holds at most {MAX_BYTES >> 30} GB in {MAX_FILES:,} files")
            z.writestr("manifest.json", json.dumps(manifest | {"sha256": hashes}, indent=1))
        os.replace(partial, out)
    finally:
        partial.unlink(missing_ok=True)


# --------------------------------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def _opened(path: AnyPath) -> Iterator[tuple[zipfile.ZipFile, dict]]:
    """An archive whose table of contents is sound, and its manifest."""
    try:
        with zipfile.ZipFile(path) as z:
            entries = z.infolist()
            if len(entries) > MAX_FILES or sum(e.file_size for e in entries) > MAX_BYTES:
                raise CapsuleError(f"refused: larger than {MAX_BYTES >> 30} GB or {MAX_FILES:,} files")
            for e in entries:
                _check_entry(e)
                if e.filename in ("manifest.json", "experiment.py", "results.json") and e.file_size > MAX_TEXT:
                    raise CapsuleError(f"refused: {e.filename} is larger than {MAX_TEXT >> 20} MB")
            names = [e.filename for e in entries]
            if "manifest.json" not in names:
                raise CapsuleError("not a capsule: it has no manifest.json")
            manifest = json.loads(z.read("manifest.json"))
            if manifest.get("format") != FORMAT:
                raise CapsuleError(f"capsule format {manifest.get('format')!r} is not supported; this is format {FORMAT}")
            kinds = {"title": str, "created": str, "platform": str, "versions": dict, "models": list, "sha256": dict}
            wrong = [k for k, kind in kinds.items() if not isinstance(manifest.get(k), kind)]
            if wrong or any(not isinstance(m, dict) or not {"id", "revision"} <= m.keys() for m in manifest["models"]):
                raise CapsuleError(f"not a sound capsule: its manifest is wrong or incomplete ({', '.join(wrong) or 'models'})")
            if sorted(names) != sorted(["manifest.json", *manifest["sha256"]]):
                raise CapsuleError("refused: the files in it are not the ones that its manifest lists")
            yield z, manifest
    except CapsuleError:
        raise
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RecursionError, LookupError, TypeError, ValueError,
            AttributeError) as e:  # fmt: skip
        raise CapsuleError(f"not a sound capsule: {e}") from None


def _check_entry(e: zipfile.ZipInfo) -> None:
    """Accept regular files with plain relative names, and nothing else."""
    name, kind = e.filename, stat.S_IFMT(e.external_attr >> 16)
    parts = PurePosixPath(name).parts
    plain = name == "/".join(parts) and name == e.orig_filename and not re.search(r'[\\:*?"<>|\x00-\x1f]', name)
    if not plain or ".." in parts or name.startswith("/") or kind not in (0, stat.S_IFREG) or e.flag_bits & 1:
        raise CapsuleError(f"refused: {name!r} is not a regular file with a plain relative name")


def _content(z: zipfile.ZipFile, manifest: dict, name: str) -> Iterator[bytes]:
    """The content of a member in pieces; raises at the end if it is not what was packed."""
    digest = hashlib.sha256()
    with z.open(name) as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
            yield chunk
    if digest.hexdigest() != manifest["sha256"].get(name, digest.hexdigest()):
        raise CapsuleError(f"damaged: {name} is not the file that was packed")


def extract(path: AnyPath, folder: AnyPath) -> Path:
    """Unpack a capsule into a new or empty folder.  Links, odd names and damaged files are refused."""
    folder = Path(folder).resolve()
    with _opened(path) as (z, manifest):
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise CapsuleError(f"{folder} is not empty")
        try:
            for name in ["manifest.json", *manifest["sha256"]]:
                target = folder / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with open(target, "xb") as f:
                    f.writelines(_content(z, manifest, name))
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)  # it was empty, so all of this is ours
            raise
    return folder


def show(path: AnyPath) -> dict:
    """What is in a capsule, without running any of it: manifest, file sizes, code and results.

    ``code`` has every Python file that would run, except for the parts of conewise that are the same as in this
    installation; ``files`` leaves out those parts, too.  ``unknown`` names the files that are neither the author's
    experiment nor the conewise that you have: another version of it, or something that was put there.
    """
    with _opened(path) as (z, manifest):
        text = {
            n: b"".join(_content(z, manifest, n)).decode("utf-8", "replace")
            for n in ("experiment.py", "results.json")
            if n in z.namelist()
        }
        ours = {"__main__.py": _MAIN.encode(), **_own_source()}
        ours = {n: c.read_bytes() if isinstance(c, Path) else c for n, c in ours.items()}
        # Look at the content.  The checksums are the author's, and `python FILE.cone` starts before anything checks them.
        same = {n for n in ours.keys() & manifest["sha256"].keys() if b"".join(_content(z, manifest, n)) == ours[n]}
        files = {e.filename: e.file_size for e in z.infolist() if e.filename not in same or e.filename == "__main__.py"}
        theirs = sorted(files.keys() - same, key=lambda n: (n != "experiment.py", not n.startswith("inputs/"), n))
        code = {n: b"".join(_content(z, manifest, n)).decode("utf-8", "replace") for n in theirs if n.endswith(".py")}
        expected = ("experiment.py", "results.json", "manifest.json", "conewise/LICENSE")
        about = {k: v for k, v in manifest.items() if k != "sha256"}
        return about | {
            "files": files,
            "code": code,
            "unknown": [n for n in theirs if n not in expected and not n.startswith("inputs/")],
            "source": text["experiment.py"],
            "results": json.loads(text.get("results.json", "null")),
        }


# --------------------------------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------------------------------
def run(path: AnyPath, out_dir: AnyPath) -> dict:
    """Unpack a capsule into ``out_dir``, run it there in a new process, and return its results.

    The process uses the conewise inside the capsule, not the one that is installed.  ``rerun.json`` in
    ``out_dir`` holds the results together with the versions they were made with.
    """
    return _launch(extract(path, out_dir))["results"]


def verify(path: AnyPath, rtol: float = 1e-3, atol: float = 1e-4) -> Comparison:
    """Run a capsule again and compare the results with the author's."""
    with tempfile.TemporaryDirectory(prefix="conewise-verify-") as tmp:
        folder = extract(path, Path(tmp, "run"))
        if not (folder / "results.json").is_file():
            raise CapsuleError("there is nothing to compare with: the capsule was packed without results")
        expected, record = json.loads((folder / "results.json").read_text(encoding="utf-8")), _launch(folder)
        theirs = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["versions"]
    out = compare(expected, record["results"], rtol, atol)
    out.versions = {k: [v, record["versions"].get(k)] for k, v in theirs.items() if v != record["versions"].get(k)}
    return out


def _launch(folder: Path) -> dict:
    """Run an unpacked capsule in a new process.  What it prints is passed on to stderr."""
    command, last = [sys.executable, str(folder)], deque(maxlen=40)  # the folder: PYTHONSAFEPATH does not hide it
    with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, errors="replace") as p:
        for line in p.stderr:
            sys.stderr.write(line)
            last.append(line)
    if p.returncode:
        kind = CapsuleError if p.returncode == 2 else ExperimentFailed
        raise kind(f"the experiment failed with status {p.returncode}:\n{''.join(last)}")
    return json.loads((folder / "rerun.json").read_text(encoding="utf-8"))


def claim_stdout() -> BinaryIO:
    """Keep stdout for ourselves: from now on, what any library prints there goes to stderr."""
    sys.stdout.flush()
    ours = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return ours


def main(where: str, argv: Optional[Sequence[str]] = None) -> int:
    """What ``python experiment.cone`` does; ``where`` is the archive, or the folder it was unpacked to."""
    parser = argparse.ArgumentParser(prog=f"python {where}", description="Run this experiment and print its results as JSON.")
    parser.add_argument("--out", help="unpack to this new folder and keep it (default: a temporary one)")
    parser.add_argument("--verify", action="store_true", help="fail if the results differ from the author's")
    parser.add_argument("--rtol", type=float, default=1e-3, help="relative tolerance (default: %(default)s)")
    parser.add_argument("--atol", type=float, default=1e-4, help="absolute tolerance (default: %(default)s)")
    args = parser.parse_args(argv)
    if argv is None:
        del sys.argv[1:]  # these were for us, not for the experiment
    stdout = claim_stdout()
    with tempfile.TemporaryDirectory(prefix="conewise-run-", ignore_cleanup_errors=True) as tmp:
        try:
            folder = Path(where).resolve() if os.path.isdir(where) else extract(where, args.out or Path(tmp, "run"))
            theirs = None  # read now: the experiment may write a file of this name itself
            if (folder / "results.json").is_file():
                theirs = json.loads((folder / "results.json").read_text(encoding="utf-8"))
            elif args.verify:
                raise CapsuleError("there is nothing to compare with: the capsule was packed without results")
            record = _execute(folder)
        except ExperimentFailed as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        except CapsuleError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        try:
            stdout.write(json.dumps(record["results"], indent=1).encode() + b"\n")
            stdout.flush()
        except BrokenPipeError:  # `| head` has seen enough
            os.dup2(os.open(os.devnull, os.O_WRONLY), stdout.fileno())
        try:
            (folder / "rerun.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
        except OSError as e:
            print(f"note: rerun.json was not written: {e}", file=sys.stderr)
        same = True
        if theirs is not None:
            comparison = compare(theirs, record["results"], args.rtol, args.atol)
            print(f"compared with the author's results: {comparison}", file=sys.stderr)
            same = comparison.ok
        os.chdir(tempfile.gettempdir())  # so that the folder we are in can be removed
    return 1 if args.verify and not same else 0


def commit(name: str, revision: Optional[str] = None) -> Optional[str]:
    """The commit on the Hugging Face Hub that a model in the cache came from; ``None`` for a local folder."""
    if os.path.isdir(name):
        return None
    from huggingface_hub import try_to_load_from_cache

    path = str(try_to_load_from_cache(name, "config.json", revision=revision)).replace("\\", "/")
    found = re.search(r"/snapshots/([0-9a-f]{40})/", path)
    return found[1] if found else None


def _execute(folder: Path) -> dict:
    """Call the experiment in this process, with the conewise that it was packed with."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    sys.path.insert(0, str(folder))
    os.chdir(folder)
    try:
        for needed in ("torch", "transformers"):  # conewise itself imports them late
            importlib.import_module(needed)
        cw, data = importlib.import_module("conewise"), importlib.import_module("conewise.sandbox").plain_data
    except ModuleNotFoundError as e:
        used = " and ".join(f"{k}=={manifest['versions'].get(k)}" for k in ("torch", "transformers"))
        raise CapsuleError(f"this capsule needs the package {e.name}; its author used {used}") from None
    models, load = [], cw.load
    pinned = {(m["id"], m.get("asked")): m["revision"] for m in manifest["models"] if m.get("revision")}

    def load_and_record(name: str, **options) -> Any:
        asked = options.get("revision")
        if (str(name), asked) in pinned:
            options["revision"] = pinned[str(name), asked]
        model = load(name, **options)
        entry = {"id": str(name), "revision": commit(name, options.get("revision"))}
        models.append(entry | ({"asked": asked} if asked else {}))
        return model

    cw.load, began = load_and_record, time.perf_counter()
    try:
        results = importlib.import_module("experiment").main(cw)
    except SystemExit as e:
        raise ExperimentFailed(f"it ended itself with sys.exit({e.code!r}) before it returned results") from None
    if not isinstance(results, dict):
        raise CapsuleError(f"main(cw) must return a dictionary, not {type(results).__name__}")
    seconds = round(time.perf_counter() - began, 3)
    return {"results": data(results), "models": models, "seconds": seconds, "versions": versions()}


# --------------------------------------------------------------------------------------------------
# Comparing
# --------------------------------------------------------------------------------------------------
@dataclass
class Comparison:
    """How two sets of results differ.  ``first`` has the first few differences and where they are."""

    compared: int = 0
    different: int = 0
    first: list[dict] = field(default_factory=list)
    versions: dict = field(default_factory=dict)  # packages whose version is not the author's: [theirs, ours]

    @property
    def ok(self) -> bool:
        return not self.different

    def __str__(self) -> str:
        if self.ok:
            return f"all {self.compared:,} values agree"
        lines = [f"{self.different:,} of {self.compared:,} values differ"]
        lines += [f"  {d['where']}: expected {d['expected']}, got {d['got']}" for d in self.first]
        lines += [f"  {name} was {a} and is {b}" for name, (a, b) in self.versions.items()]
        return "\n".join(lines)


class _Nothing:
    """Stands for a key that is missing; equal to nothing that JSON can hold."""

    def __repr__(self) -> str:
        return "nothing"


def compare(expected: Any, got: Any, rtol: float = 1e-3, atol: float = 1e-4, keep: int = 5) -> Comparison:
    """Compare nested results; numbers may differ by ``atol + rtol * |expected|``, but two integers must be equal."""
    out, nothing = Comparison(), _Nothing()

    def differ(where: str, a: Any, b: Any) -> None:
        out.different += 1
        if len(out.first) < keep:
            out.first.append({"where": where or "results", "expected": _brief(a), "got": _brief(b)})

    def visit(where: str, a: Any, b: Any) -> None:
        if isinstance(a, dict) and isinstance(b, dict):
            for k in [*a, *(k for k in b if k not in a)]:
                visit(f"{where}.{k}" if where else str(k), a.get(k, nothing), b.get(k, nothing))
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                visit(f"{where}[{i}]", x, y)
        else:
            out.compared += 1
            a, b = _finite(a), _finite(b)
            same = _same(a, b, rtol, atol)
            if not same:
                differ(where, a, b)

    visit("", expected, got)
    return out


def _finite(x: Any) -> Any:
    """NaN and infinities as the strings that ``plain_data`` makes of them."""
    if not isinstance(x, float) or math.isfinite(x):
        return x
    return "NaN" if math.isnan(x) else "Infinity" if x > 0 else "-Infinity"


def _same(a: Any, b: Any, rtol: float, atol: float) -> bool:
    numbers = all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (a, b))
    if numbers and (isinstance(a, float) or isinstance(b, float)):
        try:
            return abs(a - b) <= atol + rtol * abs(a)
        except OverflowError:  # an integer that no float can hold
            return False
    return (numbers or type(a) is type(b)) and a == b


def _brief(x: Any) -> Any:
    if isinstance(x, (list, dict)):
        return f"{'a list' if isinstance(x, list) else 'a dictionary'} of {len(x)}"
    x = "nothing" if isinstance(x, _Nothing) else x
    return x if not isinstance(x, str) or len(x) < 80 else x[:77] + "..."
