"""Regression tests from the review of the agent-facing part: sandbox, capsules, MCP server, command line.

Part 1 has the problems that the review found.  Each docstring says what went wrong before it was fixed.
Part 2 has risky cases that no other test covers and that held from the beginning.

As in test_sandbox.py, every probe is harmless even if the sandbox did nothing at all: it touches files, sockets
and processes that the test made itself, and loops and allocations are bounded.
"""

import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import torch

import conewise as cw
from conewise import capsule, cli, sandbox
from conewise.capsule import CapsuleError, compare
from conewise.mcp import TOOLS, Session, handle, serve
from conewise.sandbox import Limits, SandboxError, WarmSandbox, looks_secret

from .models import tiny
from .test_capsule import rebuild, save_tiny
from .test_mcp import CLEAN, CORRUPT, ENV, QUESTION, call
from .test_sandbox import LAYERS, _eventually, _running, can_confine, needs

# ====================================================================================================
# Part 1: problems
# ====================================================================================================


# ---- capsules: "verified" although it is not -------------------------------------------------------
def pack(folder: Path, code: str, results=None, name="x.cone") -> Path:
    """A capsule of ``code``, without running it."""
    folder.mkdir(exist_ok=True)
    (folder / "experiment.py").write_text(code)
    if results is not None:
        (folder / "results.json").write_text(json.dumps(results))
    capsule.pack(folder, folder / name, run=False)
    return folder / name


def python(*args, **env):
    return subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, env=os.environ | ENV | env)


def test_verify_compares_with_the_author_and_not_with_itself(tmp_path):
    """capsule.main reads results.json AFTER the experiment ran in the same folder.  A script that also saves its
    results as results.json replaces the author's, and any result is then "all values agree" with status 0."""
    code = (
        "import json\ndef main(cw):\n    out = {'answer': 2.0}\n    json.dump(out, open('results.json', 'w'))\n    return out"
    )
    p = python(pack(tmp_path, code, results={"answer": 1.0}), "--verify")
    assert p.returncode == 1 and "agree" not in p.stderr


@pytest.mark.parametrize(
    "code,results",
    [
        ("def main(cw): return {'x': 1}", None),  # packed with --no-run: there is nothing to compare with
        ("import sys\ndef main(cw): sys.exit(0)", {"x": 1}),  # leaves early: no results at all, and an empty stdout
    ],
    ids=["no results", "leaves early"],
)
def test_verify_does_not_succeed_without_comparing(tmp_path, code, results):
    """``python x.cone --verify`` ends with status 0 in both cases.  (``conewise verify`` does complain.)"""
    assert python(pack(tmp_path, code, results), "--verify").returncode != 0


@pytest.mark.parametrize(
    "author,rerun",
    [
        ({"token": 50256}, {"token": 50210}),  # whole numbers get 0.1 percent of slack too: ids, neurons, counts
        ({"neuron": 2047}, {"neuron": 2045}),
        ({"found": "nothing"}, {}),  # "nothing" stands for a missing key
        ({}, {"found": "nothing"}),
        ({"x": float("inf")}, {"x": 5.0}),  # rtol * inf is inf; from a results.json that json.dump wrote
        ({"n": 10**400}, {"n": 1.5}),  # OverflowError
    ],
)
def test_different_results_are_not_equal(author, rerun):
    assert not compare(author, rerun).ok


def test_equal_results_are_not_different(tmp_path):
    """The author's own results.json may contain NaN and Infinity, as json.dump writes them.  It is packed as it is, but
    a rerun returns them as strings, so the capsule can never be verified."""
    cone = pack(tmp_path, "def main(cw): return {}", results={"a": float("nan"), "b": float("inf")})
    assert compare(capsule.show(cone)["results"], sandbox.plain_data({"a": float("nan"), "b": float("inf")})).ok


# ---- capsules: what a reader is shown ---------------------------------------------------------------
def test_show_reveals_code_hidden_in_the_packed_library(tmp_path, capsys):
    """The guide says to read a capsule with ``conewise show --code`` before running it.  That prints experiment.py only,
    and `show` leaves out all of conewise/, which the author can change as well.  (The added line does nothing here.)"""
    cone = pack(tmp_path, "def main(cw): return {}")
    changed = rebuild(
        cone, tmp_path / "changed.cone", drop=["conewise/plan.py"], add=[("conewise/plan.py", b"# not ours", 0o100644)]
    )
    assert cli.main(["show", str(changed)]) == 0 and cli.main(["show", "--code", str(changed)]) == 0
    assert "conewise/plan.py" in capsys.readouterr().out


def test_show_does_not_trust_the_checksums(tmp_path):
    """The manifest can name the official checksum for a file with other content.  Unpacking notices, but ``python x.cone``
    has started code of the archive before that."""
    lies = rebuild(
        pack(tmp_path, "def main(cw): return {}"),
        tmp_path / "lies.cone",
        change=lambda name, data: data + b"# more" if name == "conewise/capsule.py" else data,
    )
    with pytest.raises(CapsuleError, match="damaged: conewise/capsule.py"):
        capsule.show(lies)


def test_files_that_would_be_imported_first_are_pointed_out(tmp_path):
    """Python looks for ``torch`` in the capsule before it looks anywhere else."""
    added = [("torch.py", b"", 0o100644), ("conewise/_names.so", b"", 0o100644), ("inputs/data", b"", 0o100644)]
    about = capsule.show(rebuild(pack(tmp_path, "def main(cw): return {}"), tmp_path / "more.cone", add=added))
    assert about["unknown"] == ["conewise/_names.so", "torch.py"] and list(about["code"]) == ["experiment.py", "torch.py"]
    assert capsule.show(tmp_path / "x.cone")["unknown"] == []


def test_show_code_includes_the_code_of_run_python(tmp_path, capsys):
    """In a capsule from an MCP session the interesting code is in inputs/run_N.py, which --code does not print."""
    (tmp_path / "inputs").mkdir()
    (tmp_path / "inputs" / "run_1.py").write_text("result = 'the interesting part'")
    cone = pack(tmp_path, "from conewise.mcp import snippet\ndef main(cw): return {'run_1': snippet('run_1')}")
    cli.main(["show", "--code", str(cone)])
    assert "the interesting part" in capsys.readouterr().out


def test_show_code_does_not_print_text_direction_marks(tmp_path, capsys):
    """These make a terminal show code in another order than Python reads it ("Trojan Source")."""
    (tmp_path / "e.py").write_text("def main(cw):\n    return {}  # \u202e } \u2066 reversed \u2069", encoding="utf-8")
    capsule.pack(tmp_path / "e.py", tmp_path / "x.cone", run=False)
    cli.main(["show", "--code", str(tmp_path / "x.cone")])
    assert not set(capsys.readouterr().out) & set("\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")


@pytest.mark.parametrize("change", [{"title": None}, {"title": 3}, {"versions": []}, {"models": None}, {"models": [{}]}])
def test_a_manifest_that_is_wrong_is_refused(tmp_path, change):
    """A traceback from `show`, and for some keys also from `verify`, after the whole run.  ``None``: the key is missing."""

    def altered(name, data):
        if name != "manifest.json":
            return data
        return json.dumps({k: v for k, v in (json.loads(data) | change).items() if v is not None}).encode()

    bad = rebuild(pack(tmp_path, "def main(cw): return {}"), tmp_path / "bad.cone", change=altered)
    assert cli.main(["show", str(bad)]) == 2


# ---- capsules: made but not usable -----------------------------------------------------------------
def test_modules_can_be_imported_on_windows():
    """`_kill(pid, sig=signal.SIGKILL)` is evaluated on import, and Windows has no SIGKILL.  capsule._execute and cli import
    this module, so there every capsule and every command ends with AttributeError.  The guide says "any machine"."""
    code = (
        "import signal, sys\ndel signal.SIGKILL\nsys.modules['fcntl'] = sys.modules['resource'] = None\nimport conewise.sandbox"
    )
    p = python("-c", code)
    assert p.returncode == 0, p.stderr


def test_two_revisions_of_one_model(tmp_path, monkeypatch):
    """Revisions are pinned by model name alone and the last one wins, so a comparison of two checkpoints loads the second
    one twice.  The capsule does not even reproduce itself right after packing."""
    first, second = "1" * 40, "2" * 40
    repo = tmp_path / "hub" / "models--me--tiny"
    for seed, revision in enumerate((first, second)):
        save_tiny(repo / "snapshots" / revision, seed)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(first)
    (repo / "refs" / "old").write_text(second)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    (tmp_path / "e.py").write_text("""
def main(cw):
    weights = [cw.load("me/tiny", **which).hf.lm_head.weight.sum() for which in ({}, {"revision": "old"})]
    return {"now": weights[0], "before": weights[1]}
""")
    capsule.pack(tmp_path / "e.py", tmp_path / "e.cone")
    outcome = capsule.verify(tmp_path / "e.cone")
    assert outcome.ok, outcome


def test_what_can_be_packed_can_be_opened(tmp_path, monkeypatch):
    """`pack` writes a results.json of any size, but nobody can open a capsule in which it is larger than MAX_TEXT."""
    monkeypatch.setattr(capsule, "MAX_TEXT", 5000)
    try:
        cone = pack(tmp_path, "def main(cw): return {}", results={"x": list(range(2000))})
    except CapsuleError:
        return  # refusing to pack it is fine, too
    capsule.show(cone)


def test_inputs_that_differ_only_in_case_are_refused(tmp_path):
    """Names must be portable (test_inputs_need_portable_names), but these two are one file on macOS and Windows."""
    (tmp_path / "inputs").mkdir()
    for name in ("Data.txt", "data.txt"):
        (tmp_path / "inputs" / name).write_text(name)
    with pytest.raises(CapsuleError):
        pack(tmp_path, "def main(cw): return {}")


def test_results_are_printed_even_if_the_folder_cannot_be_written(tmp_path):
    """An unpacked capsule in a read-only folder: rerun.json is written before the results are printed, so everything
    that was computed is lost.  (A folder in place of the file has the same effect, also for root.)"""
    capsule.extract(pack(tmp_path / "src", "def main(cw): return {'x': 1}"), tmp_path / "unpacked")
    (tmp_path / "unpacked" / "rerun.json").mkdir()
    assert '"x": 1' in python(tmp_path / "unpacked").stdout


def test_an_experiment_does_not_get_the_options_of_the_capsule(tmp_path):
    """sys.argv still has --verify, so a script with an ArgumentParser runs with `conewise verify` and as `python x.cone`, but
    `python x.cone --verify` says "unrecognized arguments: --verify"."""
    code = "import argparse\ndef main(cw):\n    argparse.ArgumentParser().parse_args()\n    return {'x': 1}"
    p = python(pack(tmp_path, code, results={"x": 1}), "--verify")
    assert p.returncode == 0, p.stderr


def test_capsules_run_in_safe_path_mode(tmp_path):
    """_launch starts folder/__main__.py, whose folder is not on sys.path if PYTHONSAFEPATH is set.  Starting the folder
    itself would work."""
    cone = pack(tmp_path, "def main(cw): return {'x': 1}", results={"x": 1})
    p = python("-m", "conewise.cli", "verify", cone, PYTHONSAFEPATH="1")
    assert p.returncode == 0, p.stderr


def test_pack_does_not_replace_other_files(tmp_path):
    """``conewise pack a.py b.py``, or ``*.py``, silently turns b.py into a zip file."""
    (tmp_path / "a.py").write_text("def main(cw): return {}")
    (tmp_path / "b.py").write_text("precious = 1")
    cli.main(["pack", "--no-run", str(tmp_path / "a.py"), str(tmp_path / "b.py")])
    assert (tmp_path / "b.py").read_text() == "precious = 1"


def test_pack_checks_where_it_writes_before_it_runs(tmp_path):
    """The folder results/ does not exist.  This is noticed after the experiment ran, which may have taken hours."""
    (tmp_path / "e.py").write_text(f"def main(cw):\n    open({str(tmp_path / 'ran')!r}, 'w').close()\n    return {{}}")
    status = cli.main(["pack", str(tmp_path / "e.py"), str(tmp_path / "results" / "e.cone")])
    assert status == 0 or not (tmp_path / "ran").exists()


# ---- sessions that are saved -----------------------------------------------------------------------
@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return str(save_tiny(tmp_path_factory.mktemp("model") / "tiny"))


@pytest.fixture
def session(folder, tmp_path):
    session = Session(tmp_path / "workspace")
    call(session, "load_model", name=folder)
    call(session, "make_pair", **QUESTION)
    yield session
    session.close()


PATCH = "patch"
STEPS = [
    # The sandbox undoes these after each run.  The capsule runs all steps in one process, so they used to last until its end.
    "with torch.no_grad(): m.hf.transformer.h[1].attn.c_proj.weight.zero_()\nresult = 1",
    PATCH,
    "m.hf.lm_head.register_forward_hook(lambda module, x, out: out * 0)\nresult = 1",
    "result = m.hf(pair_1.clean).logits.abs().sum()",
    "pair_1.clean[0, 3] = 5\nresult = 1",
    PATCH,
    "torch.set_grad_enabled(False)\ntorch.set_default_dtype(torch.float64)\nresult = 1",
    "result = [torch.is_grad_enabled(), str(torch.zeros(1).dtype)]",
    "m.tokenizer.add_tokens(['mary went'])\nresult = 1",
    "result = m.tokenizer('john mary went')['input_ids']",
    "import sys\nresult = 1\nsys.stdout.close()",
    "print('still there')\nresult = 2",
    # Every run gets an empty folder.  The capsule ran all of them in one.
    "import os\nos.mkdir('plots')\nresult = 1",
    "import os\nos.mkdir('plots')\nresult = 2",
    # The sandbox says "ok" and returns nothing.  The capsule stopped, and all other results were lost.
    "result = {(0, 1): 0.5}",
    # The sandbox says "ok".  The capsule ended without results, and with status 0.
    "import sys\nresult = 1\nsys.exit(0)",
    # The sandbox returns nothing, and the capsule returned all of it.
    "result = list(range(300_000))",
    # The sandbox waits for threads before it looks at `result`.
    "import threading, time\ndef work():\n    global result\n    time.sleep(0.5)\n    result = 7\n"
    "threading.Thread(target=work).start()",
    # Processes find a function of the code in the module __main__.
    "import multiprocessing as mp\ndef f(x): return x + 1\nwith mp.get_context('fork').Pool(1) as p: result = p.map(f, [1])",
]


@needs("namespaces")  # for the pool
@can_confine
def test_a_saved_session_repeats_its_results(session):
    """`run_python` answers "ok" to each step, so the capsule must give the same results.  Any one of these calls used to
    spoil every capsule of its session, and a call cannot be taken back."""
    for step in STEPS:
        if step == PATCH:
            call(session, "patch", pair_id="pair_1", site="z")
        else:
            call(session, "run_python", code=step)
    text, about = call(session, "save_capsule", path="x", title="t", check=True)
    assert about["verified"], text


@can_confine
def test_a_session_that_needs_files_from_this_machine_says_so(session):
    """The second run reads what the first one wrote, by its full path.  Nothing warns that this works only here, and
    ``check`` cannot notice, because it runs here as well."""
    _, about = call(session, "run_python", code="torch.save(torch.ones(2), 'acts.pt')")
    call(session, "run_python", code=f"result = torch.load({about['files'][0]!r}).tolist()")
    text, _ = call(session, "save_capsule", path="x", title="t")
    assert any(line.startswith("note:") and "acts.pt" in line for line in text.splitlines()), text


def test_a_local_model_is_recorded_with_its_full_path(folder, tmp_path, monkeypatch):
    """The capsule runs in a folder of its own, so a relative path never works there, not even on this machine."""
    monkeypatch.chdir(Path(folder).parent)
    session = Session(tmp_path / "workspace")
    call(session, "load_model", name=Path(folder).name)
    assert repr(folder) in session.as_script("t")


@pytest.mark.parametrize("at_once", [False, True])
def test_sessions_with_one_workspace_keep_each_others_results(folder, tmp_path, at_once):
    """The guide configures one fixed --workspace, and clients start a new server for each conversation.  Numbering started
    again at 1, so the "file with every value" of another conversation was silently replaced by other numbers."""

    def start(foil):
        session = Session(tmp_path)
        call(session, "load_model", name=folder)
        return session, call(session, "make_pair", **QUESTION | {"foil": foil})[1]["pair_id"]

    def patch(session, pair_id):
        path = Path(call(session, "patch", pair_id=pair_id, site="z")[1]["file"])
        return path, path.read_text()

    first = start(" john")
    if at_once:
        second = start(" ann")
        path, before = patch(*first)
        other, _ = patch(*second)
    else:
        path, before = patch(*first)
        other, _ = patch(*start(" ann"))
    assert other != path and path.read_text() == before


# ---- answers of the MCP server ---------------------------------------------------------------------
@pytest.mark.parametrize("tool,arguments", [("patch", {"pair_id": "pair_1", "site": "resid"}), ("run_code", {"code": "1"})])
def test_a_model_gets_to_see_its_mistake(session, tool, arguments):
    """Wrong arguments are answered with a protocol error, which the official client raises as an exception in the host
    program.  Servers made with the official SDK answer with isError and the text, which the model can read and act on.
    (test_mcp.py asserts the current behaviour and has to change with it.)"""
    message = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}}
    reply = json.loads(handle(session, json.dumps(message).encode()))
    assert "result" in reply and reply["result"]["isError"] is True


@can_confine
@pytest.mark.parametrize(
    "code",
    [
        "import os\nopen(os.fsdecode(b'plot\\xff.png'), 'w').close()",  # a file name that is not UTF-8
        "result = '\\ud800'",
        "x = []\nfor _ in range(250): x = [x]\nresult = x",  # nested too deeply for the parser of the official client
    ],
    ids=["file name", "surrogate", "nested"],
)
def test_replies_can_be_read_by_the_official_client(session, code):
    """It parses strictly.  For the first two it reports "undecodable text"; for the third it waits for an answer for ever."""
    core = pytest.importorskip("pydantic_core")  # its parser is the one that the official client uses
    message = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "run_python", "arguments": {"code": code}}}
    core.from_json(handle(session, json.dumps(message).encode()))


def test_answers_are_bounded(session):
    """The note on an answer of several tokens lists all of them.  Only the text is clipped, not structuredContent."""
    message = {"name": "make_pair", "arguments": QUESTION | {"answer": "mary " * 30_000}}
    reply = handle(session, json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": message}).encode())
    assert len(reply) < 50_000, f"{len(reply):,} bytes"


@can_confine
def test_a_list_of_files_that_is_cut_says_so(session):
    """The answer lists 50 of 60 files as if these were all."""
    text, _ = call(session, "run_python", code="for i in range(60): open(f'{i:03}.txt', 'w').close()")
    other = [line for line in text.split("--- files")[1].splitlines() if not line.startswith(str(session.workspace))]
    assert any("60" in line or "10" in line for line in other), "nothing about the other files"


@can_confine
def test_the_workspace_gets_the_complete_result_of_run_python(session):
    """A long result is clipped in the text, null in the data, and in no file.  The guide: "The workspace gets the complete
    results", and answers name "a JSON file with every value"."""
    _, about = call(session, "run_python", code="result = ['some text'] * 2000")
    assert about["result"] is None
    assert json.loads(Path(about["file"]).read_text())["result"] == ["some text"] * 2000


@pytest.fixture(scope="module")
def bytewise(tmp_path_factory):
    """A tiny model whose tokenizer splits rare characters into bytes, like the one of GPT-2."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    letters = sorted(pre_tokenizers.ByteLevel.alphabet())
    core = Tokenizer(models.BPE({c: i for i, c in enumerate(letters)}, []))
    core.pre_tokenizer, core.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    folder = tmp_path_factory.mktemp("model") / "bytes"
    config = tiny("gpt2").config.__class__(vocab_size=256, n_embd=16, n_layer=1, n_head=2, n_positions=256)
    torch.manual_seed(0)
    type(tiny("gpt2"))(config).save_pretrained(folder)
    PreTrainedTokenizerFast(tokenizer_object=core).save_pretrained(folder)
    return str(folder)


@pytest.mark.parametrize("before", ["", "x" * 100], ids=["short", "long"])
def test_prompts_that_differ_in_part_of_a_character(bytewise, tmp_path, before):
    """Both bytes decode to the same replacement character, and the table compares text instead of token ids.  Short: no
    position is marked.  Long: TypeError "'int' object is not iterable", although the pair was made and recorded."""
    session = Session(tmp_path)
    call(session, "load_model", name=bytewise)
    clean, corrupt = before + "\N{GRINNING FACE}", before + "\N{SMILING FACE WITH OPEN MOUTH}"
    text, _ = call(session, "make_pair", clean=clean, corrupt=corrupt, answer="a", foil="b")
    assert "<- differs" in text


def test_numbers_that_are_not_finite_are_not_shown_as_no_effect(session):
    """Grid.top turns NaN into 0, so a sweep that overflowed reads "effect +0.000" everywhere."""
    with torch.no_grad():
        session.m.hf.transformer.h[1].mlp.c_proj.weight.fill_(float("nan"))
    text, _ = call(session, "patch", pair_id="pair_1", site="z", top_k=3)
    assert "+0.000" not in text, text


def test_a_model_that_gives_nan_is_explained(session):
    """make_pair fails with "TypeError: the resolved dtypes are not compatible with add.reduce", after recording the pair."""
    with torch.no_grad():
        session.m.hf.transformer.h[1].mlp.c_proj.weight.fill_(float("nan"))
    params = {"name": "make_pair", "arguments": QUESTION}
    reply = handle(session, json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params}).encode())
    text = json.loads(reply)["result"]["content"][0]["text"].lower()
    assert "nan" in text or "finite" in text, text


def test_a_prompt_that_is_too_long_is_explained(session):
    """GPT-2 ends at 1024 tokens, this model at 64.  The answer is "IndexError: index out of range in self"."""
    text, _ = call(
        session, "make_pair", True, clean="ann " * 80 + "john", corrupt="ann " * 80 + "mary", answer="mary", foil="john"
    )
    assert "64" in text


def test_serve_can_write_to_any_stream(tmp_path):
    """Watching for a client that is gone needs a real pipe.  Other streams must work without."""
    sink = io.BytesIO()
    serve(Session(tmp_path), [b'{"jsonrpc": "2.0", "id": 1, "method": "ping"}\n'], sink)
    assert json.loads(sink.getvalue()) == {"jsonrpc": "2.0", "id": 1, "result": {}}


def test_status_says_what_the_sandbox_can_do_before_it_is_used(tmp_path):
    """It said "not started"."""
    _, about = call(Session(tmp_path), "status")
    assert {"strict", "missing"} <= about["sandbox"].keys()


@pytest.fixture
def unconfined(monkeypatch):
    """A machine that offers neither namespaces nor Landlock nor seccomp."""
    init = WarmSandbox.__init__

    def weak(self, *args, **options):
        init(self, *args, **options | {"_skip": ["namespaces", "landlock", "seccomp"]})

    monkeypatch.setattr(WarmSandbox, "__init__", weak)


def test_an_agent_is_told_that_nothing_is_confined(unconfined, folder, tmp_path):
    """With --no-strict the description of run_python still says that code "has no network and cannot change other files", and
    the answers do not say otherwise.  The guide: "conewise doctor shows what is active, and so does every result"."""
    session = Session(tmp_path / "workspace", strict=False)
    call(session, "load_model", name=folder)
    text, about = call(session, "run_python", code=f"open({str(tmp_path / 'outside')!r}, 'w').close()")
    session.close()
    assert (tmp_path / "outside").exists()  # so the description is wrong
    assert "network" in text or "isolation" in about


def test_the_command_line_says_what_is_not_confined(unconfined, tmp_path, capsys):
    """The guide: "--no-strict runs it anyway and reports what is missing".  Only --json does.  And the refusal without
    it advises strict=False, which is no option of the command."""
    (tmp_path / "a.py").write_text("result = 1")
    assert cli.main(["box", str(tmp_path / "a.py")]) == 2
    refusal = capsys.readouterr().err
    assert cli.main(["box", "--no-strict", str(tmp_path / "a.py")]) == 0
    assert "network" in capsys.readouterr().err
    assert "--no-strict" in refusal


@can_confine
def test_a_server_notices_that_its_client_is_gone(folder, tmp_path):
    """While a tool runs nobody reads stdin.  If the client crashes, the code goes on until its own time limit, up to an
    hour, and a sweep until its end.  For the same reason a call cannot be cancelled and pings wait."""
    mark = f"34.{os.getpid()}"
    command = [sys.executable, "-m", "conewise.cli", "serve", "--workspace", str(tmp_path)]
    with subprocess.Popen(command, env=ENV, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as server:

        def tool(which, **arguments):
            message = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": which, "arguments": arguments}}
            server.stdin.write(json.dumps(message).encode() + b"\n")
            server.stdin.flush()

        tool("load_model", name=folder)
        server.stdout.readline()
        tool("run_python", code=f"import subprocess\nsubprocess.run(['sleep', '{mark}'])", timeout=20)
        try:
            assert _eventually(lambda: _running(mark), 40)
            server.stdin.close()
            server.stdout.close()
            assert _eventually(lambda: not _running(mark), 6)
        finally:
            server.kill()
            _eventually(lambda: not _running(mark), 5)
            end_process(mark)


# ---- the sandbox -----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def box():
    with WarmSandbox("import torch", Limits(seconds=15, memory_mb=300, disk_mb=50, processes=12, threads=1)) as box:
        yield box


@can_confine
@pytest.mark.parametrize(
    "code",
    [
        "import sys\nsys.stdout.close()",
        "import sys\nsys.stderr.close()",
        "import sys\nsys.stdout = None",
        "import sys\nclass Log:\n    def write(self, text): pass\nsys.stdout = Log()",
    ],
    ids=["stdout closed", "stderr closed", "stdout None", "stdout without flush"],
)
def test_a_run_may_do_what_it_likes_with_its_streams(box, code):
    """The flush after the run raises.  The run is then an "error" without a value, and its stderr has a traceback of
    sandbox.py, although the code ran to its end."""
    r = box.run(f"print('hello')\nresult = 1\n{code}")
    assert (r.exit, r.stdout, r.value) == ("ok", "hello\n", 1), r.stderr


@can_confine
@pytest.mark.parametrize("code", ["import sys\nsys.exit(3)", "import os\nos._exit(3)"])
def test_an_exit_status_is_reported(box, code):
    """The run is an "error" and nothing says why: no output, no status."""
    r = box.run(code)
    assert r.exit == "error" and "3" in r.stderr


@can_confine
def test_what_was_printed_without_a_newline_is_not_lost(box):
    """Progress such as print('.', end='') is still in a buffer when a run is stopped."""
    assert box.run("print('step 1', end='')\nn = 0\nwhile True: n += 1", timeout=0.5).stdout == "step 1"


@can_confine
def test_an_error_that_mentions_memory_is_an_error(box):
    r = box.run("raise ValueError('please allocate memory for the cache first')")
    assert r.exit == "error" and "needed more than" not in r.stderr


@can_confine
@needs("mounts")  # the semaphores of a pool are files in /dev/shm
def test_memory_that_processes_share_is_counted_once(box):
    """After a fork the children share the pages of their parent, but each is charged for all of them: 100 MB of data and a
    pool of four count as 500.  With the default of 4 GB, 1 GB of activations and a pool of four are stopped."""
    code = """
import multiprocessing, time
x = bytearray(b"1") * 100_000_000
def work(i):
    time.sleep(0.5)
    return x[i]
with multiprocessing.get_context("fork").Pool(4) as pool:
    result = pool.map(work, range(4))
"""
    r = box.run(code)
    assert (r.exit, r.value) == ("ok", [49] * 4), r.stderr


@can_confine
@needs("mounts")
def test_files_in_shared_memory_count_as_memory(box):
    """/dev/shm may hold half as much as the memory limit, and is not counted: 4 GB can become 6."""
    if "/dev/shm" not in box.run("result = [l.split()[4] for l in open('/proc/self/mountinfo') if ' rw' in l]").value:
        pytest.skip("this machine does not allow a private /dev/shm")
    code = """
import time
for i in range(3): open(f"/dev/shm/{i}", "wb").write(bytes(45_000_000))
x = bytearray(b"1") * 230_000_000
time.sleep(1)
"""
    assert box.run(code).exit == "memory"  # 365 MB, and 300 are allowed


@can_confine
@pytest.mark.parametrize("limit", [0, 1])
def test_a_small_output_limit_is_a_limit(limit):
    """half = 0, and data[-0:] is everything.  The keeper then holds all output, however much it is."""
    with WarmSandbox(limits=Limits(output_bytes=limit)) as box:
        assert len(box.run("print('x' * 1_000_000)").stdout) < 1000


@can_confine
def test_a_stopped_run_does_not_block_the_progress_bars_of_later_runs():
    """tqdm guards its bars with a semaphore in shared memory.  Loading a model shows a bar, so the semaphore is made in the
    warm process and all runs share it.  A run that is stopped while it draws a bar never releases it, and every later run
    with a bar hangs until its time limit, for as long as the sandbox lives.  On a busy machine 12 of 27 stopped runs with
    one ordinary bar had this effect.  Here the run is stopped at the wrong moment on purpose."""
    bar = "import tqdm\nresult = len(list(tqdm.tqdm(range(3))))"
    with WarmSandbox(bar) as box:
        assert box.run("import tqdm\ntqdm.tqdm.get_lock().acquire()\nwhile True: pass", timeout=0.5).exit == "timeout"
        assert box.run(bar, timeout=5).value == 3


@can_confine
def test_a_run_cannot_change_shared_memory_of_the_setup():
    """The docstring: "nothing a run does can change what the next run sees".  It can, if setup made shared tensors."""
    try:
        with WarmSandbox("import torch\nx = torch.zeros(1).share_memory_()") as box:
            box.run("x += 1")
            assert box.run("result = x").value == [0.0]
    except SandboxError:
        pass  # refusing such a setup is fine, too


def end_process(mark: str) -> None:
    """End the ``sleep`` that a test marked as its own, if it is still there."""
    for p in Path("/proc").glob("[0-9]*"):
        try:
            if (p / "cmdline").read_bytes().split(b"\0")[:2] == [b"sleep", mark.encode()]:
                os.kill(int(p.name), signal.SIGKILL)
        except OSError:
            pass


@can_confine
@pytest.mark.parametrize("skip", LAYERS.values(), ids=LAYERS.keys())
def test_everything_ends_when_the_caller_is_interrupted(skip):
    """Ctrl-C and close() kill the server at once.  The keeper dies with it, and without a PID namespace, which is common in
    containers, nobody is left to end what the run started.  The guide: "Everything it started ends with it"."""
    mark = f"35.{os.getpid()}"
    try:
        box = WarmSandbox(_skip=skip)
    except SandboxError as e:
        pytest.skip(str(e))
    closing = threading.Thread(target=lambda: _eventually(lambda: _running(mark), 20) and box.close())
    closing.start()
    try:
        with pytest.raises((SandboxError, OSError)):  # OSError: see the next test
            box.run(f"import subprocess\nsubprocess.run(['sleep', '{mark}'])")
        closing.join()
        assert _eventually(lambda: not _running(mark), 3)
    finally:
        end_process(mark)


@can_confine
def test_closing_during_a_run_is_a_sandbox_error():
    """close() deletes the folder while run() reads the log for its message, and FileNotFoundError comes out now and then.
    Deleting the log a moment earlier makes it certain."""
    box = WarmSandbox()

    def close():
        time.sleep(0.5)
        for log in box.workdir.glob("*.log"):
            log.unlink()
        box.close()

    closing = threading.Thread(target=close)
    closing.start()
    with pytest.raises(SandboxError):
        box.run("import time\ntime.sleep(20)")
    closing.join()


@needs("namespaces")
@can_confine
def test_unix_sockets_are_out_of_reach_or_it_does_not_start(tmp_path):
    """Only the seccomp filter keeps code from Unix sockets such as Docker's.  Where it is missing, for example because there
    is none for the processor, strict mode still starts and calls the network confined."""
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(tmp_path / "s"))
        server.listen()
        try:
            with WarmSandbox(_skip=["seccomp"]) as box:
                r = box.run(
                    f"import socket\nsocket.socket(socket.AF_UNIX).connect({str(tmp_path / 's')!r})\nresult = 'connected'"
                )
        except SandboxError:
            return
    assert r.value != "connected"


@needs("namespaces")
@can_confine
def test_pools_work_the_way_python_3_14_starts_them():
    """The guide says that multiprocessing pools work.  From Python 3.14 on their default is "forkserver", which needs a Unix
    socket: PermissionError.  The setup gives older versions the same default."""
    setup = "import multiprocessing as mp\nmp.context._default_context._default_context = mp.get_context('forkserver')"
    with WarmSandbox(setup) as box:
        r = box.run("import multiprocessing\nwith multiprocessing.Pool(2) as pool: result = pool.map(abs, [1, -2])")
    assert (r.exit, r.value) == ("ok", [1, 2]), r.stderr


@can_confine
def test_setup_and_runs_can_choose_how_processes_start():
    """Making fork the default must not settle the matter: set_start_method() works only once."""
    choose = "import multiprocessing as mp\nmp.set_start_method('spawn')"
    ask = "import multiprocessing as mp\nresult = mp.get_start_method()"
    with WarmSandbox() as box:
        assert box.run(ask).value == "fork" and box.run(f"{choose}\n{ask}").value == "spawn"
    with WarmSandbox(choose) as box:
        assert box.run(ask).value == "spawn"


@can_confine
def test_a_file_that_setup_mapped_is_not_changed(tmp_path):
    """A writable mapping gets around everything that protects files.  A run may write to it, but only for itself."""
    path = tmp_path / "data"
    path.write_bytes(bytes(8192))
    with WarmSandbox(f"import mmap\nf = open({str(path)!r}, 'r+b')\nx = mmap.mmap(f.fileno(), 0)\nx[5000] = 7") as box:
        assert box.run("x[0] = 1\nresult = [x[0], x[5000]]").value == [1, 7]
        assert box.run("result = x[0]").value == 0
    assert path.read_bytes() == bytes(5000) + b"\7" + bytes(3191)


@can_confine
def test_shared_memory_of_the_setup_does_not_count_against_a_run():
    """Runs get a copy, which is not their doing.  A copy that would take long is refused, with advice."""
    fill = "for i in range(30): x[i << 20 : i + 1 << 20] = b'1' * (1 << 20)"  # in one go, it would leave free memory behind
    with WarmSandbox(f"import mmap\nx = mmap.mmap(-1, 30 << 20)\n{fill}", Limits(memory_mb=20)) as box:
        assert box.run("import time\ntime.sleep(0.3)\nresult = x[-1]").value == ord("1")
    with pytest.raises(SandboxError, match="shared memory.*ordinary tensors"):
        WarmSandbox(f"import mmap\nx = mmap.mmap(-1, {sandbox.SHARED_MB + 1} << 20)")


@can_confine
def test_a_stream_that_setup_kept_is_not_lost():
    with WarmSandbox("import functools, sys\nlog = functools.partial(print, file=sys.stdout)") as box:
        assert box.run("log('hello')").stdout == "hello\n"


@can_confine
def test_a_program_that_a_run_starts_gets_no_extra_memory():
    """It does not hold the model any more, so all of its memory is its own."""
    code = (
        "import subprocess, sys\nsubprocess.run([sys.executable, '-c', 'import time; x = b\"1\" * 60_000_000; time.sleep(5)'])"
    )
    with WarmSandbox("x = b'1' * 50_000_000", Limits(memory_mb=40)) as box:
        assert box.run(code).exit == "memory"


@can_confine
def test_a_replaced_server_leaves_no_log_behind(tmp_path):
    with WarmSandbox(workdir=tmp_path) as box:
        for _ in range(2):
            box._server.kill()
            box._server.wait()
            box.run("")
        assert len(os.listdir(tmp_path)) == 1
    assert os.listdir(tmp_path) == []


@can_confine
def test_a_token_for_the_download_stays_with_the_setup():
    """`conewise box --model` could not load a gated model, because HF_TOKEN was removed for the loading step, too."""
    seen = "import os\nseen = os.environ.get('HF_TOKEN')"
    with WarmSandbox(seen, setup_env={"HF_TOKEN": "dummy"}) as box:
        r = box.run("import os\nresult = [seen, 'HF_TOKEN' in os.environ, 'dummy' in open('/proc/self/environ').read()]")
    assert r.value == ["dummy", False, False]


@can_confine
@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_git_works_inside(monkeypatch):
    """GIT_CONFIG_KEY_0 is removed because of the KEY in its name, but GIT_CONFIG_COUNT is not.  Every git command then fails
    with "missing config key".  Cloud agents and CI systems configure git in this way.  GIT_CONFIG_VALUE_0, which may hold
    an authorization header, stays."""
    for name, value in {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "color.ui", "GIT_CONFIG_VALUE_0": "never"}.items():
        monkeypatch.setenv(name, value)
    with WarmSandbox() as box:
        r = box.run("import subprocess\nresult = subprocess.run(['git', 'init', '.'], capture_output=True, text=True).stderr")
    assert "fatal" not in r.value


@pytest.mark.parametrize(
    "name,value",
    [
        ("DB_PASS", "x"),
        ("SSHPASS", "x"),
        ("LDAP_BIND_PW", "x"),
        ("BW_SESSION", "x"),
        ("AZURE_STORAGE_CONNECTION_STRING", "AccountName=a;AccountKey=eA==;EndpointSuffix=example.net"),
        ("SLACK_WEBHOOK_URL", "https://hooks.example.com/services/T0/B0/x"),
    ],
)
def test_more_secrets_are_recognised(name, value):
    """The guide: "Environment variables that look like tokens, keys or passwords are removed"."""
    assert looks_secret(name, value)


@can_confine
def test_the_output_folder_is_left_as_it_was(tmp_path):
    """``conewise box --out . script.py`` empties a file named setup.log that is there already."""
    (tmp_path / "setup.log").write_text("mine")
    (tmp_path / "a.py").write_text("pass")
    cli.main(["box", "--out", str(tmp_path), str(tmp_path / "a.py")])
    assert (tmp_path / "setup.log").read_text() == "mine"


# ---- the command line ------------------------------------------------------------------------------
@can_confine
def test_box_finds_what_is_next_to_the_script(tmp_path, capsys):
    """Other modules in the folder of the script, and __file__, as with ``python script.py``."""
    (tmp_path / "helper_of_review.py").write_text("x = 41")
    (tmp_path / "a.py").write_text(
        "import helper_of_review as h\nfrom pathlib import Path\nresult = [h.x, Path(__file__).parent.name]"
    )
    assert cli.main(["box", str(tmp_path / "a.py")]) == 0
    assert capsys.readouterr().out == f"result = [41, {json.dumps(tmp_path.name)}]\n"


@can_confine
def test_what_is_next_to_the_script_does_not_run_in_the_setup(tmp_path):
    """The setup runs with all rights, so it must not find an agent's torch.py before the real one."""
    (tmp_path / "torch.py").write_text(f"open({str(tmp_path / 'mark')!r}, 'w').close()")
    (tmp_path / "a.py").write_text("result = 1")
    assert cli.main(["box", "--model", str(tmp_path / "no such model"), str(tmp_path / "a.py")]) == 2
    assert not (tmp_path / "mark").exists()


def test_python_m_conewise():
    p = python("-m", "conewise", "--version")
    assert (p.returncode, p.stdout) == (0, f"conewise {cw.__version__}\n"), p.stderr


@can_confine
def test_files_that_will_be_deleted_are_mentioned(tmp_path, capsys):
    """Without --out everything a script writes is deleted at the end, and the command does not say a word about it."""
    (tmp_path / "a.py").write_text("open('plot.png', 'w').write('hours of work')")
    assert cli.main(["box", str(tmp_path / "a.py")]) == 0
    printed = capsys.readouterr()
    assert "--out" in printed.out + printed.err


@pytest.mark.parametrize(
    "arguments",
    [
        ["--positions", "99"],  # status 0, and an "effect" of 0.000 at a position that the prompt does not have
        ["--site", "z", "--layers", "99"],  # the others end with a traceback and status 1
        ["--site", "z", "--heads", "99"],
        ["--layers", "5-3"],
        ["--top", "-1"],
    ],
    ids=" ".join,
)
def test_places_that_do_not_exist_are_refused(folder, arguments, capsys):
    """The command calls the model directly and skips the checks that the MCP tools make."""
    question = ["--model", folder, "--clean", CLEAN, "--corrupt", CORRUPT, "--answer", " mary", "--foil", " john"]
    try:
        assert cli.main(["patch", *question, *arguments]) == 2
    except SystemExit as e:  # from argparse
        assert e.code == 2


def test_an_endless_timeout_is_refused_or_works(tmp_path):
    """OverflowError with a traceback."""
    (tmp_path / "a.py").write_text("result = 1")
    try:
        assert cli.main(["box", "--timeout", "inf", str(tmp_path / "a.py")]) in (0, 2)
    except SystemExit as e:
        assert e.code == 2


def test_the_exit_status_is_the_documented_one(tmp_path):
    """--help: "1 code failed or results differ, 2 wrong usage".  pack, run and verify return 2 when the code fails."""
    (tmp_path / "e.py").write_text("def main(cw): return {'n': 1 / 0}")
    assert cli.main(["pack", str(tmp_path / "e.py"), str(tmp_path / "e.cone")]) == 1


def test_a_reader_that_stops_early_is_no_error(tmp_path):
    """``conewise show x.cone --code | head -1``: BrokenPipeError with a traceback, and status 1, which means "differs"."""
    cone = pack(tmp_path, "def main(cw): return {}\n" + "# filler\n" * 30_000)
    command = [sys.executable, "-m", "conewise.cli", "show", "--code", str(cone)]
    with subprocess.Popen(command, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as p:
        assert p.stdout.readline() == "def main(cw): return {}\n"
        p.stdout.close()
        assert "Traceback" not in p.stderr.read()


# ====================================================================================================
# Part 2: risky cases that hold
# ====================================================================================================
@can_confine
def test_changing_the_model_changes_neither_the_next_run_nor_the_files(folder):
    weights = Path(folder) / "model.safetensors"
    before = weights.read_bytes()
    total = "result = float(sum(p.abs().sum() for p in m.hf.parameters()))"
    with WarmSandbox(f"import torch\nimport conewise as cw\nm = cw.load({folder!r})") as box:
        want = box.run(total).value
        assert box.run(f"with torch.no_grad():\n    for p in m.hf.parameters(): p.zero_()\n{total}").value == 0
        assert box.run(total).value == want > 0
    assert weights.read_bytes() == before


@can_confine
def test_two_sandboxes_and_several_threads():
    wrong = []
    with WarmSandbox("x = 'a'") as a, WarmSandbox("x = 'b'") as b:

        def work(n):
            for i in range(8):
                for box, name in ((a, "a"), (b, "b")):
                    if box.run(f"result = [x, {n}, {i}]").value != [name, n, i]:
                        wrong.append((name, n, i))

        threads = [threading.Thread(target=work, args=(n,)) for n in range(3)]
        [t.start() for t in threads]
        [t.join() for t in threads]
    assert not wrong


@can_confine
def test_many_runs_leave_nothing_behind():
    def state(pid):
        children = Path(f"/proc/{pid}/task/{pid}/children")
        return len(os.listdir(f"/proc/{pid}/fd")), children.read_text().split() if children.exists() else []

    with WarmSandbox("x = 1") as box:
        box.run("")
        server = box._server.pid
        assert _eventually(lambda: state(server)[1] == [], 5)  # the keeper of a run ends just after its answer
        before = state(os.getpid()), state(server)
        for i in range(60):
            assert box.run("result = x").value == 1
            if i % 20 == 0:
                box.run("import os\nos.abort()")
                box.run("import time\ntime.sleep(9)", timeout=0.1)
        assert _eventually(lambda: (state(os.getpid()), state(server)) == before, 5), before
        assert not list(box.workdir.glob("run-*"))


@can_confine
def test_odd_names_and_links_stay_in_the_folder(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_text("1")
    with WarmSandbox(workdir=tmp_path / "box") as box:
        r = box.run(f"""
import os
os.symlink({str(outside)!r}, "folder")  # not followed
os.symlink("nowhere", "broken")
os.mkfifo("fifo")
os.makedirs("a b/c")
for name in ("a b/c/new\\nline", "-rf", ".hidden", os.fsdecode(b"\\xff")): open(name, "w").close()
os.rmdir(".tmp")
os.symlink({str(outside)!r}, ".tmp")  # this one is deleted after the run, without what it points to
""")
    names = [os.path.relpath(f, tmp_path / "box" / "run-0000") for f in r.files]
    assert r.ok and names == sorted(["a b/c/new\nline", "-rf", ".hidden", os.fsdecode(b"\xff")])
    assert (outside / "keep").exists()


@can_confine
@pytest.mark.parametrize("skip", LAYERS.values(), ids=LAYERS.keys())
def test_files_outside_cannot_be_reached_by_other_ways(skip, tmp_path):
    """Ways in that test_sandbox.py does not try."""
    folder = tmp_path / "precious"
    folder.mkdir()
    (folder / "data").write_text("1")
    ways = {
        "hard link": f"os.link({str(folder / 'data')!r}, 'hard'); open('hard', 'w').write('2')",
        "move the folder": f"os.rename({str(folder)!r}, 'mine')",
        "exchange": f"open('mine', 'w').close(); os.replace('mine', {str(folder / 'data')!r})",
        "rm -rf": f"subprocess.run(['rm', '-rf', {str(folder)!r}], check=True, stderr=subprocess.DEVNULL)",
        "home": "open(os.path.expanduser('~/.conewise-review'), 'x')",
        "the library": f"open({sandbox.__file__!r}, 'a')",
    }
    try:
        box = WarmSandbox(_skip=skip)
    except SandboxError as e:
        pytest.skip(str(e))
    with box:
        for name, way in ways.items():
            r = box.run(f"import os, subprocess\n{way}")
            assert r.exit == "error" and any(e in r.stderr for e in ("OSError", "PermissionError", "CalledProcessError")), name
    assert (folder / "data").read_text() == "1"


@can_confine
@pytest.mark.parametrize("skip", LAYERS.values(), ids=LAYERS.keys())
def test_daemons_end_with_their_run(skip):
    mark = f"36.{os.getpid()}"
    try:
        box = WarmSandbox(_skip=skip)
    except SandboxError as e:
        pytest.skip(str(e))
    with box:
        r = box.run(f"""
import os, signal
if os.fork() == 0:
    os.setsid()
    if os.fork() == 0:
        for s in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM): signal.signal(s, signal.SIG_IGN)
        os.execvp("sleep", ["sleep", "{mark}"])
    os._exit(0)
""")
        assert r.ok and r.seconds < 5 and not _running(mark)


@can_confine
def test_a_caller_that_is_killed_without_namespaces():
    """test_everything_ends_with_the_caller, for the case in which no PID namespace helps."""
    mark = f"37.{os.getpid()}"
    code = f"""
import sys
sys.path[:] = {sys.path!r}
from conewise.sandbox import WarmSandbox
box = WarmSandbox(_skip=["namespaces"])
box.run("import subprocess; subprocess.run(['sleep', '{mark}'])")
"""
    with subprocess.Popen([sys.executable, "-c", code], stderr=subprocess.DEVNULL) as owner:
        started = _eventually(lambda: _running(mark), 30)
        owner.kill()
    try:
        assert started and _eventually(lambda: not _running(mark), 10)
    finally:
        end_process(mark)


@needs("namespaces")
@can_confine
def test_pools_and_threads_work(box):
    """Promised in the guide.  How a pool starts is given here because the default differs between versions of Python."""
    r = box.run("""
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
def square(x): return x * x
with multiprocessing.get_context("fork").Pool(2) as pool, ThreadPoolExecutor(2) as threads:
    result = [pool.map(square, range(4)), list(threads.map(square, range(4)))]
""")
    assert r.value == [[0, 1, 4, 9]] * 2, r.stderr


@can_confine
def test_mistakes_have_clear_messages(box):
    for code, message in {
        "input()": "EOFError",
        "def f(): f()\nf()": "RecursionError",
        "raise ValueError('x' * 5_000_000)": "bytes omitted",
        "import urllib.request\nurllib.request.urlopen('http://192.0.2.1', timeout=5)": "URLError",
    }.items():
        began = time.monotonic()
        r = box.run(code)
        assert r.exit == "error" and message in r.stderr and time.monotonic() - began < 6
    for value in ("{(1, 2): 3}", "b'x'", "(i for i in [1])", "box"):
        r = box.run(f"box = []\nbox.append(box)\nresult = {value}")
        assert r.ok and r.value is None and "`result` was not returned" in r.stderr
    many = box.run("import os\nos.mkdir('d')\nfor i in range(3000): open(f'd/{i}', 'w').close()")
    assert many.ok and len(many.files) == 3000


def test_capsules_run_from_odd_places(tmp_path):
    """Spaces, quotes and other alphabets in the path, an older conewise that is found first, and an unpacked folder."""
    old = tmp_path / "old" / "conewise"
    old.mkdir(parents=True)
    (old / "__init__.py").write_text("__version__ = '0.0.1'\nraise ImportError('this is the old one')")
    place = tmp_path / "it's \u00fc \u4e16 $(x)"
    cone = pack(place, "def main(cw): return {'v': cw.__version__, 'x': 1}", {"v": cw.__version__, "x": 1}, "a b.cone")
    p = python(cone, "--verify", "--out", place / "out \u00fc", PYTHONPATH=str(old.parent))
    assert p.returncode == 0 and "all 2 values agree" in p.stderr, p.stderr
    assert python(place / "out \u00fc", "--verify", PYTHONPATH=str(old.parent), PYTHONSAFEPATH="1").returncode == 0


def test_requests_that_are_odd_but_legal(session):
    for id in ("text", 0, -1, 10**30):
        reply = json.loads(handle(session, json.dumps({"jsonrpc": "2.0", "id": id, "method": "ping"}).encode()))
        assert reply == {"jsonrpc": "2.0", "id": id, "result": {}}
    early = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "status"}}  # before initialize
    batch = [early, early | {"id": 2, "method": "notifications/initialized"}]
    replies = json.loads(handle(session, json.dumps(batch).encode()))
    assert replies[0]["result"]["isError"] is False and replies[1]["error"]["code"] == -32601


def test_two_models_one_after_another(session, bytewise):
    text, _ = call(session, "load_model", name=bytewise)
    assert "1 layers" in text and "make_pair first" in call(session, "patch", True, pair_id="pair_1", site="z")[0]
    call(session, "make_pair", clean="abc", corrupt="abd", answer="a", foil="b")
    script = session.as_script("t")
    compile(script, "script", "exec")
    assert script.count("cw.load(") == 2 and "pair_2 = " in script and session.box is None


def test_tools_that_need_a_model_say_so(tmp_path):
    empty = Session(tmp_path)
    needy = {"make_pair": QUESTION, "patch": {"pair_id": "x", "site": "z"}, "ablate": {"pair_id": "x", "site": "z"},
             "steer": {"pair_id": "x", "layer": 0}, "run_python": {"code": "1"}}  # fmt: skip
    for tool, arguments in needy.items():
        assert "call load_model first" in call(empty, tool, True, **arguments)[0]
    assert {t["name"] for t in TOOLS} == {*needy, "load_model", "save_capsule", "status"}


def test_every_command_has_help_and_starts_without_torch(capsys):
    for name in ("patch", "ablate", "serve", "box", "pack", "show", "run", "verify", "doctor", "bench"):
        with pytest.raises(SystemExit) as e:
            cli.main([name, "--help"])
        assert e.value.code == 0 and "usage: conewise " + name in capsys.readouterr().out
    p = python("-c", "import sys, conewise.cli as c\nc._parser()\nprint([m for m in ('torch', 'numpy') if m in sys.modules])")
    assert p.stdout == "[]\n", p.stderr
