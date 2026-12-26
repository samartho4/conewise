"""The command line: what it prints, what it returns, and what it says when something is wrong."""

import json
import re
import shlex
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch

import conewise as cw
from conewise.cli import _parser, main

from .test_capsule import EXPERIMENT, save_tiny
from .test_mcp import CLEAN, CORRUPT, ENV

linux = pytest.mark.skipif(sys.platform != "linux", reason="the sandbox needs Linux")


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return str(save_tiny(tmp_path_factory.mktemp("model") / "tiny"))


@pytest.fixture
def run(capsys):
    """Call the command; returns its exit status, what it printed, and its messages."""

    def call(*args, status=0):
        got = main([str(a) for a in args])
        out, err = capsys.readouterr()
        assert got == status, err
        return json.loads(out) if "--json" in args else out, err

    return call


def question(folder):
    return ["--model", folder, "--clean", CLEAN, "--corrupt", CORRUPT, "--answer", " mary", "--foil", " john"]


# ---- sweeps ----------------------------------------------------------------------------------------
def test_patch(run, folder):
    text, _ = run("patch", *question(folder), "--site", "z", "--top", 3)
    assert "<- differs" in text and "less work" in text and len(re.findall(r"^ +\d +\d +[+-]\d", text, re.M)) == 3
    data, _ = run(
        "patch", *question(folder), "--site", "z", "--layers", "0,2", "--heads", "1-3", "--direction", "noise", "--json"
    )
    m = cw.load(folder)
    want = m.patch(m.pair(CLEAN, CORRUPT, " mary", " john"), "z", layers=[0, 2], units=[1, 2, 3], direction="noise")
    assert data["axes"] == {"layer": [0, 2], "head": [1, 2, 3]} and data["top"] == want.top(10)
    torch.testing.assert_close(torch.tensor(data["effect"]), want.effect(), atol=1e-4, rtol=1e-3)
    assert (
        data["model"]["layers"] == 3 and data["pair"]["differs"] == [8] and data["plan"]["work"] <= data["plan"]["naive_work"]
    )


def test_ablate(run, folder):
    data, _ = run("ablate", *question(folder), "--site", "mlp_out", "--value", "0.5", "--positions", "each", "--json")
    assert list(data["axes"]) == ["layer", "position"] and data["target"] is None and len(data["axes"]["position"]) == 13


@pytest.mark.parametrize(
    "change,message",
    [
        (["--corrupt", CORRUPT + " ann"], "clean has 13 tokens and corrupt has 14"),
        (["--model", "/no/such/folder"], "no/such/folder"),
        (["--heads", "1"], "--heads needs a site with heads"),
    ],
)
def test_problems_are_explained(run, folder, change, message):
    out, err = run("patch", *question(folder), *change, status=2)
    assert message in err and err.count("Traceback") == 0 and out == ""


@pytest.mark.parametrize("wrong", [["--layers", "a"], ["--layers", "1-"], ["--site", "nope"], ["--positions", "last"], []])
def test_wrong_usage(folder, wrong, capsys):
    with pytest.raises(SystemExit) as e:
        main(["patch", *question(folder), *wrong] if wrong else ["patch"])
    assert e.value.code == 2 and "usage: conewise patch" in capsys.readouterr().err


# ---- sandbox ---------------------------------------------------------------------------------------
@linux
def test_box(run, folder, tmp_path):
    (tmp_path / "a.py").write_text("print('layers', m.n_layers)\nopen('kept.txt', 'w').write('1')\nresult = [1, 2]\nm = None")
    (tmp_path / "b.py").write_text("print(m.n_heads)\nraise SystemExit('stop')")
    files = [tmp_path / "a.py", tmp_path / "b.py"]
    out, err = run("box", "--model", folder, "--out", tmp_path / "out", *files, status=1)
    kept = next((tmp_path / "out").rglob("kept.txt"))
    assert out == f"== {files[0]}\nlayers 3\nresult = [1, 2]\nwrote {kept}\n== {files[1]}\n4\n"
    assert "stop" in err and re.search(r"a\.py: ok, started in \d+ ms", err) and "b.py: error" in err


@linux
def test_box_reads_stdin(run, monkeypatch, tmp_path):
    monkeypatch.setattr("sys.stdin", (tmp_path / "in.py").open("w+"))
    sys.stdin.write("result = 6 * 7")
    sys.stdin.seek(0)
    data, _ = run("box", "-", "--json")
    assert data["ok"] and data["runs"][0]["value"] == 42 and data["runs"][0]["isolation"]["network"]


@linux
def test_doctor(run):
    data, _ = run("doctor", "--json")
    assert data["versions"]["conewise"] == cw.__version__ and data["cpu"]["count"] >= 1 and "cpu" in data["devices"]
    assert isinstance(data["sandbox"]["strict"], bool)
    text, _ = run("doctor")
    assert "sandbox:" in text and "network" in text


# ---- capsules --------------------------------------------------------------------------------------
def test_capsules(run, tmp_path):
    (tmp_path / "inputs").mkdir()
    (tmp_path / "experiment.py").write_text(EXPERIMENT)
    (tmp_path / "inputs" / "prompts.json").write_text('{"clean": [[5, 6, 7, 8]], "corrupt": [[5, 9, 7, 8]]}')
    cone = tmp_path / "x.cone"
    text, _ = run("pack", tmp_path, cone, "--title", "My \x1b[31mtitle")
    assert "wrote" in text and cone.exists()
    text, _ = run("show", cone)
    assert "My ?[31mtitle" in text and "inputs/prompts.json" in text and "  effect: [[" in text  # no escape codes
    assert run("show", cone, "--code")[0].strip() == EXPERIMENT.strip()
    results = run("show", cone, "--json")[0]["results"]
    data, err = run("run", cone, "--out", tmp_path / "kept", "--json")
    assert data == results and "progress" in err and (tmp_path / "kept" / "rerun.json").exists()
    (tmp_path / "results.json").write_text(json.dumps(results | {"undefined": 1}))
    run("pack", tmp_path, tmp_path / "wrong.cone", "--no-run")
    data, _ = run("verify", tmp_path / "wrong.cone", "--json", status=1)
    assert data["ok"] is False and data["first"] == [{"where": "undefined", "expected": 1, "got": "NaN"}]
    assert "not a sound capsule" in run("show", tmp_path / "experiment.py", status=2)[1]


# ---- the program -----------------------------------------------------------------------------------
def test_version_and_module(tmp_path):
    p = subprocess.run(
        [sys.executable, "-m", "conewise.cli", "--version"], env=ENV, capture_output=True, text=True, cwd=tmp_path
    )
    assert (p.returncode, p.stdout) == (0, f"conewise {cw.__version__}\n"), p.stderr


def test_benchmarks_can_add_a_command(run, monkeypatch):
    """``bench`` appears when a module of that name is there, and is no problem when it is not."""

    def add_parser(commands):
        commands.add_parser("bench").set_defaults(func=lambda args: (0, {"fast": True}, "fast"), json=False)

    monkeypatch.setitem(sys.modules, "conewise.bench", types.SimpleNamespace(add_parser=add_parser))
    assert run("bench")[0] == "fast\n"
    monkeypatch.setitem(sys.modules, "conewise.bench", None)  # importing it raises ImportError
    with pytest.raises(SystemExit):
        main(["bench"])


def test_the_guide_shows_real_commands():
    """Every ``conewise`` command in docs/agents.md is one that the parser accepts."""
    guide = (Path(__file__).parents[1] / "docs" / "agents.md").read_text()
    commands = re.findall(r"^conewise (.+)$", guide.replace("\\\n", " "), re.M)
    assert len(commands) >= 5
    for line in commands:
        _parser().parse_args(shlex.split(line, comments=True))
