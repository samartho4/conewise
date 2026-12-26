"""A capsule must run anywhere, reproduce its results, and unpack without touching anything else."""

import hashlib
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from conewise import capsule
from conewise.capsule import CapsuleError, compare

from .models import tiny

EXPERIMENT = '''"""Patch a tiny random model

It is built from a config, so nothing has to be downloaded."""

import json

import torch
from transformers import AutoConfig, AutoModelForCausalLM


def main(cw):
    print("progress, and the package is", cw.__file__)
    prompts = json.load(open("inputs/prompts.json"))
    torch.manual_seed(0)
    config = AutoConfig.for_model("gpt2", vocab_size=97, n_embd=32, n_layer=2, n_head=4, n_positions=64,
                                  bos_token_id=1, eos_token_id=2)
    m = cw.Model(AutoModelForCausalLM.from_config(config))
    pair = m.pair(torch.tensor(prompts["clean"]), torch.tensor(prompts["corrupt"]), torch.tensor([3]), torch.tensor([4]))
    grid = m.patch(pair, "z")
    return {"effect": grid.effect(), "top": grid.top(2), "undefined": float("nan")}
'''


def tokenizer():
    """One token per word: enough to test everything that goes through text."""
    words = ["<pad>", "<bos>", "<eos>", "<unk>", *"when john and mary went to the store gave a drink book ann".split()]
    core = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=core, pad_token="<pad>", bos_token="<bos>", eos_token="<eos>", unk_token="<unk>"
    )


def save_tiny(folder, seed=0):
    """A tiny random model with a tokenizer, as a folder that ``cw.load`` can read."""
    tiny("gpt2", seed).save_pretrained(folder)
    tokenizer().save_pretrained(folder)
    return folder


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    folder = tmp_path_factory.mktemp("source")
    (folder / "inputs").mkdir()
    (folder / "experiment.py").write_text(EXPERIMENT)
    (folder / "inputs" / "prompts.json").write_text('{"clean": [[5, 6, 7, 8]], "corrupt": [[5, 9, 7, 8]]}')
    return folder


@pytest.fixture(scope="module")
def packed(source, tmp_path_factory):
    path = tmp_path_factory.mktemp("packed") / "x.cone"
    capsule.pack(source, path)
    return path


# ---- packing, running, verifying -------------------------------------------------------------------
def test_what_is_in_a_capsule(packed):
    about = capsule.show(packed)
    assert about["title"] == "Patch a tiny random model" and about["source"] == EXPERIMENT
    assert {"python", "conewise", "torch", "transformers"} <= set(about["versions"]) and about["created"].startswith("20")
    assert set(about["files"]) == {"manifest.json", "experiment.py", "inputs/prompts.json", "results.json", "__main__.py"}
    assert torch.tensor(about["results"]["effect"]).shape == (2, 4) and about["results"]["undefined"] == "NaN"
    with zipfile.ZipFile(packed) as z:
        hashes = json.loads(z.read("manifest.json"))["sha256"]
        assert {n: hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if n != "manifest.json"} == hashes
        assert {"conewise/__init__.py", "conewise/engine.py", "conewise/LICENSE"} <= set(hashes)


def test_it_runs_where_conewise_is_not_installed(packed, tmp_path):
    """``python x.cone`` with every other conewise out of reach, from an unrelated folder."""
    (tmp_path / "conewise.py").write_text("raise ImportError('this is not the conewise in the capsule')")
    env = os.environ | {"PYTHONPATH": str(tmp_path)}  # found before any installed package
    p = subprocess.run([sys.executable, packed, "--verify"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert json.loads(p.stdout) == capsule.show(packed)["results"]  # stdout has the results and nothing else
    assert "progress" in p.stderr and "values agree" in p.stderr
    package = Path(p.stderr.split("the package is ")[1].splitlines()[0])
    assert package.parts[-2:] == ("conewise", "__init__.py") and not package.exists()  # it was in a temporary folder


def test_missing_packages_are_named(packed, tmp_path):
    (tmp_path / "torch.py").write_text("raise ModuleNotFoundError(\"No module named 'torch'\", name='torch')")
    p = subprocess.run([sys.executable, packed], env=os.environ | {"PYTHONPATH": str(tmp_path)}, capture_output=True, text=True)
    assert p.returncode == 2 and p.stdout == ""
    assert f"needs the package torch; its author used torch=={capsule.show(packed)['versions']['torch']}" in p.stderr


def test_run_leaves_a_record(packed, tmp_path):
    results = capsule.run(packed, tmp_path / "out")
    record = json.loads((tmp_path / "out" / "rerun.json").read_text())
    assert record["results"] == results and record["versions"]["torch"] and record["seconds"] > 0
    with pytest.raises(CapsuleError, match="not empty"):
        capsule.run(packed, tmp_path / "out")


def test_verify_finds_what_changed(packed, source, tmp_path):
    results = capsule.show(packed)["results"]
    results["effect"][1][2] += 0.5
    results["extra"] = "from the author"
    folder = shutil.copytree(source, tmp_path / "changed")
    (folder / "results.json").write_text(json.dumps(results))
    capsule.pack(folder, tmp_path / "changed.cone", run=False)
    outcome = capsule.verify(tmp_path / "changed.cone")
    assert not outcome.ok and outcome.different == 2 and outcome.compared == 16
    assert [d["where"] for d in outcome.first] == ["effect[1][2]", "extra"] and "2 of 16 values differ" in str(outcome)
    assert capsule.verify(packed).ok


def test_without_results_there_is_nothing_to_verify(source, tmp_path):
    capsule.pack(source / "experiment.py", tmp_path / "script.cone", run=False)
    with pytest.raises(CapsuleError, match="nothing to compare"):
        capsule.verify(tmp_path / "script.cone")


@pytest.mark.parametrize(
    "code,message",
    [
        ("x = 1", "must define main"),
        ("def main(): return {}", "must define main"),
        ("def main(cw) return", "not valid Python"),
        ("def main(cw): return 3", "must return a dictionary, not int"),
        ("def main(cw): return {'n': 1 / 0}", "ZeroDivisionError"),
    ],
)
def test_an_experiment_that_does_not_work_is_not_packed(code, message, tmp_path):
    (tmp_path / "bad.py").write_text(code)
    with pytest.raises(CapsuleError, match=message):
        capsule.pack(tmp_path / "bad.py", tmp_path / "bad.cone")
    assert sorted(os.listdir(tmp_path)) == ["bad.py"]


def test_inputs_need_portable_names(source, tmp_path):
    folder = shutil.copytree(source, tmp_path / "odd")
    (folder / "inputs" / "a:b").write_text("")
    with pytest.raises(CapsuleError, match="inputs/a:b"):
        capsule.pack(folder, tmp_path / "odd.cone", run=False)
    assert not (tmp_path / "odd.cone").exists()


def test_a_rerun_loads_the_revision_the_author_used(tmp_path, monkeypatch):
    """The capsule names the model as the hub knows it, and still works after the hub's main branch moved."""
    first, second = "1" * 40, "2" * 40
    repo = tmp_path / "hub" / "models--me--tiny"
    for seed, revision in enumerate((first, second)):
        save_tiny(repo / "snapshots" / revision, seed)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(first)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    (tmp_path / "e.py").write_text("""
def main(cw):
    m = cw.load("me/tiny")
    pair = m.pair("when john and mary", "when ann and mary", " store", " drink")
    return {"effect": m.patch(pair).effect()}
""")
    manifest = capsule.pack(tmp_path / "e.py", tmp_path / "e.cone")
    assert manifest["models"] == [{"id": "me/tiny", "revision": first}]
    (repo / "refs" / "main").write_text(second)
    assert capsule.verify(tmp_path / "e.cone").ok
    assert capsule.pack(tmp_path / "e.py", tmp_path / "new.cone")["models"][0]["revision"] == second
    assert not compare(*(capsule.show(tmp_path / f)["results"] for f in ("e.cone", "new.cone"))).ok


# ---- archives that are not what they claim ---------------------------------------------------------
def rebuild(packed, out, add=(), drop=(), change=None, listed=True):
    """A copy of a capsule with other members.  With ``listed`` the manifest vouches for what is added."""
    with zipfile.ZipFile(packed) as z:
        members = [(zipfile.ZipInfo(n), z.read(n)) for n in z.namelist() if n not in drop]
    members = [(i, change(i.filename, data) if change else data) for i, data in members]
    for name, data, mode in add:
        info = zipfile.ZipInfo("placeholder")
        info.filename = info.orig_filename = name  # as it is: ZipInfo() would tidy it up
        info.external_attr = mode << 16
        members.append((info, data))
    if listed and add:
        manifest = next(json.loads(data) for i, data in members if i.filename == "manifest.json")
        manifest["sha256"] |= {name: hashlib.sha256(data).hexdigest() for name, data, _ in add}
        members = [(i, json.dumps(manifest).encode() if i.filename == "manifest.json" else data) for i, data in members]
    with zipfile.ZipFile(out, "w") as z:
        for info, data in members:
            z.writestr(info, data)
    return out


REGULAR, LINK = stat.S_IFREG | 0o644, stat.S_IFLNK | 0o777


@pytest.mark.parametrize(
    "name,mode",
    [
        ("../evil", REGULAR),
        ("inputs/../../evil", REGULAR),
        ("/evil", REGULAR),
        ("inputs\\evil", REGULAR),
        ("C:evil", REGULAR),
        ("inputs//evil", REGULAR),
        ("./evil", REGULAR),
        ("inputs/evil/", stat.S_IFDIR | 0o755),
        ("evil", LINK),
        ("evil", stat.S_IFIFO | 0o644),
        ("evil\n", REGULAR),
    ],
)
def test_odd_names_and_links_are_refused(packed, tmp_path, name, mode):
    bad = rebuild(packed, tmp_path / "bad.cone", add=[(name, b"/etc", mode)])
    for use in (lambda: capsule.extract(bad, tmp_path / "out" / "deep"), lambda: capsule.show(bad)):
        with pytest.raises(CapsuleError, match="refused"):
            use()
    assert sorted(os.listdir(tmp_path)) == ["bad.cone"]  # nothing was unpacked, inside or outside


@pytest.mark.filterwarnings("ignore:Duplicate name")
def test_files_must_be_the_ones_that_were_packed(packed, tmp_path):
    def broken(match, **how):
        with pytest.raises(CapsuleError, match=match):
            capsule.extract(rebuild(packed, tmp_path / "bad.cone", **how), tmp_path / "out")
        assert not (tmp_path / "out").exists()

    broken("damaged: experiment.py", change=lambda n, data: data + b" " if n == "experiment.py" else data)
    broken("not the ones", add=[("inputs/more.txt", b"", REGULAR)], listed=False)
    broken("not the ones", add=[("experiment.py", b"", REGULAR)], listed=False)
    broken("not the ones", drop=["inputs/prompts.json"])
    broken("no manifest", drop=["manifest.json"])
    broken("format 99", change=lambda n, data: b'{"format": 99}' if n == "manifest.json" else data)
    broken("not a sound", change=lambda n, data: b"[]" if n == "manifest.json" else data)
    raw = bytearray(packed.read_bytes())
    start = raw.index(b"experiment.py") + 40  # inside the compressed script
    raw[start : start + 20] = bytes(20)
    for content in (b"not a zip file", bytes(raw), packed.read_bytes()[:-30]):
        (tmp_path / "broken.cone").write_bytes(content)
        with pytest.raises(CapsuleError, match="not a sound capsule|damaged"):
            capsule.show(tmp_path / "broken.cone")


def test_size_is_limited(packed, source, tmp_path, monkeypatch):
    big = rebuild(packed, tmp_path / "big.cone", add=[("inputs/zeros", bytes(3_000_000), REGULAR)])
    raw = bytearray(big.read_bytes())
    entry = raw.rindex(b"PK\x01\x02", 0, raw.rindex(b"inputs/zeros"))
    struct.pack_into("<I", raw, entry + 24, 10)  # the table of contents now claims 10 bytes
    (tmp_path / "liar.cone").write_bytes(raw)
    with pytest.raises(CapsuleError):
        capsule.extract(tmp_path / "liar.cone", tmp_path / "liar")
    assert not (tmp_path / "liar").exists()
    monkeypatch.setattr(capsule, "MAX_BYTES", 2_000_000)
    with pytest.raises(CapsuleError, match="larger than"):
        capsule.extract(big, tmp_path / "out")
    monkeypatch.setattr(capsule, "MAX_FILES", 5)
    with pytest.raises(CapsuleError, match="larger than"):
        capsule.show(packed)
    with pytest.raises(CapsuleError, match="at most"):
        capsule.pack(source, tmp_path / "x.cone", run=False)


# ---- comparing -------------------------------------------------------------------------------------
def test_compare():
    same = {"a": [1.0, 2], "b": {"c": "x", "d": None, "e": True}, "n": "NaN"}
    assert compare(same, json.loads(json.dumps(same))).ok
    assert compare({"a": 1.0}, {"a": 1.0009}).ok and not compare({"a": 1.0}, {"a": 1.01}).ok
    assert compare({"a": 0.0}, {"a": 0.00009}).ok and compare({"a": 1}, {"a": 1.0}).ok
    assert compare({"a": 1.0}, {"a": 1.01}, rtol=0.1).ok
    for a, b, where in [
        ({"a": [1, 2]}, {"a": [1]}, "a"),
        ({"a": {"b": 1}}, {"a": {}}, "a.b"),
        ({}, {"new": 1}, "new"),
        ({"a": 1.0}, {"a": "NaN"}, "a"),
        ({"a": True}, {"a": 1}, "a"),
        ([{"x": 1}], [{"x": 2}], "[0].x"),
    ]:
        outcome = compare(a, b)
        assert not outcome.ok and outcome.first[0]["where"] == where
    many = compare({"a": [0.0] * 100}, {"a": [1.0] * 100})
    assert many.different == many.compared == 100 and len(many.first) == 5
