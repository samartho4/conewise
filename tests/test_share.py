"""Circuits as files and on the Hugging Face Hub."""

import json
import math
import pickle
from dataclasses import replace
from types import SimpleNamespace

import huggingface_hub
import pytest
import torch

import conewise as cw
from conewise import mib, share
from conewise.edges import EdgeLayout

from .models import tiny


class Words:
    """A tokenizer with one word per token."""

    pad_token_id, eos_token_id, bos_token_id = 0, 0, None

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [int(w[1:]) for w in text.split()]}

    def decode(self, ids):
        return " ".join(f"w{i}" for i in ids)


@pytest.fixture(scope="module")
def m():
    return cw.Model(tiny("gpt2"), Words())


def pair_of(m, seed=5, n=32):
    g = torch.Generator().manual_seed(seed)
    clean = torch.randint(3, 97, (n, 8), generator=g)
    corrupt = clean.clone()
    corrupt[:, 3] = torch.randint(3, 97, (n,), generator=g)
    return m.pair(clean, corrupt, torch.randint(3, 50, (n,), generator=g), torch.randint(50, 97, (n,), generator=g))


@pytest.fixture(scope="module")
def circuit(m):
    return m.circuit(pair_of(m), 0.1, steps=2)


def test_a_saved_circuit_comes_back_the_same(circuit, tmp_path):
    folder = circuit.save(tmp_path / "mine", title="One word decides")
    assert sorted(f.name for f in folder.iterdir()) == ["README.md", "circuit.pt"]
    for source in (folder, str(folder / "circuit.pt")):
        back = cw.Circuit.load(source)
        assert torch.equal(back.mask, circuit.mask) and torch.equal(back.effect, circuit.effect)
        assert back.edges() == circuit.edges() and repr(back) == repr(circuit) and back.to_html() == circuit.to_html()
        for name in ("layout", "faithfulness", "prompts", "held_out", "model", "d_model", "examples"):
            assert getattr(back, name) == getattr(circuit, name)


def test_a_circuit_can_be_tested_on_other_prompts(m, circuit):
    other = pair_of(m, seed=6, n=20)
    c = m.measure(circuit, other)
    assert torch.equal(c.mask, circuit.mask) and c.prompts == 20 and c.held_out is None and "on 20 prompts" in repr(c)
    k = cw.EdgeKernel.from_hf(m.hf)
    b = cw.PairBatch(other.clean, other.corrupt, other.read, other.metric.tokens)
    full, empty, mine = (k.score(x, b).mean() for x in (k.full_mask(), k.empty_mask(), c.mask))
    assert float((mine - empty) / (full - empty)) == pytest.approx(c.faithfulness, abs=0.02)
    assert m.measure(circuit, pair_of(m)).faithfulness != c.faithfulness


def test_files_of_the_benchmark_are_read_too(m, circuit, tmp_path):
    mib.save_circuits(tmp_path, {0.1: circuit.mask}, circuit.layout, circuit.d_model)
    c = cw.Circuit.load(tmp_path, "0.1_edges.pt")
    assert torch.equal(c.mask, circuit.layout.prune(circuit.mask))
    assert (
        not c.measured and math.isnan(c.faithfulness) and "not measured yet" in repr(c) and "not measured yet" in c._repr_svg_()
    )
    assert len(c.edges()) == len(c) and all(e["effect"] is None for e in c.edges()) and "->" in c.to_dot()
    with pytest.raises(ValueError, match="no numbers yet"):
        c.to_html()
    with pytest.raises(ValueError, match="no numbers yet"):
        c.push_to_hub("someone/something")
    measured = m.measure(c, pair_of(m))
    assert measured.measured and all(e["effect"] is not None for e in measured.edges())


def test_what_is_not_a_circuit_is_refused(m, circuit, tmp_path):
    good = torch.load(circuit.save(tmp_path / "good") / "circuit.pt", weights_only=True)
    bad = {
        "a list": [1, 2, 3],
        "no edges": {k: v for k, v in good.items() if k != "edges_in_graph"},
        "other names": good | {"src_nodes": ["input", *good["src_nodes"][:0:-1]]},
        "another shape": good | {"edges_in_graph": good["edges_in_graph"][:-1]},
        "other scores": good | {"edges_scores": good["edges_scores"][:, :-1]},
    }
    for name, data in bad.items():
        torch.save(data, tmp_path / "bad.pt")
        with pytest.raises(ValueError, match="not a circuit that conewise can read"):
            cw.Circuit.load(tmp_path / "bad.pt")
            pytest.fail(name)

    class Trap:
        def __reduce__(self):
            return (open, (str(tmp_path / "ran"), "w"))

    torch.save(good | {"about": Trap()}, tmp_path / "trap.pt")
    (tmp_path / "plain.pt").write_bytes(pickle.dumps(Trap()))
    for name in ("trap.pt", "plain.pt"):
        with pytest.raises(ValueError, match="not a circuit"):
            cw.Circuit.load(tmp_path / name)
    assert not (tmp_path / "ran").exists()  # nothing in a file is ever run


def test_a_circuit_of_another_model_is_noticed(m, circuit, monkeypatch):
    other = replace(circuit, layout=EdgeLayout(9, 5))
    with pytest.raises(ValueError, match="a model with 9 layers of 5 heads"):
        m.measure(other, pair_of(m))
    monkeypatch.setattr(m.hf.config, "_name_or_path", "org/this")
    with pytest.warns(UserWarning, match="found in org/that, and this model is org/this"):
        m.measure(replace(circuit, model="org/that"), pair_of(m))


def test_the_page_says_what_was_found_and_nothing_in_a_prompt_can_change_it(circuit):
    text = share.page(circuit, "Two\nlines", "me/it")
    assert text.startswith("---\nlibrary_name: conewise\n") and "# Two lines\n" in text
    assert f"{len(circuit):,} of the {circuit.layout.n_edges:,} connections" in text and "that the search did not see" in text
    assert 'cw.Circuit.load("me/it")' in text
    assert text.count("\n| `") == 12
    rude = replace(circuit, model="org/name", examples=[["a | b\n# c", "`x`", "<img src=x>", "[y](z)"]])
    text = share.page(rude)
    assert "# A circuit in org/name" in text and "https://huggingface.co/org/name" in text
    row = next(line for line in text.splitlines() if line.startswith("| a"))
    assert row.count("|") == 5 and not any(x in row for x in ("`", "<img", "[", "# c"))


def test_folders_of_this_machine_stay_out_of_the_page(m, tmp_path, monkeypatch):
    for name, kept in (("openai-community/gpt2", True), (str(tmp_path), False), ("./models/mine", False), ("gpt2", True)):
        monkeypatch.setattr(m.hf.config, "_name_or_path", name)
        c = m.circuit(pair_of(m), 0.1, steps=1)
        assert c.model == (name if kept else "") and len(c.examples) == 4
        assert c.examples[0][0].startswith("w") and len(c.examples[0][0].split()) == 8


def test_sharing_on_the_hub(circuit, monkeypatch, tmp_path):
    calls = []

    class Api:
        def __init__(self, token=None):
            calls.append(("token", token))

        def create_repo(self, repo_id, private, exist_ok):
            calls.append(("create", repo_id, private, exist_ok))
            return SimpleNamespace(repo_id="me/" + repo_id)

        def upload_folder(self, repo_id, folder_path, commit_message):
            names = sorted(p.name for p in share.Path(folder_path).iterdir())
            calls.append(("upload", repo_id, names))
            assert 'load("me/one-word")' in (share.Path(folder_path) / "README.md").read_text()
            assert torch.equal(cw.Circuit.load(folder_path).mask, circuit.mask)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    assert circuit.push_to_hub("one-word", "One word", private=True, token="t") == "https://huggingface.co/me/one-word"
    assert calls == [("token", "t"), ("create", "one-word", True, True), ("upload", "me/one-word", ["README.md", "circuit.pt"])]


def test_opening_from_the_hub(circuit, monkeypatch, tmp_path):
    folder, asked = circuit.save(tmp_path / "remote"), []

    def download(repo_id, file, revision=None):
        asked.append((repo_id, file, revision))
        if repo_id != "me/one-word":
            raise huggingface_hub.errors.HFValidationError("no")
        return str(folder / "circuit.pt")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    assert torch.equal(cw.Circuit.load("me/one-word", revision="abc").mask, circuit.mask)
    with pytest.raises(FileNotFoundError, match="no circuit.pt in a folder or in a repository"):
        cw.Circuit.load("nothing/here")
    assert asked == [("me/one-word", "circuit.pt", "abc"), ("nothing/here", "circuit.pt", None)]


@pytest.mark.slow
def test_a_published_circuit_can_be_opened_and_tested():
    m = cw.load("openai-community/gpt2")
    c = cw.Circuit.load("samartho4/conewise-mib-circuits", "circuits/abs-True/ioi_gpt2/0.01_edges.pt")
    assert len(c) == 323 and not c.measured
    names = [("Alice", "Bob"), ("Tom", "Sarah"), ("Emma", "James"), ("Paul", "Anna"), ("Kate", "Mark"), ("John", "Mary")]
    start = "When {a} and {b} went to the store, {s} gave a drink to"
    clean = [start.format(a=a, b=b, s=a) for a, b in names]
    corrupt = [start.format(a=a, b=b, s=b) for a, b in names]
    c = m.measure(c, m.pair(clean, corrupt, [f" {b}" for _, b in names], [f" {a}" for a, _ in names]))
    assert 0.7 < c.faithfulness < 1.3 and c.model == "openai-community/gpt2"
    assert c.examples[0] == [clean[0], corrupt[0], " Bob", " Alice"]


def test_the_note_inside_a_file_is_plain_text(circuit, tmp_path):
    about = torch.load(circuit.save(tmp_path, "T") / "circuit.pt", weights_only=True)["about"]
    assert json.loads(about)["title"] == "T"
