"""The MIB module must reproduce the official pipeline: prompts, metrics, and file format."""

import hashlib
import json

import pytest
import torch

from conewise import mib
from conewise.edges import EdgeKernel, EdgeLayout

from .models import tiny
from .test_edges import batch

# Number of prompts and a hash of every token id and label that the official pipeline
# (MIB-circuit-track with TransformerLens 2.15) feeds the model.
OFFICIAL = {
    "ioi/gpt2/train": (10000, "64291192e1a76683"),
    "ioi/gpt2/validation": (10000, "747a1821c2bffdff"),
    "ioi/gpt2/test": (1000, "1bd8cf9d7b20933e"),
    "ioi/qwen2.5/train": (10000, "af71dc64b10ce27f"),
    "ioi/qwen2.5/validation": (10000, "8d4ecc220ac8ab96"),
    "ioi/qwen2.5/test": (1000, "124fd0d4ef9ae736"),
    "mcqa/qwen2.5/train": (110, "2764e90fb014ee43"),
    "mcqa/qwen2.5/validation": (50, "f8c1e7cf5dcd501b"),
    "mcqa/qwen2.5/test": (50, "1f00ec0f23e5aaaa"),
}


@pytest.mark.slow
@pytest.mark.parametrize("key", OFFICIAL)
def test_prompts_are_token_for_token_the_official_ones(key):
    pytest.importorskip("datasets")
    from transformers import AutoTokenizer

    task, model, split = key.split("/")
    try:
        b = mib.load_pairs(task, split, AutoTokenizer.from_pretrained(mib.MODELS[model]))
    except (OSError, ConnectionError) as e:
        pytest.skip(f"needs the Hugging Face Hub: {e}")
    h = hashlib.sha256()
    for i in range(len(b)):
        n = int(b.last[i]) + 1
        h.update(json.dumps([b.clean[i, :n].tolist(), b.corrupt[i, :n].tolist(), b.answers[i].tolist()]).encode())
    assert (len(b), h.hexdigest()[:16]) == OFFICIAL[key]


def test_areas_match_the_official_formula():
    def official(faithfulnesses):  # evaluate_area_under_curve in MIB-circuit-track, linear scale
        percentages = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1)
        area_under = area_from_1 = 0.0
        for i in range(len(faithfulnesses) - 1):
            x_1, x_2 = percentages[i], percentages[i + 1]
            a, b = faithfulnesses[i], faithfulnesses[i + 1]
            area_from_1 += (x_2 - x_1) * ((abs(1.0 - a) + abs(1.0 - b)) / 2)
            area_under += (x_2 - x_1) * ((a + b) / 2)
        return area_under, area_from_1

    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        f = (3 * torch.randn(9, generator=g)).tolist()
        assert mib.areas(f) == pytest.approx(official([*f, 1.0]))
    assert mib.areas([1.0] * 9) == pytest.approx((0.999, 0.0))
    with pytest.raises(ValueError):
        mib.areas([1.0] * 8)


def test_known_faithfulness_curve_gives_the_published_score():
    """IterReLin's GPT-2 circuits: faithfulness measured by us, CPR and CMD as printed by their authors."""
    f = [0.679, 1.540, 3.507, 5.899, 9.205, 10.779, 11.420, 11.623, 11.621]
    cpr, cmd = mib.areas(f)
    assert cpr == pytest.approx(8.756, abs=2e-3) and cmd == pytest.approx(7.758, abs=2e-3)


def test_score_of_full_and_empty_circuits():
    model = tiny("gpt2")
    k = EdgeKernel.from_hf(model)
    b = batch(model.config.vocab_size)
    empty = {p: torch.zeros_like(k.layout.real) for p in mib.FRACTIONS}
    s = mib.score(k, empty, b)
    assert s.faithfulness == pytest.approx([0.0] * 9, abs=1e-5) and s.cmd == pytest.approx(0.999 - 0.25, abs=1e-5)
    too_big = dict(empty)
    too_big[0.001] = k.layout.real
    with pytest.raises(ValueError, match="limit"):
        mib.score(k, too_big, b)
    with pytest.raises(ValueError, match="no circuit"):
        mib.score(k, {0.5: empty[0.5]}, b)


def test_circuit_files_round_trip_in_the_official_layout(tmp_path):
    lay = EdgeLayout(3, 4)
    g = torch.Generator().manual_seed(0)
    circuits = {p: lay.prune((torch.rand(lay.n_src, lay.n_dst, generator=g) < p) & lay.real) for p in mib.FRACTIONS}
    paths = mib.save_circuits(tmp_path / "ioi_gpt2", circuits, lay, 32)
    assert [p.name for p in paths] == [f"{p}_edges.pt" for p in mib.FRACTIONS]
    d = torch.load(paths[-1], weights_only=True)
    assert set(d) == {"cfg", "src_nodes", "dst_nodes", "edges_scores", "edges_in_graph", "nodes_in_graph"}
    assert d["edges_scores"].shape == d["edges_in_graph"].shape == (lay.n_src, lay.n_dst)
    back = mib.load_circuits(tmp_path / "ioi_gpt2")
    assert all(torch.equal(back[p], circuits[p]) for p in mib.FRACTIONS)


@pytest.mark.parametrize("objective", ("match", "maximise"))
@pytest.mark.parametrize("device", ("cpu", "cpu,cpu"))
def test_the_bench_command_searches_and_scores(tmp_path, monkeypatch, capsys, objective, device):
    """With a tiny model in place of the real one, whole and split over two devices."""
    import copy

    import transformers

    from conewise.cli import main

    model = tiny("llama")
    b = batch(model.config.vocab_size, n=12, lengths=(9, 8, 7) * 4)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: copy.deepcopy(model))
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: None)
    monkeypatch.setattr(mib, "load_pairs", lambda task, split, tokenizer, limit=None: b)
    common = ["--model", "llama3", "--task", "ioi", "--device", device, "--json"]
    out = tmp_path / "circuits"
    how = ["--objective", objective, "--steps", "2", "--full-precision"]
    assert main(["bench", "search", *how, "--out", str(out), *common]) == 0
    assert len(json.loads(capsys.readouterr().out)["files"]) == 9
    assert main(["bench", "score", str(out), *common]) == 0
    found = json.loads(capsys.readouterr().out)
    want = mib.score(EdgeKernel.from_hf(model), mib.load_circuits(out), b)
    assert found["cpr"] == pytest.approx(want.cpr, abs=1e-4) and found["cmd"] == pytest.approx(want.cmd, abs=1e-4)
