"""Circuit search on tiny models: budgets, reproducibility and resuming."""

import pytest
import torch

import conewise as cw
from conewise.circuits import CircuitSearch, SearchConfig, attribute_edges, top_edges
from conewise.mib import budget

from .models import tiny
from .test_edges import batch

SIZES = (0.5, 0.2, 0.05)


@pytest.fixture(scope="module")
def problem():
    model = tiny("llama")
    k = cw.EdgeKernel.from_hf(model)
    lengths = [9, 8, 7, 9] * 8
    train = batch(model.config.vocab_size, n=32, lengths=lengths, seed=1)
    valid = batch(model.config.vocab_size, n=16, lengths=lengths[:16], seed=2)
    return k, train, valid


def search(problem, **kw):
    k, train, valid = problem
    checkpoint = kw.pop("checkpoint", None)
    return CircuitSearch(k, train, valid, SearchConfig(sizes=SIZES, batch_size=8, **kw), checkpoint=checkpoint)


def test_top_edges_only_picks_real_edges(problem):
    k = problem[0]
    m = top_edges(torch.randn(k.layout.n_src, k.layout.n_dst), 40, k.layout.real)
    assert m.sum() == 40 and not (m & ~k.layout.real).any()


def test_one_step_attribution_is_the_gradient_at_the_full_model(problem):
    k, train, _ = problem
    g = sum(k.value_and_grad(k.full_mask(), train.take(torch.tensor([i])))[1] for i in range(4)) / 4
    torch.testing.assert_close(attribute_edges(k, train, limit=4), g, atol=1e-5, rtol=1e-3)


def test_respects_budgets_and_beats_one_shot_attribution(problem):
    k = problem[0]
    s = search(problem, steps=40)
    found = s.run()
    one_shot = {c.size: c for c in s.state.candidates[: len(SIZES)]}
    assert sorted(found) == sorted(SIZES)
    for size, mask in found.items():
        assert mask.sum() <= budget(k.layout, size) and not (mask & ~k.layout.real).any()
        assert s.evaluate(mask, size).faithfulness >= one_shot[size].faithfulness - 1e-5
    assert s.evaluate(found[0.5], 0.5).faithfulness > 1.2 * one_shot[0.5].faithfulness


def test_larger_budgets_never_score_worse(problem):
    s = search(problem, steps=8)
    found = s.run()
    values = [s.evaluate(found[p], p).faithfulness for p in sorted(found)]
    assert all(b >= a - 1e-5 for a, b in zip(values, values[1:]))


def test_same_seed_same_result(problem):
    a, b = search(problem, steps=6).run(), search(problem, steps=6).run()
    assert all(torch.equal(a[p], b[p]) for p in a)


def test_resuming_from_a_checkpoint_gives_the_same_result(problem, tmp_path):
    whole = search(problem, steps=60).run()
    path = tmp_path / "s.ckpt"
    s = search(problem, steps=60, checkpoint=path)

    class Stop(Exception):
        pass

    def stop(message):
        if message.startswith("size 0.2") and "step 50" in message:
            raise Stop

    s.progress = stop
    with pytest.raises(Stop):  # interrupted before this step was saved: resumes from the save before it
        s.run()
    resumed = search(problem, steps=60, checkpoint=path)
    assert resumed.state.stage == 1
    out = resumed.run()
    assert all(torch.equal(out[p], whole[p]) for p in whole)


def test_bad_settings_are_refused(problem):
    k, train, valid = problem
    with pytest.raises(ValueError, match="objective"):
        cw.find_circuit(k, train, 0.1, "nope")
    with pytest.raises(ValueError, match="large to small"):
        CircuitSearch(k, train, valid, SearchConfig(sizes=(0.1, 0.5)))


@pytest.fixture(scope="module")
def pair():
    """A tiny model and prompts as a user would build them."""
    m = cw.Model(tiny("gpt2"))
    g = torch.Generator().manual_seed(5)
    clean = torch.randint(3, 97, (32, 8), generator=g)
    corrupt = clean.clone()
    corrupt[:, 3] = torch.randint(3, 97, (32,), generator=g)
    return m, m.pair(clean, corrupt, torch.randint(3, 50, (32,), generator=g), torch.randint(50, 97, (32,), generator=g))


def test_a_circuit_in_one_call(pair):
    m, p = pair
    lines = []
    c = m.circuit(p, 0.1, steps=3, progress=lines.append)
    lay = c.layout
    assert 0 < len(c) <= budget(lay, 0.1) and c.held_out and c.prompts == 8 and lines
    edges = c.edges()
    assert len(edges) == len(c) and len(c.edges(3)) == 3
    assert [abs(e["effect"]) for e in edges] == sorted((abs(e["effect"]) for e in edges), reverse=True)
    for e in edges:
        assert c.mask[lay.src_names.index(e["source"]), lay.dst_names.index(e["target"])]
    assert c.heads().shape == (m.n_layers, m.n_heads)
    assert f"{len(c):,} of {lay.n_edges:,} edges" in repr(c) and "held-out" in repr(c)
    assert "digraph" in c.to_dot() and "<table" in c.to_html()


def test_the_faithfulness_of_a_circuit_can_be_checked_by_hand(pair):
    m, p = pair
    c = m.circuit(p.__class__(p.clean[:6], p.corrupt[:6], p.read[:6], cw.logit_diff(*p.metric.tokens[:6].T)), 0.2, steps=3)
    assert not c.held_out and c.prompts == 6  # too few prompts to hold some out
    k = cw.EdgeKernel.from_hf(m.hf)
    b = cw.PairBatch(p.clean[:6], p.corrupt[:6], p.read[:6], p.metric.tokens[:6])
    full, empty, mine = (k.score(x, b).mean() for x in (k.full_mask(), k.empty_mask(), c.mask))
    assert float((mine - empty) / (full - empty)) == pytest.approx(c.faithfulness, abs=0.02)


def test_a_circuit_can_be_built_by_hand(pair):
    m, p = pair
    c = m.circuit(p, 0.1, steps=1)
    same = m.circuit_from(c.edges())
    assert torch.equal(same.mask, c.mask) and same.layout == c.layout and not same.measured
    checked = m.measure(same, p)
    assert checked.faithfulness == pytest.approx(m.measure(c, p).faithfulness, abs=1e-6)
    few = m.circuit_from([("input", "m0"), ["m0", "a1.h0<q>"], {"source": "a1.h0", "target": "logits"}])
    assert len(few) == 3 and {(e["source"], e["target"]) for e in few.edges()} >= {("m0", "a1.h0<q>")}
    for bad in (("a1.h0", "a1.h1<q>"), ("m1", "m0"), ("logits", "m0"), ("a0.h0", "a1.h0"), ("a0.h99", "logits")):
        with pytest.raises(ValueError, match="no connection from"):
            m.circuit_from([bad])
    assert len(m.circuit_from([])) == 0


def test_the_layout_of_a_circuit_by_hand_is_that_of_the_kernel():
    for family in ("gpt2", "llama", "gpt_neox"):
        m = cw.Model(tiny(family))
        assert m.circuit_from([("input", "logits")]).layout == cw.EdgeKernel.from_hf(m.hf).layout


def test_the_search_hears_about_the_kinds_of_prompts(pair, monkeypatch):
    m, p = pair
    answer, foil = p.metric.tokens.T
    kinds = ["is" if i % 4 else "are" for i in range(32)]
    q = m.pair(p.clean, p.corrupt, answer, foil, kind=kinds)
    assert q.kind.tolist() == [0 if k == "are" else 1 for k in kinds]  # numbered in the order in which they come
    seen = []
    start = cw.MatchSearch.__init__

    def spy(self, kernel, train, *args, **kwargs):
        start(self, kernel, train, *args, **kwargs)
        seen.append((self.n_kinds, train))

    monkeypatch.setattr(cw.MatchSearch, "__init__", spy)
    m.circuit(p, 0.1, steps=1), m.circuit(q, 0.1, steps=1)
    assert [n for n, _ in seen] == [1, 2]
    train = seen[1][1]
    where = [(p.clean == row).all(1).nonzero().item() for row in train.clean]
    assert train.kind.tolist() == q.kind[where].tolist()  # still the right ones after the shuffle
    with pytest.raises(ValueError, match="32 prompts, but the kind of 3"):
        m.pair(p.clean, p.corrupt, answer, foil, kind=[1, 2, 3])


def test_the_search_can_run_on_other_devices_than_the_model(pair):
    m, p = pair
    here = m.circuit(p, 0.1, steps=2)
    kernel = m._kernel
    assert torch.equal(m.circuit(p, 0.1, steps=2, device="cpu").mask, here.mask) and m._kernel is kernel  # the same copy
    split = m.circuit(p, 0.1, steps=2, device=["cpu", "cpu"])
    assert m._kernel is not kernel and len(m._kernel.places) == 2
    assert torch.equal(split.mask, here.mask) and split.faithfulness == pytest.approx(here.faithfulness, abs=1e-3)
    m.circuit(p, 0.1, steps=2)
    assert len(m._kernel.places) == 1


def test_circuit_refuses_what_it_cannot_do(pair):
    m, p = pair
    with pytest.raises(ValueError, match="logit difference"):
        m.circuit(cw.Pair(p.clean, p.corrupt, p.read, cw.prob(p.clean[:, 0])))
    with pytest.raises(ValueError, match="between 0 and 1"):
        m.circuit(p, 5)
    with pytest.raises(ValueError, match="less than one edge"):
        m.circuit(p, 1e-6)


def test_a_search_can_go_on_from_finished_circuits(problem, tmp_path):
    k, train, valid = problem
    short = search(problem, steps=6)
    found = short.run()
    config = SearchConfig(sizes=SIZES, batch_size=8, steps=30)
    longer = CircuitSearch(k, train, valid, config, start=found)
    better = longer.run()
    for size, mask in better.items():
        assert mask.sum() <= budget(k.layout, size)
        assert longer.evaluate(mask, size).faithfulness >= longer.evaluate(found[size], size).faithfulness - 1e-5
    assert longer.evaluate(better[0.2], 0.2).faithfulness > longer.evaluate(found[0.2], 0.2).faithfulness
    assert len(longer.state.log) == 90  # every size got its steps
    # Interrupted and resumed, it ends at the same circuits.
    path = tmp_path / "s.ckpt"
    first = CircuitSearch(k, train, valid, config, path, start=found)

    def stop(message):
        if message.startswith("size 0.2") and "done" in message:
            raise InterruptedError

    first.progress = stop
    with pytest.raises(InterruptedError):
        first.run()
    again = CircuitSearch(k, train, valid, config, path, start=found).run()
    assert all(torch.equal(again[p], better[p]) for p in better)
