"""Circuit search on tiny models: budgets, objectives, reproducibility and resuming."""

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


@pytest.mark.parametrize("objective", ["maximise", "match"])
def test_respects_budgets_and_beats_one_shot_attribution(problem, objective):
    k = problem[0]
    s = search(problem, objective=objective, steps=40)
    found = s.run()
    one_shot = {c.size: c for c in s.state.candidates[: len(SIZES)]}
    assert sorted(found) == sorted(SIZES)
    for size, mask in found.items():
        assert mask.sum() <= budget(k.layout, size) and not (mask & ~k.layout.real).any()
        assert s.evaluate(mask, size).value >= one_shot[size].value - 1e-5
    best = s.evaluate(found[0.5], 0.5)
    if objective == "maximise":
        assert best.faithfulness > 1.2 * one_shot[0.5].faithfulness
    else:
        assert abs(1 - best.faithfulness) < 0.05


def test_larger_budgets_never_score_worse(problem):
    s = search(problem, steps=8)
    found = s.run()
    values = [s.evaluate(found[p], p).value for p in sorted(found)]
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
    with pytest.raises(ValueError, match="objective"):
        search(problem, objective="nope")
    k, train, valid = problem
    with pytest.raises(ValueError, match="large to small"):
        CircuitSearch(k, train, valid, SearchConfig(sizes=(0.1, 0.5)))
