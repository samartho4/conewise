"""The search for circuits that behave like the model: its measurements, its choices and its bookkeeping."""

import dataclasses

import pytest
import torch

import conewise as cw
from conewise.circuits import attribute_edges, top_edges
from conewise.match import MatchConfig, MatchSearch, _Measured
from conewise.mib import budget

from .models import tiny
from .test_edges import FAMILIES, batch

SIZES = (0.5, 0.2, 0.05)
LENGTHS = [9, 8, 7, 9] * 20


@pytest.fixture(scope="module")
def problem():
    model = tiny("llama")
    train = batch(model.config.vocab_size, n=80, lengths=LENGTHS, seed=1)
    fresh = batch(model.config.vocab_size, n=40, lengths=LENGTHS[:40], seed=2)
    return cw.EdgeKernel.from_hf(model), dataclasses.replace(train, kind=torch.arange(80) % 4), fresh


def search(problem, checkpoint=None, **kw):
    k, train, _ = problem
    return MatchSearch(k, train, MatchConfig(**{"sizes": SIZES, "rounds": 3, "prompts": 32, **kw}), checkpoint)


@pytest.mark.parametrize("family", FAMILIES)
def test_effects_per_prompt_add_up_to_the_gradient(family):
    model = tiny(family)
    k, b = cw.EdgeKernel.from_hf(model), batch(model.config.vocab_size)
    m = k.full_mask() * (torch.rand(k.layout.n_src, k.layout.n_dst, generator=torch.Generator().manual_seed(0)) < 0.7)
    _, together, _ = k.value_and_grad(m, b)
    _, each, _ = k.value_and_grad(m, b, objective=lambda z: (z[:, 0] - z[:, 1]).sum(), per_prompt=True)
    assert each.shape == (len(b), *together.shape)
    torch.testing.assert_close(each.mean(0), together, atol=1e-5, rtol=1e-3)
    alone = k.value_and_grad(m, b.take(torch.tensor([1])))[1]
    torch.testing.assert_close(each[1], alone, atol=1e-5, rtol=1e-3)


def test_matches_the_model_on_prompts_it_has_not_seen(problem):
    k, train, fresh = problem
    found = search(problem, rounds=6).run()
    full, empty = k.scores([k.full_mask(), k.empty_mask()], fresh)

    def error(mask):
        return float((k.score(mask, fresh) - full).abs().mean() / (full - empty).abs().mean())

    one_shot = attribute_edges(k, train, steps=2).abs()
    assert list(found) == sorted(SIZES)
    for size, mask in found.items():
        assert mask.sum() <= budget(k.layout, size) and not (mask & ~k.layout.real).any()
    assert error(found[0.5]) < 0.05 and error(found[0.5]) < 0.5 * error(
        top_edges(one_shot, budget(k.layout, 0.5), k.layout.real)
    )
    assert error(found[0.5]) < error(found[0.2])


def test_finds_the_swap_that_explains_the_errors(problem):
    """If the errors come from one missing edge and one that should not be there, those two are switched first."""
    s = search(problem, folds=4)
    g = torch.Generator().manual_seed(3)
    s.on = torch.rand(len(s.on), generator=g) < 0.4
    b = s._batch(s._draw())
    effects = 0.1 * torch.randn(len(b.index), len(s.on), generator=g)
    missing, wrong = int((~s.on).nonzero()[7]), int(s.on.nonzero()[11])
    r = effects[:, wrong] - effects[:, missing]
    first, *swaps = s._choose([_Measured(b, effects, s.on)], r, int(s.on.sum()), swaps=5)
    assert not len(first) and swaps[0].tolist() == [wrong, missing]
    assert len(swaps) == 1  # the errors are gone, so nothing else is worth switching


def test_shrinking_reaches_the_size_exactly_and_keeps_strong_edges(problem):
    s = search(problem)
    b = s._batch(s._draw())
    effects = 0.01 * torch.randn(len(b.index), len(s.on), generator=torch.Generator().manual_seed(4))
    strong = torch.arange(0, len(s.on), 9)
    effects[:, strong] *= 50
    for size in (len(s.on) - 1, len(s.on) // 2):
        gone = s._choose([_Measured(b, effects, s.on)], torch.zeros(len(b.index)), size, swaps=0)[0]
        assert len(gone) == len(set(gone.tolist())) == len(s.on) - size
        assert not set(gone.tolist()) & set(strong.tolist())


def test_no_edge_is_switched_twice_in_a_round(problem):
    s = search(problem, caution=0.0)
    g = torch.Generator().manual_seed(5)
    s.on = torch.rand(len(s.on), generator=g) < 0.7
    b = s._batch(s._draw())
    effects = 0.1 * torch.randn(len(b.index), len(s.on), generator=g)
    size = int(s.on.sum()) - 60
    moves = s._choose([_Measured(b, effects, s.on)], torch.randn(len(b.index), generator=g), size, swaps=40)
    switched = torch.cat(moves)
    assert len(moves) > 10 and len(switched) == len(set(switched.tolist()))
    after = s.on.clone()
    after[switched] = ~after[switched]
    assert after.sum() <= size


def test_the_check_uses_other_prompts_and_every_kind_equally(problem):
    s = search(problem)
    a = s._draw()
    for _ in range(6):  # more than there are prompts, so they are shuffled again on the way
        b = s._draw(avoid=a)
        assert len(set(b.tolist())) == 32 and not set(a.tolist()) & set(b.tolist())
        assert torch.bincount(s.kind[b]).tolist() == [8] * 4
        a = b


def test_a_round_never_makes_the_checked_loss_worse(problem):
    s = search(problem, sizes=(0.2,), rounds=5)
    s.run()
    before = s.on.clone()
    s._round(budget(s.k.layout, 0.2))
    check = s._next
    losses = s._loss(s._errors([before, s.on], check), check.kind)
    assert losses[1] <= losses[0] + 1e-6


def test_resuming_gives_the_same_circuits(problem, tmp_path):
    whole = search(problem).run()

    def stop(line, seen=[]):  # noqa: B006
        seen.append(line)
        if len(seen) == 9:
            raise InterruptedError

    s = search(problem, tmp_path / "s.ckpt")
    s.progress = stop
    with pytest.raises(InterruptedError):
        s.run()
    resumed = search(problem, tmp_path / "s.ckpt")
    assert resumed.log and 0 < resumed.stage < len(SIZES)
    found = resumed.run()
    assert all(torch.equal(found[p], whole[p]) for p in whole)
    with pytest.raises(ValueError, match="other settings"):
        search(problem, tmp_path / "s.ckpt", caution=2.0)


def test_sizes_have_to_go_from_large_to_small(problem):
    with pytest.raises(ValueError, match="large to small"):
        search(problem, sizes=(0.1, 0.5))


@pytest.mark.parametrize("n", [1, 2, 9])
def test_few_prompts_are_enough_to_run(problem, n):
    k, train, _ = problem
    c = cw.find_circuit(k, train.take(torch.arange(n)), 0.3, steps=2)
    assert 0 < len(c) <= budget(k.layout, 0.3) and c.held_out == (n >= 8)
