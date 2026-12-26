"""Replays must equal full forward passes, for every site, on every architecture we claim."""

import pytest
import torch

import conewise as cw

from .models import FAMILIES, tiny


def random_pair(vocab, n=3, t=9, differ=(4, 6), seed=0, lengths=None):
    g = torch.Generator().manual_seed(seed)
    clean = torch.randint(3, vocab, (n, t), generator=g)
    corrupt = clean.clone()
    for p in differ:
        corrupt[:, p] = torch.randint(3, vocab, (n,), generator=g)
    metric = cw.logit_diff(torch.randint(3, vocab, (n,), generator=g), torch.randint(3, vocab, (n,), generator=g))
    lengths = torch.full((n,), t) if lengths is None else torch.tensor(lengths)
    mask = None
    if int(lengths.min()) < t:
        mask = (torch.arange(t)[None] < lengths[:, None]).long()
        clean, corrupt = clean * mask, corrupt * mask
    return cw.Pair(clean, corrupt, lengths - 1, metric, mask)


@pytest.mark.parametrize("family", FAMILIES)
def test_verify_picks_full_reuse(family):
    assert cw.Model(tiny(family)).verify() == "full"


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("site", ["resid_pre", "z", "q", "k", "v", "pattern", "attn_out", "mlp_act", "mlp_out"])
@pytest.mark.parametrize("direction", ["denoise", "noise"])
def test_patch_equals_full_forward(family, site, direction):
    m = cw.Model(tiny(family))
    pair = random_pair(m.hf.config.vocab_size)
    kw = {"units": [0, 3], "positions": "each"} if site == "mlp_act" else {}
    fast = m.patch(pair, site, direction=direction, **kw)
    slow = m.patch(pair, site, direction=direction, naive=True, **kw)
    assert fast.values.shape == slow.values.shape
    torch.testing.assert_close(fast.values, slow.values, atol=2e-4, rtol=1e-3)
    assert fast.plan.work < slow.plan.work


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("site,positions", [("resid_pre", "each"), ("z", "each"), ("z", "all"), ("mlp_out", "each")])
def test_padded_batches(family, site, positions):
    """Prompts of different lengths: padding must not leak and the read position differs per prompt."""
    m = cw.Model(tiny(family))
    pair = random_pair(m.hf.config.vocab_size, lengths=[9, 7, 8])
    fast = m.patch(pair, site, positions=positions)
    slow = m.patch(pair, site, positions=positions, naive=True)
    torch.testing.assert_close(fast.values, slow.values, atol=2e-4, rtol=1e-3)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("value", ["zero", "mean", 0.5])
@pytest.mark.parametrize("site", ["z", "mlp_out", "resid_pre"])
def test_ablation_equals_full_forward(family, value, site):
    m = cw.Model(tiny(family))
    pair = random_pair(m.hf.config.vocab_size)
    torch.testing.assert_close(
        m.ablate(pair, site, value).values, m.ablate(pair, site, value, naive=True).values, atol=2e-4, rtol=1e-3
    )


def test_steering_equals_full_forward():
    m = cw.Model(tiny("llama"))
    pair = random_pair(m.hf.config.vocab_size)
    v = torch.randn(m.d_model)
    for positions in ("all", [2, 5]):
        fast = m.steer(pair, v, (-3.0, 0.0, 2.0), positions=positions)
        slow = m.steer(pair, v, (-3.0, 0.0, 2.0), positions=positions, naive=True)
        torch.testing.assert_close(fast.values, slow.values, atol=2e-4, rtol=1e-3)


def test_joint_interventions_across_layers_and_sites():
    m = cw.Model(tiny("qwen2"))
    pair = random_pair(m.hf.config.vocab_size)
    base, src = m.run(pair.clean, ("z", "mlp_out")), m.run(pair.corrupt, ("z", "mlp_out"))
    rep = lambda s, l: cw.Replace(src, s, l)  # noqa: E731
    cells = [
        [cw.Do("z", 0, rep("z", 0), unit=1), cw.Do("mlp_out", 2, rep("mlp_out", 2), pos=5)],
        [cw.Do("resid_pre", 1, cw.Constant(0.0), pos=2), cw.Do("resid_pre", 2, rep("resid_pre", 2), pos=6)],
        [cw.Do("resid_pre", 2, cw.ProjectOut(torch.randn(m.d_model)))],
        [cw.Do("mlp_out", 1, cw.Apply(lambda x: x * 0.5)), cw.Do("z", 1, cw.Constant(0.0), unit=0, pos=4)],
        [],
    ]
    fast, base_fast, _ = m.sweep(base, cells, pair.metric, pair.read)
    slow, base_slow, _ = m.sweep(base, cells, pair.metric, pair.read, naive=True)
    torch.testing.assert_close(fast, slow, atol=2e-4, rtol=1e-3)
    torch.testing.assert_close(base_fast, base_slow)
    torch.testing.assert_close(fast[-1], base_fast)  # the empty cell is the base run


def test_position_per_example():
    m = cw.Model(tiny("gpt2"))
    pair = random_pair(m.hf.config.vocab_size)
    base, src = m.run(pair.corrupt), m.run(pair.clean)
    pos = torch.tensor([4, 6, -1])  # -1: not applicable to this prompt
    cells = [[cw.Do("resid_pre", l, cw.Replace(src, "resid_pre", l), pos=pos)] for l in range(m.n_layers)]
    fast, b, _ = m.sweep(base, cells, pair.metric, pair.read)
    slow, _, _ = m.sweep(base, cells, pair.metric, pair.read, naive=True)
    torch.testing.assert_close(fast, slow, atol=2e-4, rtol=1e-3)
    torch.testing.assert_close(fast[:, 2], b[2].expand(m.n_layers))


def test_full_vocabulary_metrics():
    m = cw.Model(tiny("gpt_neox"))
    pair = random_pair(m.hf.config.vocab_size)
    ids = torch.tensor([5, 6, 7])
    with torch.no_grad():
        ref = m.hf(input_ids=pair.corrupt).logits[:, -1]
    for metric in (cw.log_prob(ids), cw.prob(ids), cw.logit(ids), cw.kl_from(ref)):
        p = cw.Pair(pair.clean, pair.corrupt, pair.read, metric)
        fast, slow = m.patch(p, "resid_pre"), m.patch(p, "resid_pre", naive=True)
        torch.testing.assert_close(fast.values, slow.values, atol=2e-4, rtol=1e-3)


def test_patching_everything_recovers_the_source_run():
    m = cw.Model(tiny("llama"))
    pair = random_pair(m.hf.config.vocab_size)
    g = m.patch(pair, "resid_pre", layers=[0], positions="all")
    torch.testing.assert_close(g.values[0], g.target, atol=2e-4, rtol=1e-3)


def test_plan_skips_what_cannot_matter():
    m = cw.Model(tiny("gpt2"))
    pair = random_pair(m.hf.config.vocab_size, differ=(6,))
    g = m.patch(pair, "resid_pre")
    before_the_difference = 6 * m.n_layers * len(pair)
    same_token_at_layer_0 = 2 * len(pair)  # positions 7 and 8 have not attended to the difference yet
    assert g.plan.no_op == before_the_difference + same_token_at_layer_0
    assert torch.equal(g.values[:, :6], g.base.expand(m.n_layers, 6, -1))
    assert "less work" in g.plan.explain()


def test_live_intervention_matches_sweep_and_cleans_up():
    m = cw.Model(tiny("llama"))
    pair = random_pair(m.hf.config.vocab_size)
    do = cw.Do("z", 1, cw.Constant(0.0), unit=1)
    before = m.hf(input_ids=pair.clean).logits
    with m.intervene(do):
        z = m.hf(input_ids=pair.clean).logits[:, -1]
    ids = pair.metric.tokens
    live = z.gather(1, ids)[:, 0] - z.gather(1, ids)[:, 1]
    want = m.ablate(pair, "z", "zero", layers=[1], units=[1]).values[0, 0]
    torch.testing.assert_close(live, want, atol=2e-4, rtol=1e-3)
    assert torch.equal(m.hf(input_ids=pair.clean).logits, before)
    assert m.hf.config._attn_implementation != "conewise"


def test_intervention_during_generation():
    m = cw.Model(tiny("llama"))
    ids = torch.randint(3, 60, (1, 5))
    plain = m.hf.generate(ids, max_new_tokens=6, do_sample=False)
    with m.intervene(cw.Do("resid_pre", 1, cw.Add(50 * torch.randn(m.d_model)))):
        steered = m.hf.generate(ids, max_new_tokens=6, do_sample=False)
    assert plain.shape == steered.shape and not torch.equal(plain, steered)
    assert torch.equal(m.hf.generate(ids, max_new_tokens=6, do_sample=False), plain)


def test_errors_are_clear():
    m = cw.Model(tiny("gpt2"))
    with pytest.raises(ValueError, match="same number of tokens"):
        m.pair(torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 5, dtype=torch.long), torch.tensor([1]), torch.tensor([2]))
    with pytest.raises(ValueError, match="unknown site"):
        m.patch(random_pair(m.hf.config.vocab_size), "nope")


class Blend(cw.Replace):
    """Move a small step from the current activation towards the source."""

    eps = 0.02

    def __call__(self, cur, *where):
        return cur + self.eps * (super().__call__(cur, *where) - cur)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("site", ["resid_pre", "z", "mlp_out", "v", "mlp_act"])
def test_attribution_is_the_derivative_of_patching(family, site):
    m = cw.Model(tiny(family))
    pair = random_pair(m.hf.config.vocab_size)
    est = m.attribute(pair, site)
    base, src = m.run(pair.corrupt, (site,)), m.run(pair.clean, (site,))
    by_head = site in ("z", "v")
    cells = [
        [cw.Do(site, l, Blend(src, site, l), unit=i if by_head else None, pos=None if by_head else i)]
        for l in range(m.n_layers)
        for i in range(base.activation(site, 0).shape[2] if by_head else base.shape[1])
    ]
    values, base_value, _ = m.sweep(base, cells, pair.metric, pair.read)
    exact = ((values - base_value) / Blend.eps).flatten()
    linear = (est.values - est.base).flatten()
    assert exact.abs().max() > 1e-3
    assert (exact - linear).norm() < 0.05 * exact.norm()


def test_attribution_leaves_the_model_untouched():
    m = cw.Model(tiny("gpt2"))
    m.attribute(random_pair(m.hf.config.vocab_size), "z")
    assert all(p.grad is None and p.requires_grad for p in m.hf.parameters())


def test_screen_reports_exact_effects():
    m = cw.Model(tiny("llama"))
    pair = random_pair(m.hf.config.vocab_size)
    exact = m.patch(pair, "z").effect()
    rows = m.screen(pair, "z", k=4)
    assert len(rows) == 4
    for r in rows:
        assert abs(r["effect"] - float(exact[r["layer"], r["head"]])) < 2e-3
