"""Large models: a kernel split over several devices, and the number formats of older GPUs, give the same results."""

import copy

import pytest
import torch

import conewise as cw

from .models import tiny
from .test_edges import batch

SPLIT = ("gpt2", "llama", "qwen2", "gpt_neox")


def circuits(k, seed=0):
    g = torch.Generator().manual_seed(seed)
    noise = torch.rand(k.layout.n_src, k.layout.n_dst, generator=g)
    dense, sparse = ((noise < p) & k.layout.real for p in (0.6, 0.08))
    late = sparse.clone()
    late[: k.layout.attn_src(1).start] = False  # nothing from the first layer or the embedding
    return [dense, sparse, late, k.full_mask(), k.empty_mask()]


@pytest.mark.parametrize("parts", (2, 3))
@pytest.mark.parametrize("family", SPLIT)
def test_a_split_model_gives_the_same_scores_and_gradients(family, parts):
    model = tiny(family)
    whole, split = cw.EdgeKernel.from_hf(model), cw.EdgeKernel.from_hf(model, device=["cpu"] * parts)
    assert len(split.places) == parts and split.part == sorted(split.part)
    b = batch(model.config.vocab_size)
    torch.testing.assert_close(split.scores(circuits(split), b), whole.scores(circuits(whole), b))
    for m in circuits(whole):
        for per_prompt in (False, True):
            for x, y in zip(
                split.value_and_grad(m, b, per_prompt=per_prompt), whole.value_and_grad(m, b, per_prompt=per_prompt)
            ):
                torch.testing.assert_close(x, y)


@pytest.mark.parametrize("family", (*SPLIT, "gemma2"))
def test_circuits_without_a_copy_of_the_weights(family):
    model = tiny(family)
    k, b = cw.EdgeKernel.from_hf(model), batch(model.config.vocab_size)
    want = k.scores(circuits(k), b)
    k.copy_weights = False
    torch.testing.assert_close(k.scores(circuits(k), b), want)


@pytest.mark.parametrize("keep", (True, False))
@pytest.mark.parametrize("together", (1, 2, 9))
@pytest.mark.parametrize("parts", (1, 2))
@pytest.mark.parametrize("family", SPLIT)
def test_reading_the_inputs_of_several_layers_together(family, parts, together, keep):
    model = tiny(family)
    apart = cw.EdgeKernel.from_hf(model)
    joint = cw.EdgeKernel.from_hf(model, device=["cpu"] * parts)
    joint.joint, joint.together, joint.keep_inputs, joint.copy_weights = True, together, keep, keep
    groups = joint._groups()
    assert [l for a, b in groups for l in range(a, b)] == list(range(joint.layout.n_layers))
    assert all(b - a <= together and len({joint.part[l] for l in range(a, b)}) == 1 for a, b in groups)
    b = batch(model.config.vocab_size)
    torch.testing.assert_close(joint.scores(circuits(joint), b), apart.scores(circuits(apart), b))
    for m in circuits(apart):
        for per_prompt in (False, True):
            for x, y in zip(
                joint.value_and_grad(m, b, per_prompt=per_prompt), apart.value_and_grad(m, b, per_prompt=per_prompt)
            ):
                torch.testing.assert_close(x, y)


def test_several_passes_at_the_same_time():
    model = tiny("llama")
    one, two = cw.EdgeKernel.from_hf(model), cw.EdgeKernel.from_hf(model, device=["cpu", "cpu"])
    two.passes, b = 2, batch(model.config.vocab_size)
    masks, parts = circuits(one), [torch.tensor([i]) for i in range(len(b))]
    torch.testing.assert_close(two.scores(masks, b, batch_size=1), one.scores(masks, b, batch_size=1), rtol=0, atol=0)
    got, want = (
        k.each(lambda _, p, k=k: k.value_and_grad(masks[0], p, per_prompt=True)[1], b, parts, grad=True) for k in (two, one)
    )
    torch.testing.assert_close(torch.cat(got), torch.cat(want), rtol=0, atol=0)

    def fails(i, p):
        raise ValueError(f"part {int(i)}")

    with pytest.raises(ValueError, match="part 0"):
        two.each(fails, b, parts)
    assert len(two.each(lambda i, p: int(i), b, parts)) == len(parts)  # and it still works afterwards


def test_more_devices_than_layers():
    model = tiny("llama")
    assert len(cw.EdgeKernel.from_hf(model, device=["cpu"] * 8).places) == model.config.num_hidden_layers


def test_gemma2_is_not_split():
    with pytest.raises(cw.UnsupportedArchitecture):
        cw.EdgeKernel.from_hf(tiny("gemma2"), device=["cpu", "cpu"])


@pytest.mark.parametrize("family", ("gpt2", "llama", "gemma2"))
@pytest.mark.parametrize("scale", (1.0, 1e-5))
def test_half_precision_keeps_small_gradients(family, scale):
    """In float16, numbers below 6e-8 are zero.  The reverse pass must not depend on how large the gradients are."""
    model = tiny(family)
    exact, half = cw.EdgeKernel.from_hf(model), cw.EdgeKernel.from_hf(model, torch.float16)
    b, m = batch(model.config.vocab_size), circuits(exact)[0]

    def objective(z):
        return scale * (z[:, 0] - z[:, 1]).mean()

    (_, a, _), (_, g, _) = (k.value_and_grad(m, b, objective) for k in (exact, half))
    assert float((a - g).abs().max()) < 0.01 * float(a.abs().max())


def steep(family, factor):
    """A model whose layers write more and more, so that the gradients of the first ones are millions of times larger."""
    model = copy.deepcopy(tiny(family))  # that one is shared
    with torch.no_grad():
        model.get_input_embeddings().weight /= factor
        for i, layer in enumerate(model.model.layers):
            layer.self_attn.o_proj.weight *= factor**i
            layer.mlp.down_proj.weight *= factor**i
    return model


@pytest.mark.parametrize("parts", (1, 2))
@pytest.mark.parametrize("factor", (10.0, 200.0))
def test_half_precision_when_gradients_grow_on_the_way_down(factor, parts):
    model = steep("llama", factor)
    exact, half = cw.EdgeKernel.from_hf(model), cw.EdgeKernel.from_hf(model, torch.float16, device=["cpu"] * parts)
    b, lay = batch(model.config.vocab_size), exact.layout
    for m in (circuits(exact)[0], exact.full_mask()):
        for joint, together in ((False, 1), (True, 1), (True, 2), (True, 9)):
            half.joint, half.together, half.keep_inputs = joint, together, not joint
            (_, a, za), (_, g, zg) = (k.value_and_grad(m, b) for k in (exact, half))
            torch.testing.assert_close(za, zg, rtol=0.01, atol=0.01)
            for l in range(lay.n_layers):
                x, y = (t[:, lay.attn_dst(l).start : lay.mlp_dst(l).stop] for t in (a, g))
                assert float((x - y).abs().max()) <= 0.01 * float(x.abs().max())


def test_one_huge_activation_does_not_hide_the_others():
    """If a circuit loses it, what is left is a small difference of large numbers."""
    k = cw.EdgeKernel.from_hf(tiny("llama"), torch.float16)
    blk, x = k.mlp[0], torch.randn(6, k.d_model, generator=torch.Generator().manual_seed(0))
    x[:, 3] = 1000.0
    bb = k.prepare(batch(k.W_E.shape[0])).mlp[0]
    s0, _, y0, _ = _through(blk, x)
    bb = bb._replace(x=x, sq=(x * x).sum(-1), mu=x.mean(-1), y=y0, s=s0)
    want = torch.randn(1, 6, k.d_model, generator=torch.Generator().manual_seed(1))
    s, _, y = k._block_in(blk, bb, (want - x).to(torch.float16))
    s1, _, y1, _ = _through(blk, want[0])
    torch.testing.assert_close(s[0], s1, rtol=0.03, atol=0)
    assert float((y[0] - y1).abs().max()) < 0.05 * float(y1.abs().max()) + 0.05


def _through(blk, x):
    """Norm and linear layer of a block, in full precision."""
    s = torch.rsqrt((x * x).mean(-1, keepdim=True) + blk.eps)
    y = (x * s) @ blk.W_in[0].float() + blk.b_in[0]
    return s, None, y[None], None
