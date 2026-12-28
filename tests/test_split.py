"""Large models: a kernel split over several devices, and the number formats of older GPUs, give the same results."""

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
    torch.testing.assert_close(k.scores(circuits(k), b), want, rtol=0, atol=0)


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
