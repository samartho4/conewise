"""The edge kernel must agree with the model, with brute-force edge patching, and with finite differences."""

import pytest
import torch

import conewise as cw

from .models import tiny

FAMILIES = ("gpt2", "llama", "mistral", "qwen2", "qwen3", "gemma2", "gpt_neox")


def batch(vocab, n=5, t=9, first=4, lengths=(9, 8, 9, 7, 8), seed=0):
    g = torch.Generator().manual_seed(seed)
    clean = torch.randint(3, vocab, (n, t), generator=g)
    corrupt = clean.clone()
    corrupt[:, first] = torch.randint(3, vocab, (n,), generator=g)
    corrupt[0, first + 2] = 5
    answers = torch.randint(3, vocab, (n, 2), generator=g)
    return cw.PairBatch(clean, corrupt, torch.tensor(lengths) - 1, answers)


def model_answers(model, ids, b):
    with torch.no_grad():
        z = model(input_ids=ids).logits[torch.arange(len(b)), b.last]
    return z.gather(1, b.answers)


@pytest.fixture(params=FAMILIES)
def setup(request):
    model = tiny(request.param)
    return model, cw.EdgeKernel.from_hf(model), batch(model.config.vocab_size)


def test_full_circuit_is_the_model_and_empty_circuit_is_the_counterfactual(setup):
    model, k, b = setup
    torch.testing.assert_close(k.answer_logits(k.full_mask(), b), model_answers(model, b.clean, b), atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(k.answer_logits(k.empty_mask(), b), model_answers(model, b.corrupt, b), atol=1e-4, rtol=1e-3)


def test_gradient_matches_finite_differences(setup):
    _, k, b = setup
    g = torch.Generator().manual_seed(1)
    M = torch.rand(k.layout.n_src, k.layout.n_dst, generator=g) * k.layout.real
    direction = torch.randn_like(M) * k.layout.real
    _, G, _ = k.value_and_grad(M, b)
    assert (G[~k.layout.real] == 0).all()

    def f(e):
        z = k.compile(M + e * direction)
        out = k.answer_logits(z, b).double()
        return (out[:, 0] - out[:, 1]).mean()

    eps = 1e-2
    numeric = (f(eps) - f(-eps)) / (2 * eps)
    assert abs(numeric - (G * direction).sum()) < 0.02 * (1 + abs(numeric))


def reference_edge_patching(model_kernel, mask, b):
    """Slow, obviously correct edge patching in float64: one component at a time, no windows, no deltas."""
    k, lay, d = model_kernel, model_kernel.layout, model_kernel.d_model
    out = []
    for i in range(len(b)):
        T = int(b.last[i]) + 1
        W = lambda t: t.double()  # noqa: E731

        def norm(blk, x):
            v = x - x.mean(-1, keepdim=True) if blk.centered else x
            return x / (v.pow(2).mean(-1, keepdim=True) + blk.eps).sqrt()

        rope = None
        if k.rotary is not None:
            c, s = k.rotary(torch.zeros(1), torch.arange(T)[None])
            rope = (c[0].double(), s[0].double())

        def post(blk, x):
            return x if blk.post is None else x / (x.pow(2).mean(-1, keepdim=True) + blk.eps).sqrt() * W(blk.post)

        def attend(blk, q, kk, v):
            if blk.core is not None:
                q, kk = blk.core[0](q.float()).double(), blk.core[1](kk.float()).double()
            if rope is not None:
                q, kk = k._rotate(q, rope), k._rotate(kk, rope)
            a = (q @ kk.T) * (blk.scale or q.shape[-1] ** -0.5)
            a = a if blk.softcap is None else blk.softcap * torch.tanh(a / blk.softcap)
            return a.masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), -torch.inf).softmax(-1) @ v

        def run(ids, other=None):
            """Outputs of every source; with ``other`` each input mixes current and counterfactual sources."""
            acts = [W(k.W_E[ids[:T]]) * k.embed_scale]
            extra = W(k.W_pos[:T]) if k.W_pos is not None else torch.zeros(T, d, dtype=torch.float64)

            def read(col, n, bias):
                x, heads = extra + bias, 0
                for s in range(n):
                    m = 1.0 if other is None else float(mask[s, col])
                    mixed = m * acts[s] + (1 - m) * other[s] if other is not None else acts[s]
                    l, unit = (-1, 0) if s == 0 else divmod(s - 1, lay.n_heads + 1)
                    if s == 0 or unit == lay.n_heads:
                        x = x + mixed
                    else:  # the heads of a layer are added up before they are normalised
                        heads = heads + mixed
                        if unit == lay.n_heads - 1:
                            x, heads = x + post(k.attn[l], heads), 0
                return x

            bias = torch.zeros(d, dtype=torch.float64)
            for l in range(lay.n_layers):
                blk, H, n = k.attn[l], lay.n_heads, lay.upstream_of_attn(l)
                new = []
                for h in range(H):
                    qkv = [norm(blk, read(lay.attn_dst(l).start + c * H + h, n, bias)) @ W(blk.W_in[c * H + h])
                           + W(blk.b_in[c * H + h]) for c in range(3)]  # fmt: skip
                    new.append(attend(blk, *qkv) @ W(blk.W_out[h]))
                attn_bias = 0 if blk.b_out is None else W(blk.b_out)
                acts += new
                blk = k.mlp[l]
                x = read(lay.mlp_dst(l).start, lay.upstream_of_mlp(l), bias if lay.parallel else bias + attn_bias)
                acts.append(post(blk, blk.core(norm(blk, x) @ W(blk.W_in[0]) + W(blk.b_in[0])) @ W(blk.W_out[0])))
                bias = bias + attn_bias + (0 if blk.b_out is None else W(blk.b_out))
            return acts, read(lay.n_dst - 1, lay.n_src, bias)[-1]

        cf, _ = run(b.corrupt[i])
        _, final = run(b.clean[i], cf)
        out.append(k._readout(final.float()[None], cw.PairBatch(b.clean[i : i + 1], b.corrupt[i : i + 1], b.last[i : i + 1],
                                                              b.answers[i : i + 1]), 1)[0])  # fmt: skip
    return torch.stack(out)


@pytest.mark.parametrize("density", [0.05, 0.4, 0.9])
def test_matches_reference_edge_patching(setup, density):
    _, k, b = setup
    mask = (torch.rand(k.layout.n_src, k.layout.n_dst, generator=torch.Generator().manual_seed(2)) < density) & k.layout.real
    want = reference_edge_patching(k, mask.float(), b)
    torch.testing.assert_close(k.answer_logits(mask, b), want, atol=2e-4, rtol=2e-3)
    _, _, z = k.value_and_grad(mask.float(), b)
    torch.testing.assert_close(z, want, atol=2e-4, rtol=2e-3)


def test_pruning_never_changes_the_result(setup):
    _, k, b = setup
    g = torch.Generator().manual_seed(3)
    for density in (0.02, 0.1, 0.5):
        mask = (torch.rand(k.layout.n_src, k.layout.n_dst, generator=g) < density) & k.layout.real
        pruned = k.layout.prune(mask)
        assert pruned.sum() <= mask.sum() and not (pruned & ~mask).any()
        _, _, z = k.value_and_grad(mask.float(), b)  # the reverse-pass path does not prune
        torch.testing.assert_close(k.answer_logits(pruned, b), z, atol=2e-4, rtol=2e-3)


def test_micro_batching_does_not_change_scores(setup):
    _, k, b = setup
    mask = (torch.rand(k.layout.n_src, k.layout.n_dst, generator=torch.Generator().manual_seed(4)) < 0.5) & k.layout.real
    torch.testing.assert_close(k.score(mask, b, batch_size=1), k.score(mask, b), atol=2e-4, rtol=2e-3)


def test_bfloat16_gradient_points_the_same_way():
    model = tiny("qwen2")
    b = batch(model.config.vocab_size)
    full, low = cw.EdgeKernel.from_hf(model), cw.EdgeKernel.from_hf(model, dtype=torch.bfloat16)
    M = full.full_mask() * 0.7
    a, c = full.value_and_grad(M, b)[1], low.value_and_grad(M, b)[1]
    assert torch.cosine_similarity(a.flatten(), c.flatten(), dim=0) > 0.999


def test_layout_matches_the_benchmark_convention():
    """GPT-2 small has 32,491 edges and Qwen2.5-0.5B 179,749 in the MIB edge layout."""
    assert cw.EdgeLayout(12, 12).n_edges == 32491
    assert cw.EdgeLayout(24, 14).n_edges == 179749
    lay = cw.EdgeLayout(2, 2)
    assert lay.src_names == ["input", "a0.h0", "a0.h1", "m0", "a1.h0", "a1.h1", "m1"]
    assert lay.dst_names[:7] == ["a0.h0<q>", "a0.h1<q>", "a0.h0<k>", "a0.h1<k>", "a0.h0<v>", "a0.h1<v>", "m0"]
    assert lay.dst_names[-1] == "logits"


def test_identical_prompts_are_handled():
    model = tiny("gpt2")
    k = cw.EdgeKernel.from_hf(model)
    b = batch(model.config.vocab_size)
    same = cw.PairBatch(b.clean, b.clean, b.last, b.answers)
    mask = k.layout.real.float() * 0.3
    torch.testing.assert_close(k.answer_logits(mask, same), model_answers(model, b.clean, b), atol=1e-4, rtol=1e-3)


def test_unsupported_family_is_refused():
    with pytest.raises(cw.UnsupportedArchitecture, match="olmo2"):
        cw.EdgeKernel.from_hf(tiny("olmo2"))
