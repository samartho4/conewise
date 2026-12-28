"""Independent review of the numerical core.

``naive=True`` shares its operations, its recorded activations and its readout with the fast path, so the two can be
wrong together.  Everything here is compared with ``Reference`` (or, for circuits, ``brute_force``) instead: complete
forward passes with plain PyTorch hooks and the model's own eager attention.  The models get larger weights than
``from_config`` gives them; with the default ones most effects are smaller than any sensible tolerance.

First part: one test per confirmed bug, each marked ``BUG`` with what is wrong.  They fail until the bug is fixed.
Second part: risky cases that turned out to be right and had no test.
"""

import copy
import functools
import itertools
import math
import random
import sys
import threading

import pytest
import torch
import transformers
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

import conewise as cw
from conewise import mib
from conewise.circuits import CircuitSearch, SearchConfig
from conewise.engine import Engine
from conewise.plan import CostModel
from conewise.sweep import execute

from .models import _LLAMA_LIKE, CONFIGS, FAMILIES, VOCAB, tiny

HEAD_SITES = ("q", "k", "v", "pattern", "z")
ALL_SITES = ("resid_pre", "q", "k", "v", "pattern", "z", "attn_out", "mlp_act", "mlp_out")
OLD = tuple(int(x) for x in transformers.__version__.split(".")[:2]) < (5, 21)  # some families changed their attention code
CLEAR = (ValueError, RuntimeError, NotImplementedError)  # an error that says what is wrong is always acceptable

_MOE = {"num_experts": 4, "num_local_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 24}
MORE = {
    "gemma": _LLAMA_LIKE | {"head_dim": 8},
    "gemma3_text": _LLAMA_LIKE | {"head_dim": 8, "query_pre_attn_scalar": 8, "sliding_window": 4},
    "cohere": _LLAMA_LIKE,
    "granite": _LLAMA_LIKE | {"logits_scaling": 3.0, "residual_multiplier": 0.7},
    "stablelm": _LLAMA_LIKE,
    "starcoder2": _LLAMA_LIKE,
    "phi": _LLAMA_LIKE,
    "helium": _LLAMA_LIKE | {"head_dim": 8},
    "glm": _LLAMA_LIKE | {"head_dim": 8},
    "ernie4_5": _LLAMA_LIKE | {"head_dim": 8},
    "smollm3": _LLAMA_LIKE,
    "olmo": _LLAMA_LIKE,
    "olmo3": _LLAMA_LIKE | {"sliding_window": 4},
    "mixtral": _LLAMA_LIKE | {"num_local_experts": 4, "num_experts_per_tok": 2},
    "qwen3_moe": _LLAMA_LIKE | _MOE | {"head_dim": 8},
    "gpt_oss": _LLAMA_LIKE | {"head_dim": 8, "num_local_experts": 4, "num_experts_per_tok": 2, "sliding_window": 4},
    "falcon": dict(vocab_size=VOCAB, hidden_size=32, num_hidden_layers=3, num_attention_heads=4, bos_token_id=1,
                   eos_token_id=2),
    "bloom": dict(vocab_size=VOCAB, hidden_size=32, n_layer=3, n_head=4, bos_token_id=1, eos_token_id=2, pad_token_id=0),
    "gpt_neo": dict(vocab_size=VOCAB, hidden_size=32, num_layers=2, num_heads=4, attention_types=[[["global", "local"], 1]],
                    max_position_embeddings=64, window_size=3, intermediate_size=48, bos_token_id=1, eos_token_id=2),
}  # fmt: skip


@functools.cache
def _strong(family, seed, over):
    torch.manual_seed(seed)
    config = AutoConfig.for_model(family, **({**CONFIGS, **MORE}[family] | dict(over)))
    model = AutoModelForCausalLM.from_config(config).float().eval()
    embeddings = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            r = torch.randn(p.shape, generator=g)
            if id(p) in embeddings:
                p.copy_(0.7 * r)
            elif p.dim() >= 2:
                p.copy_(1.3 * r / math.sqrt(p.shape[-1]))
            else:
                p.copy_(0.2 * r if name.endswith("bias") else 1 + 0.2 * r)
    return model


def strong(family, seed=0, **over):
    """A tiny model with peaked attention, busy MLPs and logits of order one."""
    return _strong(family, seed, tuple(sorted(over.items())))


class Reference:
    """Complete forward passes under plain hooks.  An edit is ``(site, layer, f, unit, pos)``; ``f`` maps a whole activation."""

    def __init__(self, hf):
        self.hf = copy.deepcopy(hf)
        self.hf.config._attn_implementation = "eager"
        n = self.hf.config.num_hidden_layers
        self.layers = next(m for m in self.hf.modules() if isinstance(m, nn.ModuleList) and len(m) == n)
        self.attn = [self._child(x, "self_attn", "attn", "attention", "self_attention") for x in self.layers]
        self.mlp = [self._child(x, "mlp", "feed_forward", "block_sparse_moe") for x in self.layers]
        for a in self.attn:
            a.reorder_and_upcast_attn = False  # GPT-2 only: the same computation, but not through eager_attention_forward

    @staticmethod
    def _child(module, *names):
        return next((getattr(module, n) for n in names if hasattr(module, n)), None)

    @torch.no_grad()
    def __call__(self, ids, edits=(), mask=None, record=()):
        """Logits ``[B, T, vocab]`` and a dict of recorded activations."""
        seen, handles = {}, []

        def visit(site, layer, x):
            for s, l, f, unit, pos in edits:
                if (s, l) == (site, layer):
                    where = torch.zeros(x.shape[:2], dtype=torch.bool)
                    if pos is None:
                        where[:] = True
                    else:
                        p = torch.as_tensor(pos).expand(len(x))
                        where[torch.arange(len(x))[p >= 0], p[p >= 0]] = True
                    where = where.view(*where.shape, *[1] * (x.dim() - 2)).expand_as(x)
                    if unit is not None:
                        only = torch.zeros_like(where)
                        only[:, :, unit] = True
                        where = where & only
                    x = torch.where(where, f(x).to(x.dtype), x)
            if site in record:
                seen[site, layer] = x.clone()
            return x

        def before(site, layer):
            def hook(_mod, args, kwargs):
                if args:
                    return (visit(site, layer, args[0]), *args[1:]), kwargs
                return args, {**kwargs, "hidden_states": visit(site, layer, kwargs["hidden_states"])}

            return hook

        def after(site, layer):
            def hook(_mod, _args, out):
                return (visit(site, layer, out[0]), *out[1:]) if isinstance(out, tuple) else visit(site, layer, out)

            return hook

        module = sys.modules[type(self.attn[0]).__module__]
        original, layer_of = module.eager_attention_forward, {id(a): l for l, a in enumerate(self.attn)}

        def attention(mod, q, k, v, *args, **kwargs):
            l = layer_of[id(mod)]
            q, k, v = (visit(s, l, t.transpose(1, 2)).transpose(1, 2) for s, t in (("q", q), ("k", k), ("v", v)))
            out, weights = original(mod, q, k, v, *args, **kwargs)
            weights = visit("pattern", l, weights.transpose(1, 2)).transpose(1, 2)
            if any((s, x) == ("pattern", l) for s, x, *_ in edits):
                out = (weights @ v.repeat_interleave(weights.shape[1] // v.shape[1], 1)).transpose(1, 2)
            return visit("z", l, out), weights

        try:
            module.eager_attention_forward = attention
            for l, layer in enumerate(self.layers):
                handles.append(layer.register_forward_pre_hook(before("resid_pre", l), with_kwargs=True))
                handles.append(self.attn[l].register_forward_hook(after("attn_out", l)))
                handles.append(self.mlp[l].register_forward_hook(after("mlp_out", l)))
                down = self._child(self.mlp[l], "down_proj", "c_proj", "dense_4h_to_h", "fc_out", "fc2")
                if down is not None:
                    handles.append(down.register_forward_pre_hook(before("mlp_act", l), with_kwargs=True))
            return self.hf(input_ids=ids, attention_mask=mask, use_cache=False).logits, seen
        finally:
            module.eager_attention_forward = original
            for h in handles:
                h.remove()


class Problem:
    """One model, a batch of prompt pairs, and three ways to answer the same question about it."""

    def __init__(self, hf, n=3, t=9, differ=((4, 6),), read=None, mask=None, seed=0, sites=ALL_SITES):
        g = torch.Generator().manual_seed(seed)
        self.clean = torch.randint(3, VOCAB, (n, t), generator=g)
        self.corrupt = self.clean.clone()
        for i in range(n):
            for p in differ[i % len(differ)]:
                self.corrupt[i, p] = (self.clean[i, p] - 3 + 1 + torch.randint(0, 80, (), generator=g)) % (VOCAB - 3) + 3
        self.mask = mask
        if mask is not None:
            self.clean, self.corrupt = self.clean * mask, self.corrupt * mask
        self.read = torch.full((n,), t - 1) if read is None else torch.tensor(read)
        self.answer, self.foil = torch.randint(3, VOCAB, (2, n), generator=g)
        self.metric = cw.logit_diff(self.answer, self.foil)
        self.pair = cw.Pair(self.clean, self.corrupt, self.read, self.metric, mask)
        self.model, self.reference = cw.Model(hf), Reference(hf)
        self.model._reuse = "full"
        self.base, self.source = self.model.run(self.corrupt, sites, mask), self.model.run(self.clean, sites, mask)
        self.source_acts = self.reference(self.clean, mask=mask, record=sites)[1]  # recorded without conewise
        self.base_value = self.truth([])

    def value(self, logits):
        z = logits[torch.arange(len(self.read)), self.read]
        return z.gather(1, self.answer[:, None])[:, 0] - z.gather(1, self.foil[:, None])[:, 0]

    def replace(self, site, layer, unit=None, pos=None):
        value = self.source_acts[site, layer]
        return cw.Do(site, layer, cw.Replace(self.source, site, layer), unit, pos), (site, layer, lambda x: value, unit, pos)

    def truth(self, edits):
        return self.value(self.reference(self.corrupt, edits, self.mask)[0])

    def check(self, cells, atol=3e-4, min_effect=1e-2, **kw):
        """``cells`` is a list of lists of ``(Do, reference edit)``.  Returns the true values."""
        want = torch.stack([self.truth([e for _, e in cell]) for cell in cells])
        assert (want - self.base_value).abs().max() > min_effect, "this test would not notice anything"
        dos = [[d for d, _ in cell] for cell in cells]
        for naive in (True, False):
            how = {"naive": True, "attention_mask": self.mask} if naive else kw
            got, base, _ = execute(self.model.engine, self.base, dos, self.metric, self.read, **how)
            torch.testing.assert_close(base, self.base_value, atol=atol, rtol=1e-4)
            torch.testing.assert_close(got, want, atol=atol, rtol=1e-4, msg=lambda m, naive=naive: f"naive={naive}: {m}")
        return want


def logit_difference(logits, metric):
    t = metric.tokens
    return (logits.gather(1, t)[:, 0] - logits.gather(1, t)[:, 1]).detach()


# ==================================================================================================
# Part 1: confirmed bugs
# ==================================================================================================
# BUG sweep.py `edits`/`_merge`: every edit of a cell is applied to the rows of its batch, also edits that were found to
# change nothing.  When such an edit lies before the start of the replayed window its index `position - start` is negative:
# Python wraps it around and the activation is written to a LATER position (silently wrong), or IndexError if it is too far
# out.  Edits after the last read position run off the other end.  Patching several positions at once is a basic use.
@pytest.mark.parametrize("positions,read", [((1, 4), None), ((6, 3), None), ((2, 3, 6), None), ((4, 7), [5, 5, 5])])
def test_joint_patch_of_several_positions(positions, read):
    p = Problem(strong("llama"), read=read, sites=("resid_pre",))
    p.check([[p.replace("resid_pre", 1, pos=i) for i in positions]])


# BUG sweep.py `edits` ignores its argument `n`: an edit that changes nothing in an early layer is applied to a row that only
# joins the batch at a later layer.  IndexError as soon as another intervention of the sweep starts early.
def test_inert_edit_in_an_early_layer_next_to_an_early_intervention():
    p = Problem(strong("llama"), sites=("resid_pre",))
    late = [p.replace("resid_pre", 0, pos=2), p.replace("resid_pre", 2, pos=6)]
    p.check([late, [p.replace("resid_pre", 0, pos=4)]])


# BUG sweep.py `edits` groups the edits of ALL cells by operation, in the order in which operations first appear.  A cell that
# lists the same operations in another order gets the order of the first cell.
def test_operations_run_in_the_order_given():
    p = Problem(strong("llama"), sites=("resid_pre",))
    g = torch.Generator().manual_seed(1)
    v, d = 2 * torch.randn(32, generator=g), torch.randn(32, generator=g)
    u = d / d.norm()
    add = cw.Do("resid_pre", 1, cw.Add(v), pos=5), ("resid_pre", 1, lambda x: x + v, None, 5)
    out = cw.Do("resid_pre", 1, cw.ProjectOut(d), pos=5), ("resid_pre", 1, lambda x: x - (x @ u)[..., None] * u, None, 5)
    want = p.check([[add, out], [out, add]])
    assert (want[0] - want[1]).abs().max() > 1e-2


# BUG sweep.py `_merge`: the same operation listed twice in one cell becomes one indexed update with duplicate indices, so it
# is applied once.  `naive=True` applies it twice.
def test_the_same_operation_twice():
    p = Problem(strong("llama"), sites=("resid_pre",))
    half = cw.Do("resid_pre", 1, cw.Apply(lambda x: 0.5 * x)), ("resid_pre", 1, lambda x: 0.5 * x, None, None)
    p.check([[half, half]])


def test_random_joint_interventions():
    """The four bugs above, found by a fuzzer: random sites, layers, units, positions and operations in one cell."""
    rng = random.Random(0)
    models = [("llama", {}), ("gpt2", {}), ("gemma2", {}), ("mistral", {"sliding_window": 3})]
    for trial, (family, over) in enumerate(models * 3):
        p = Problem(strong(family, **over), differ=((4, 6), (2,), (7,)), read=[8, 5, 7], seed=trial)
        cells = []
        for _ in range(8):
            cell = []
            for _ in range(rng.choice((1, 2, 3))):
                site, layer = rng.choice([s for s in ALL_SITES if s != "pattern"]), rng.randrange(p.model.n_layers)
                pos = rng.choice((None, rng.randrange(9), torch.tensor([rng.randint(-1, 8) for _ in range(3)])))
                unit = rng.randrange(p.source.activation(site, layer).shape[2]) if site in HEAD_SITES else None
                if rng.random() < 0.6:
                    cell.append(p.replace(site, layer, unit, pos))
                else:
                    f = functools.partial(torch.mul, rng.choice((torch.tensor(0.0), torch.tensor(0.4))))
                    cell.append((cw.Do(site, layer, cw.Apply(f), unit, pos), (site, layer, f, unit, pos)))
            cells.append(cell)
        p.check(cells, atol=2e-3 if family == "gemma2" else 3e-4)


# BUG engine.py `Tap.visit` records a view, not a copy.  Falcon's layer does `mlp_output += attention_output`, so the recorded
# mlp_out is mlp_out + attn_out.  patch, ablate(mean), attribute and naive=True all use the wrong value, so they agree.
@pytest.mark.skipif(OLD, reason="Falcon had its own attention code")
def test_recorded_activations_survive_in_place_updates():
    p = Problem(strong("falcon"), sites=("mlp_out",))
    for l in range(p.model.n_layers):
        torch.testing.assert_close(p.source.activation("mlp_out", l), p.source_acts["mlp_out", l], atol=1e-4, rtol=1e-4)
    p.check([[p.replace("mlp_out", l, pos=4)] for l in range(p.model.n_layers)])


# BUG model.py: only sweeps with naive=False call verify().  conewise replaces the attention function, which breaks models whose
# attention SDPA cannot express (attention sinks in GPT-OSS) or that need another kind of mask (Bloom).  verify() notices, but
# intervene(), attribute(), run() and naive=True go ahead and answer about a different model.
@pytest.mark.parametrize("family", ["gpt_oss", "bloom"])
def test_an_intervention_that_changes_nothing_changes_nothing(family):
    hf = strong(family)
    m, ids = cw.Model(hf), torch.randint(3, VOCAB, (2, 9), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        want = hf(input_ids=ids).logits
        try:
            with m.intervene(cw.Do("resid_pre", 1, cw.Apply(lambda x: x))):
                got = hf(input_ids=ids).logits
        except CLEAR:
            return
    torch.testing.assert_close(got, want, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("ask", ["attribute", "naive patch"])
def test_unverified_entry_points_do_not_answer_about_another_model(ask):
    hf = strong("gpt_oss")
    m, ids = cw.Model(hf), torch.randint(3, VOCAB, (2, 9), generator=torch.Generator().manual_seed(0))
    pair = cw.Pair(ids.flip(0), ids, torch.tensor([8, 8]), cw.logit_diff(torch.tensor([5, 6]), torch.tensor([7, 8])))
    with torch.no_grad():
        want = logit_difference(hf(input_ids=ids).logits[:, -1], pair.metric)
    try:
        grid = m.attribute(pair, "z") if ask == "attribute" else m.patch(pair, "z", naive=True)
    except CLEAR:
        return
    torch.testing.assert_close(grid.base.detach(), want, atol=1e-3, rtol=1e-3)


# BUG the attention of some models never reaches conewise.  intervene() on a head then does nothing, without a word.
def test_interventions_that_cannot_be_applied_are_refused():
    hf = strong("gpt_neo")
    m, ids = cw.Model(hf), torch.randint(3, VOCAB, (2, 9), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        before = hf(input_ids=ids).logits
        try:
            with m.intervene(cw.Do("z", 1, cw.Constant(0.0))):
                after = hf(input_ids=ids).logits
        except CLEAR:
            return
    assert not torch.equal(before, after)


# BUG engine.py: attention edits live in one thread-local tap, module edits in hooks.  Anything that runs inside intervene()
# replaces the tap, so interventions on q, k, v, pattern and z are dropped while those on resid_pre, attn_out and the MLP stay.
@pytest.mark.parametrize("site", ALL_SITES)
def test_sweeps_inside_intervene_keep_the_intervention_or_refuse(site):
    hf = strong("llama")
    p = Problem(hf, sites=("resid_pre",))
    m = p.model
    with m.intervene(cw.Do(site, 1, cw.Constant(0.0))):
        with torch.no_grad():
            want = logit_difference(hf(input_ids=p.corrupt).logits[:, -1], p.metric)
        try:
            got = m.patch(p.pair, "mlp_out", layers=[2]).base
        except CLEAR:
            return
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-3)


def test_nested_interventions_are_both_applied_or_refused():  # BUG, the same cause: the outer one is dropped
    hf = strong("llama")
    m, ids = cw.Model(hf), torch.randint(3, VOCAB, (2, 9), generator=torch.Generator().manual_seed(0))
    want, _ = Reference(hf)(ids, [("z", l, torch.zeros_like, None, None) for l in (1, 2)])
    try:
        with torch.no_grad(), m.intervene(cw.Do("z", 1, cw.Constant(0.0))), m.intervene(cw.Do("z", 2, cw.Constant(0.0))):
            got = hf(input_ids=ids).logits
    except CLEAR:
        return
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-3)


# BUG engine.py: `_State` is thread-local, but the hooks and `config._attn_implementation` belong to the model.  Two threads
# that use one model apply their edits to each other's batches, and the model keeps the attention setting "conewise" afterwards.
def test_two_threads_can_share_a_model():
    hf = copy.deepcopy(strong("llama"))  # the bug damages the model for good
    p = Problem(hf, sites=("resid_pre", "mlp_out"))
    want = p.model.patch(p.pair, "mlp_out").values
    inside, done, result = threading.Event(), threading.Event(), {}

    def meet(x):  # the first thread stops in the middle of a layer until the second has finished a sweep
        inside.set()
        done.wait(1.5)
        return 0 * x

    def first():
        p.model.sweep(p.base, [[cw.Do("mlp_out", 1, cw.Apply(meet))]], p.metric, p.read)

    def second():
        inside.wait(10)
        try:
            result["values"] = p.model.patch(p.pair, "mlp_out").values
        except Exception as e:
            result["error"] = e
        done.set()

    threads = [threading.Thread(target=f) for f in (first, second)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert "error" not in result, repr(result.get("error"))
    torch.testing.assert_close(result["values"], want, atol=1e-4, rtol=1e-3)
    assert hf.config._attn_implementation != "conewise"


# BUG sweep.py: read=-1 (Python's "last token") makes every edit look dead, so every effect is exactly zero.  naive=True indexes
# with it and reports the real effects.
def test_negative_read_positions_are_understood_or_refused():
    p = Problem(strong("llama"))
    pair = cw.Pair(p.clean, p.corrupt, torch.tensor([-1, -1, -1]), p.metric)
    try:
        got = p.model.patch(pair, "z").values
    except CLEAR:
        return
    torch.testing.assert_close(got, p.model.patch(p.pair, "z").values)


# BUG sweep.py `_first_change`: integer positions outside the prompt count as "changes nothing".  positions=[-1] reports zero
# effects although units=[-1] means the last head; positions=[T] reports zeros where naive=True raises.
@pytest.mark.parametrize("position,same_as", [(-1, 8), (9, None)])
def test_positions_outside_the_prompt_are_understood_or_refused(position, same_as):
    p = Problem(strong("llama"), sites=("resid_pre",))
    try:
        got = p.model.patch(p.pair, "resid_pre", positions=[position]).values
    except (*CLEAR, IndexError):
        return
    assert same_as is not None, "a position that does not exist was reported as having no effect"
    torch.testing.assert_close(got, p.model.patch(p.pair, "resid_pre", positions=[same_as]).values)


# BUG sweep.py and model.py: sites and layers that do not exist are ignored by naive=True and by intervene(), and a layer past
# the end is ignored by sweeps.  A typo looks like "no effect".
@pytest.mark.parametrize("site,layer", [("resid_post", 1), ("z", 3), ("z", 99), ("z", -1)])
@pytest.mark.parametrize("how", ["sweep", "naive", "intervene"])
def test_interventions_on_nothing_are_refused(site, layer, how):
    p = Problem(strong("llama"))
    do = cw.Do(site, layer, cw.Constant(0.0))
    with pytest.raises((*CLEAR, IndexError)):
        if how == "intervene":
            with p.model.intervene(do):
                p.model.hf(input_ids=p.clean)
        else:
            p.model.sweep(p.base, [[do]], p.metric, p.read, naive=how == "naive")


# BUG model.py `attribute`: the last axis is summed before units are picked, so on resid_pre, attn_out, mlp_act and mlp_out
# "units" are positions.  With one prompt, or as many prompts as units, the shapes fit and the numbers are garbage; otherwise it
# crashes.  screen() ranks by these numbers.
@pytest.mark.parametrize("site", ["resid_pre", "attn_out", "mlp_act", "mlp_out"])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_attribution_of_single_units(site, n):
    p = Problem(strong("llama"), n=n, sites=(site,))
    units, eps = [2, 5], 0.01
    grid = p.model.attribute(p.pair, site, units=units, positions="all")
    assert grid.values.shape == (3, 2, n)
    base = p.reference(p.corrupt, record=(site,))[1]
    step = {l: base[site, l] + eps * (p.source_acts[site, l] - base[site, l]) for l in range(3)}
    exact = torch.stack([torch.stack([p.truth([(site, l, lambda x, l=l: step[l], u, None)]) for u in units]) for l in range(3)])
    exact = (exact - p.base_value) / eps
    assert (grid.values - grid.base - exact).norm() < 0.05 * exact.norm()


# BUG sweep.py `Constant`: a tensor with one value per neuron is not indexed by the unit.  Mean ablation of single neurons
# crashes, or is silently wrong if the number of rows happens to equal the number of neurons.
@pytest.mark.parametrize("site", ["mlp_act", "resid_pre"])
def test_mean_ablation_of_single_units(site):
    p = Problem(strong("llama"), sites=(site,))
    mean = p.source_acts[site, 1].flatten(0, 1).mean(0)
    got = p.model.ablate(p.pair, site, "mean", layers=[1], units=[2, 5])
    logits = [p.reference(p.clean, [(site, 1, lambda x: mean.expand_as(x), u, None)])[0] for u in (2, 5)]
    torch.testing.assert_close(got.values[0], torch.stack([p.value(z) for z in logits]), atol=1e-4, rtol=1e-3)


# BUG sweep.py `Replace`: a replay stops at the last position that is read, so its attention patterns are narrower than the
# recorded ones.  Patching patterns crashes unless some prompt reads the very last position.
def test_patching_patterns_when_the_last_position_is_not_read():
    p = Problem(strong("llama"), read=[6, 5, 7], sites=("pattern",))
    p.check([[p.replace("pattern", l, unit=1)] for l in range(3)])


# BUG engine.py `_explicit_attention`: an edited pattern may put weight on later tokens (and on padding).  A replay does not
# hold the tokens after the last read position, so it disagrees with naive=True, which lets the model look ahead.
def test_edited_patterns_do_not_look_ahead():
    p = Problem(strong("llama"), read=[5, 5, 5], sites=("pattern",))
    cell = [[cw.Do("pattern", 1, cw.Constant(0.2), unit=1)]]
    fast, slow = (p.model.sweep(p.base, cell, p.metric, p.read, naive=naive)[0] for naive in (False, True))
    torch.testing.assert_close(fast, slow, atol=1e-4, rtol=1e-3)
    later = p.corrupt.clone()
    later[:, 8] = 50
    other = p.model.sweep(p.model.run(later, ("pattern",)), cell, p.metric, p.read, naive=True)[0]
    torch.testing.assert_close(other, slow, atol=1e-4, rtol=1e-3)  # token 8 comes after everything that is read


# BUG engine.py `_explicit_attention` masks with -inf.  A query that may look at nothing gives NaN, which spreads to real tokens
# through 0 * NaN in the next layer.  Happens to padding tokens under a sliding window (always in Gemma 2, for `pattern` in
# every model) and to left padding.  The Grid then shows effect +0.000.
@pytest.mark.parametrize("family,site", [("gemma2", "z"), ("mistral", "pattern")])
def test_padding_that_sees_nothing_does_not_give_nan(family, site):
    mask = (torch.arange(9)[None] < torch.tensor([9, 3, 4])[:, None]).long()
    p = Problem(strong(family, sliding_window=3), read=[8, 2, 3], differ=((4, 6), (1,), (2,)), mask=mask, sites=(site,))
    p.check([[p.replace(site, l, unit=1)] for l in range(3)], atol=2e-3)


# BUG sweep.py `Grid.effect`/`top`: when there is no gap to close the share of it is 0/0.  top() and repr() print that as
# "+0.000", and a rounding-size gap as +-3.4e38.  Cells that are NaN are also reported as 0.
def test_effects_that_are_not_defined_are_not_reported_as_numbers():
    p = Problem(strong("llama"))
    nothing = p.model.patch(cw.Pair(p.clean, p.clean, p.read, p.metric), "z")
    assert "+0.000" not in repr(nothing) and all(math.isnan(row["effect"]) for row in nothing.top(3))
    gap = p.model.patch(p.pair, "z")
    weight = (1 / (gap.target - gap.base)) * torch.tensor([1.0, -1.0, 0.0])  # single prompts move, their mean does not
    balanced = cw.Metric("balanced", lambda z, ex: (z[:, 0] - z[:, 1]) * weight[ex], p.metric.tokens)
    rows = p.model.patch(cw.Pair(p.clean, p.corrupt, p.read, balanced), "z").top(3)
    assert all(not abs(row["effect"]) > 1e4 for row in rows)


# BUG model.py `verify`: (1) the planner may merge its only position-reusing row into a batch that starts at 0, so nothing is
# tested, and (2) it never asks whether earlier positions see later ones.  A model with bidirectional attention passes as "full"
# and then gets wrong numbers from the causal shortcuts.
@pytest.mark.skipif(OLD, reason="transformers needs a recent torch for this model")
def test_models_that_look_ahead_are_noticed():
    hf = strong("gemma3_text", use_bidirectional_attention=True)
    ids = torch.randint(3, VOCAB, (2, 9), generator=torch.Generator().manual_seed(0))
    other = ids.clone()
    other[:, 6] = torch.tensor([11, 12])
    m = cw.Model(hf)
    pair = cw.Pair(other, ids, torch.tensor([3, 4]), cw.logit_diff(torch.tensor([5, 6]), torch.tensor([7, 8])))
    slow = m.patch(pair, "resid_pre", naive=True)
    assert (slow.values - slow.base).abs().max() > 0.1  # position 3 does see position 6
    with pytest.warns(UserWarning, match="full forward passes"):
        m.verify()
    torch.testing.assert_close(m.patch(pair, "resid_pre").values, slow.values, atol=1e-3, rtol=1e-3)


# BUG engine.py `Engine.device` reads final_norm.weight.  OLMo's (and NanoChat's) norm has no parameters: AttributeError.
def test_a_final_norm_without_weights():
    p = Problem(strong("olmo"), sites=("resid_pre", "z"))
    assert cw.Model(p.model.hf).verify() == "full"
    p.check([[p.replace("resid_pre", 1, pos=4)], [p.replace("z", 1, unit=0)]])


# BUG sweep.py `Replace.changes` is inherited: a subclass that does more than copy is skipped where source and base are equal.
def test_a_subclass_of_replace_is_not_skipped():
    class Louder(cw.Replace):
        def __call__(self, cur, *where):
            return 2 * super().__call__(cur, *where)

    p = Problem(strong("llama"), sites=("resid_pre",))
    value = p.source_acts["resid_pre", 1]
    do = cw.Do("resid_pre", 1, Louder(p.source, "resid_pre", 1), pos=2)  # the prompts first differ at position 4
    p.check([[(do, ("resid_pre", 1, lambda x: 2 * value, None, 2))]])


# BUG model.py `intervene` with Replace(): every generated token gets the activation that the source prompt had at position 0.
def test_replacing_activations_while_generating_is_refused():
    p = Problem(strong("llama"), n=1, sites=("z",))
    with pytest.raises(CLEAR):
        with p.model.intervene(cw.Do("z", 1, cw.Replace(p.source, "z", 1))):
            p.model.hf.generate(p.clean, max_new_tokens=3, do_sample=False)


# BUG model.py `pair`: "answer and foil are strings or token ids", but integers raise "'int' object is not iterable".
@pytest.mark.parametrize("answer,foil", [(5, 6), ([5, 6, 7], [8, 9, 10])])
def test_pair_takes_token_ids(answer, foil):
    p = Problem(strong("llama"))
    tokens = p.model.pair(p.clean, p.corrupt, answer, foil).metric.tokens
    assert tokens.tolist() == ([[5, 6]] * 3 if answer == 5 else [[5, 8], [6, 9], [7, 10]])


# BUG model.py `verify` uses one tolerance for every precision.  In bfloat16 the rounding of GPT-2 alone is larger, so it
# returns "none", every sweep becomes naive, and the warning blames the architecture.  The replays are as close to the float32
# result as the full passes are.  cw.load() keeps the precision of the checkpoint, which is bfloat16 for most recent models.
@pytest.mark.slow
def test_half_precision_keeps_the_fast_path():
    try:
        hf = AutoModelForCausalLM.from_pretrained("openai-community/gpt2", dtype=torch.bfloat16)
    except OSError as e:
        pytest.skip(f"needs the Hugging Face Hub: {e}")
    assert cw.Model(hf).verify() == "full"


# BUG model.py `verify`: the tolerance for bfloat16 is 3% of the largest logit, more than the head edit it tests can move the
# logits.  Replays that ignore every head edit pass as "full".
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_the_self_check_notices_ignored_head_edits_in_every_precision(dtype, monkeypatch):
    replay = Engine.replay

    def deaf(self, run, examples, entry, edits, start, stop):
        return replay(self, run, examples, entry, lambda l, n: [e for e in edits(l, n) if e.site != "z"], start, stop)

    hf = copy.deepcopy(tiny("llama")).to(dtype)
    assert cw.Model(hf).verify() == "full"
    monkeypatch.setattr(Engine, "replay", deaf)
    with pytest.warns(UserWarning, match="full forward passes"):
        assert cw.Model(hf).verify() == "none"


# ---- circuits ------------------------------------------------------------------------------------
def pairs(first, lengths, seed=0):
    """Prompt pairs whose first difference is at ``first[i]`` (``None``: identical)."""
    g = torch.Generator().manual_seed(seed)
    clean = torch.randint(3, VOCAB, (len(first), max(lengths)), generator=g)
    corrupt = clean.clone()
    for i, f in enumerate(first):
        if f is not None:
            corrupt[i, f] = (clean[i, f] - 3 + 1 + torch.randint(0, 80, (), generator=g)) % (VOCAB - 3) + 3
            later = torch.randint(f, lengths[i], (), generator=g)
            corrupt[i, later] = corrupt[i, later] if later == f else 7
    return cw.PairBatch(clean, corrupt, torch.tensor(lengths) - 1, torch.randint(3, VOCAB, (len(first), 2), generator=g))


def model_logits(hf, ids, b):
    with torch.no_grad():
        return hf(input_ids=ids).logits[torch.arange(len(b)), b.last].gather(1, b.answers)


# BUG edges.py `_attend` only uses the attention mask when there is a shared prefix.  If the longest prompt of a batch differs
# from its counterfactual at the very first token there is none, and shorter prompts of the same batch attend to their empty
# slots.  Every score of those prompts is wrong, even that of the full circuit.  (MIB prompts start with a BOS token and
# are not affected; prompts of your own for GPT-2 or Qwen are.)
@pytest.mark.parametrize("family", ["gpt2", "llama", "gpt_neox"])
def test_edge_kernel_with_prompts_that_differ_at_the_first_token(family):
    hf = strong(family)
    k, b = cw.EdgeKernel.from_hf(hf), pairs([0, 0, 3], [9, 6, 9])
    torch.testing.assert_close(k.answer_logits(k.full_mask(), b), model_logits(hf, b.clean, b), atol=1e-4, rtol=1e-3)
    g = torch.Generator().manual_seed(0)
    mask = ((torch.rand(k.layout.n_src, k.layout.n_dst, generator=g) < 0.6) & k.layout.real).float()
    alone = torch.cat([k.answer_logits(mask, b.take(torch.tensor([i]))) for i in range(3)])
    torch.testing.assert_close(k.answer_logits(mask, b), alone, atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(k.value_and_grad(mask, b)[2], alone, atol=1e-4, rtol=1e-3)


def small_search(checkpoint=None, n=80, **kw):
    kernel = cw.EdgeKernel.from_hf(strong("llama", seed=1))
    data = [pairs([1 + 3 * i % 6 for i in range(m)], [9 - i % 2 for i in range(m)], seed=m) for m in (n, 8)]
    return CircuitSearch(kernel, *data, SearchConfig(**{"sizes": (0.5, 0.2), "steps": 25, "batch_size": 8} | kw), checkpoint)


# BUG circuits.py `_load` restores the batch counter but not the grouping of the running epoch.  A search that is resumed in
# the middle of any epoch but the first sees other batches and finds other circuits.  The existing test resumes between epochs.
def test_resuming_in_the_middle_of_an_epoch(tmp_path):
    whole = small_search()
    whole.run()
    first = small_search(tmp_path / "s.ckpt")

    def stop(message):
        if message.startswith("size 0.5 ") and "done" in message:
            first.state.stage, first.state.step = 1, 0
        elif "size 0.2 " in message:
            raise InterruptedError

    first.progress = stop
    with pytest.raises(InterruptedError):
        first.run()
    resumed = small_search(tmp_path / "s.ckpt")
    assert resumed.state.batch == 25  # 10 batches per epoch
    resumed.run()
    assert [v for *_, v in resumed.state.log] == pytest.approx([v for *_, v in whole.state.log], rel=1e-5)


# BUG circuits.py `_load` throws the saved settings away.  A search that is given the checkpoint of another search returns the
# circuits of that search as its own.
def test_a_checkpoint_of_another_search_is_refused(tmp_path):
    small_search(tmp_path / "s.ckpt", steps=4, seed=0).run()
    with pytest.raises(CLEAR):
        small_search(tmp_path / "s.ckpt", steps=4, seed=1).run()


# BUG circuits.py `run`: division by zero when two neighbouring sizes round to no edges at all (the default sizes on any graph
# with fewer than 500 edges), and TypeError when no step votes (consensus=0, or shrink so large that the budget is never met).
@pytest.mark.parametrize("kw", [{"sizes": (0.5, 0.002, 0.001)}, {"consensus": 0.0}, {"shrink": 2.0}])
def test_searches_with_unusual_settings(kw):
    s = small_search(steps=4, n=8, **kw)
    for size, mask in s.run().items():
        assert mask.sum() <= mib.budget(s.k.layout, size)


# ==================================================================================================
# Part 2: risky cases that are right, and were not tested or not tested in a way that could fail
# ==================================================================================================
# The existing suite cannot see errors at q, k and pattern: there the largest effect is below the tolerance on most families.
@pytest.mark.parametrize("family", FAMILIES)
def test_every_site_equals_the_reference(family):
    p = Problem(strong(family), differ=((2,), (4, 6), (5,)), read=[8, 8, 6])
    where = {"mlp_act": (7, 6), "resid_pre": (None, 5), "attn_out": (None, 5), "mlp_out": (None, 5)}
    for site in ALL_SITES:
        unit, pos = where.get(site, (1, None))
        p.check([[p.replace(site, l, unit, pos)] for l in range(3)], atol=2e-3 if family == "gemma2" else 3e-4)


@pytest.mark.parametrize("family", ["gemma", "gemma3_text", "cohere", "granite", "stablelm", "starcoder2", "phi", "helium",
                                    "glm", "ernie4_5", "smollm3", "olmo3", "mixtral", "qwen3_moe", "falcon"])  # fmt: skip
def test_more_architectures(family):
    if OLD and family in ("falcon", "stablelm"):
        pytest.skip("had its own attention or mask code")
    p = Problem(strong(family), sites=("resid_pre", "z"))
    assert cw.Model(p.model.hf).verify() == "full"
    cells = [[p.replace("resid_pre", l, pos=4)] for l in range(3)] + [[p.replace("z", l, unit=2)] for l in range(3)]
    p.check(cells, atol=2e-3 if family.startswith("gemma") else 3e-4)


@pytest.mark.parametrize("family,over", [
    ("mistral", {"sliding_window": 3}), ("phi3", {"sliding_window": 4}), ("gemma2", {"sliding_window": 3}),
    ("qwen2", {"use_sliding_window": True, "sliding_window": 3, "max_window_layers": 1}), ("starcoder2", {"sliding_window": 3}),
])  # fmt: skip
def test_sliding_windows_shorter_than_the_prompt(family, over):
    p = Problem(strong(family, **over), t=12, differ=((2, 7), (5,), (8,)), sites=("resid_pre", "k", "z"))
    cells = [[p.replace("resid_pre", l, pos=q)] for l in range(3) for q in (2, 7)]
    cells += [[p.replace(s, l, unit=1)] for s in ("k", "z") for l in range(3)]
    p.check(cells, atol=2e-3 if family == "gemma2" else 3e-4)


@pytest.mark.parametrize("n,t,differ", [(2, 1, ((0,),)), (3, 2, ((0,), (1,), ())), (3, 9, ((), (4,), ()))])
def test_very_short_and_identical_prompts(n, t, differ):
    p = Problem(strong("llama"), n=n, t=t, differ=differ)
    cells = [[p.replace("resid_pre", l, pos=q)] for l in range(3) for q in range(t)]
    p.check(cells + [[p.replace(s, 1, unit=1)] for s in HEAD_SITES[:3] + ("z",)])


@pytest.mark.parametrize("cost", [CostModel(1.0, 1), CostModel(0.0, 10**9), CostModel(1e9, 10**9)])
def test_the_planner_only_changes_the_speed(cost):
    p = Problem(strong("qwen2"), differ=((1,), (4, 6), (7,)), sites=("resid_pre", "z"))
    cells = [[p.replace("resid_pre", l, pos=q)] for l in range(3) for q in range(9)]
    p.check(cells + [[p.replace("z", 1, unit=u)] for u in range(4)], cost=cost)


@pytest.mark.parametrize("family", ["llama", "gpt2", "gemma2"])
def test_sweeps_do_not_change_what_was_recorded(family):
    p = Problem(strong(family))
    m = p.model

    def snapshot(run):
        return [x.clone() for x in (*run.resid, *run.keys, *run.values, *(run.acts[k] for k in sorted(run.acts)))]

    before, results = [snapshot(p.base), snapshot(p.source)], []
    for _ in range(2):
        for site, naive in itertools.product(ALL_SITES, (False, True)):
            for op in (cw.Replace(p.source, site, 1), cw.Constant(0.0), cw.Apply(lambda x: x.mul_(0.5))):
                results.append(m.sweep(p.base, [[cw.Do(site, 1, op)]], p.metric, p.read, naive=naive)[0])
    half = len(results) // 2
    assert all(torch.equal(a, b) for a, b in zip(results[:half], results[half:]))
    assert all(torch.equal(a, b) for run, old in zip((p.base, p.source), before) for a, b in zip(snapshot(run), old))


@pytest.mark.parametrize("site", ALL_SITES)
def test_errors_inside_a_sweep_leave_no_trace(site):
    hf = strong("llama")
    p = Problem(hf, sites=(site,))
    before = hf(input_ids=p.clean).logits

    def fail(x):
        raise ZeroDivisionError

    for naive in (False, True):
        with pytest.raises(ZeroDivisionError):
            p.model.sweep(p.base, [[cw.Do(site, 1, cw.Apply(fail))]], p.metric, p.read, naive=naive)
    with pytest.raises(ZeroDivisionError):
        with p.model.intervene(cw.Do(site, 1, cw.Apply(fail))):
            hf(input_ids=p.clean)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in hf.modules())
    assert hf.config._attn_implementation != "conewise" and torch.equal(hf(input_ids=p.clean).logits, before)


@pytest.mark.parametrize("over", [{}, {"scale_attn_by_inverse_layer_idx": True, "reorder_and_upcast_attn": True}])
def test_models_loaded_with_eager_attention(over):
    """The second setting is that of the GPT-2 models trained at Stanford CRFM, which many papers use."""
    hf = copy.deepcopy(strong("gpt2", **over))
    hf.config._attn_implementation = "eager"
    p = Problem(hf, sites=("resid_pre", "z"))
    try:
        assert cw.Model(hf).verify() == "full"
    except RuntimeError:  # transformers 5.0 ignores the scaling outside eager attention; saying so is fine
        return
    p.check([[p.replace("z", l, unit=1)] for l in range(3)])
    assert hf.config._attn_implementation == "eager"


def test_a_second_model_is_not_affected_by_interventions_on_the_first():
    a, p = cw.Model(strong("llama")), Problem(strong("gpt2"), sites=("z",))
    with a.intervene(cw.Do("z", 1, cw.Constant(0.0)), cw.Do("resid_pre", 0, cw.Constant(0.0))):
        p.check([[p.replace("z", l, unit=1)] for l in range(3)])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
@pytest.mark.parametrize("family", ["llama", "gemma2"])
def test_other_precisions(family, dtype):
    if OLD and family == "gemma2":
        pytest.skip("before transformers 5.21, its default attention leaves out the limit on attention scores")
    p = Problem(strong(family))
    m = cw.Model(copy.deepcopy(p.model.hf).to(dtype))
    assert m.verify() == "full"
    fast, slow = m.patch(p.pair, "z").values, m.patch(p.pair, "z", naive=True).values
    want = p.model.patch(p.pair, "z").values
    error = (slow - want).abs().max()  # what the precision itself costs
    assert (fast - slow).abs().max() <= 2 * error + 1e-4 and (fast - want).abs().max() <= 2 * error + 1e-4


def test_grids_are_labelled_correctly():
    p = Problem(strong("llama"), differ=((4,),))
    m = p.model
    for site, positions, units in itertools.product(("z", "v", "mlp_out", "mlp_act"), ("each", "all", [6, 4]), (None, [1, 0])):
        grid = m.patch(p.pair, site, layers=[2, 0], positions=positions, units=units)
        assert grid.values.shape == (*(len(labels) for _, labels in grid.axes), 3)
        index = tuple(len(labels) - 1 for _, labels in grid.axes)
        label = {name: labels[i] for (name, labels), i in zip(grid.axes, index)}
        unit = label.get("head", label.get("unit"))
        want = p.truth([p.replace(site, label["layer"], unit, label.get("position"))[1]])
        torch.testing.assert_close(grid.values[index], want, atol=3e-4, rtol=1e-3)


@pytest.mark.parametrize("mask", [None, "padded"])
def test_ablation_noise_and_steering_equal_the_reference(mask):
    lengths = torch.tensor([9, 7, 8] if mask else [9, 9, 9])
    mask = (torch.arange(9)[None] < lengths[:, None]).long() if mask else None
    p = Problem(strong("gpt2"), read=(lengths - 1).tolist(), mask=mask, sites=("z", "resid_pre"))
    clean = lambda *edits: p.value(p.reference(p.clean, edits, mask)[0])  # noqa: E731
    real = p.source_acts["z", 1][mask.bool()] if mask is not None else p.source_acts["z", 1].flatten(0, 1)
    grid = p.model.ablate(p.pair, "z", "mean", layers=[1])
    want = torch.stack([clean(("z", 1, lambda x: real.mean(0).expand_as(x), u, None)) for u in range(4)])
    torch.testing.assert_close(grid.values[0], want, atol=1e-4, rtol=1e-3)
    corrupt = p.reference(p.corrupt, mask=mask, record=("z",))[1]["z", 1]
    grid = p.model.patch(p.pair, "z", layers=[1], units=[2], direction="noise")
    torch.testing.assert_close(grid.values[0, 0], clean(("z", 1, lambda x: corrupt, 2, None)), atol=1e-4, rtol=1e-3)
    v = torch.randn(32, generator=torch.Generator().manual_seed(0))
    grid = p.model.steer(p.pair, v, (-2.0, 0.5), layers=[2, 0], positions=[3, 5])
    for i, l in enumerate((2, 0)):
        for j, c in enumerate((-2.0, 0.5)):
            edits = [("resid_pre", l, lambda x, c=c: x + c * v, None, q) for q in (3, 5)]
            torch.testing.assert_close(grid.values[i, j], clean(*edits), atol=1e-4, rtol=1e-3)


# ---- circuits ------------------------------------------------------------------------------------
@torch.no_grad()
def brute_force(hf, mask, b):
    """Edge patching on the Hugging Face modules of a Llama-like model: every input is summed up source by source."""
    body, H, L = hf.model, hf.config.num_attention_heads, hf.config.num_hidden_layers
    groups = H // hf.config.num_key_value_heads

    def run(ids, other=None):
        t = len(ids)
        acts, (cos, sin) = [body.embed_tokens(ids)], (x[0] for x in body.rotary_emb(torch.zeros(1), torch.arange(t)[None]))

        def read(column, n):
            keep = [1.0 if other is None else float(mask[s, column]) for s in range(n)]
            return sum(m * acts[s] + ((1 - m) * other[s] if m != 1 else 0) for s, m in enumerate(keep))

        def rotate(x):
            a, c = x.chunk(2, -1)
            return x * cos + torch.cat((-c, a), -1) * sin

        for l, layer in enumerate(body.layers):
            attn, column, n, new = layer.self_attn, l * (3 * H + 1), len(acts), []
            for h in range(H):
                x = [layer.input_layernorm(read(column + c * H + h, n)) for c in range(3)]
                q, k, v = (f(y).view(t, -1, attn.head_dim) for f, y in zip((attn.q_proj, attn.k_proj, attn.v_proj), x))
                q, k, v = rotate(q[:, h]), rotate(k[:, h // groups]), v[:, h // groups]
                scores = (q @ k.T / attn.head_dim**0.5).masked_fill(~torch.ones(t, t, dtype=torch.bool).tril(), -torch.inf)
                z = torch.zeros(t, H, attn.head_dim)
                z[:, h] = scores.softmax(-1) @ v
                new.append(attn.o_proj(z.flatten(1)))
            acts += new
            acts.append(layer.mlp(layer.post_attention_layernorm(read(column + 3 * H, n + H))))
        return acts, hf.lm_head(body.norm(read(L * (3 * H + 1), len(acts))[-1]))

    out = []
    for i in range(len(b)):
        n = int(b.last[i]) + 1
        out.append(run(b.clean[i, :n], run(b.corrupt[i, :n])[0])[1][b.answers[i]])
    return torch.stack(out)


@pytest.mark.parametrize("first,lengths", [([4, 1, 6, 2], [9, 8, 9, 5]), ([None, 4, None], [9, 9, 5]), ([None, None], [9, 7]),
                                           ([0, 5, 1], [2, 9, 3]), ([0, None], [1, 1]), ([0, 0], [6, 6])])  # fmt: skip
def test_edge_kernel_equals_brute_force_for_any_mix_of_windows(first, lengths):
    hf = strong("llama", seed=1, head_dim=12)
    k, b = cw.EdgeKernel.from_hf(hf), pairs(first, lengths)
    g = torch.Generator().manual_seed(0)
    for density in (0.1, 0.5, 0.9, "soft"):
        u = torch.rand(k.layout.n_src, k.layout.n_dst, generator=g)
        mask = (u if density == "soft" else (u < density).float()) * k.layout.real
        want = brute_force(hf, mask, b)
        torch.testing.assert_close(k.answer_logits(mask, b), want, atol=1e-4, rtol=1e-3)
        torch.testing.assert_close(k.value_and_grad(mask, b)[2], want, atol=1e-4, rtol=1e-3)
        torch.testing.assert_close(k.score(mask, b, batch_size=2), want[:, 0] - want[:, 1], atol=2e-4, rtol=1e-3)


def test_micro_batches_cover_every_example_once():
    k, rng = cw.EdgeKernel.from_hf(strong("gpt2")), random.Random(0)
    for trial in range(100):
        lengths = [rng.randint(1, 12) for _ in range(rng.randint(1, 40))]
        b = pairs([rng.choice([None, rng.randrange(n)]) for n in lengths], lengths, seed=trial)
        k.cache_bytes, limit = rng.choice([1, 10**4, 10**9]), rng.choice([None, 1, 3])
        parts = k.micro_batches(b, limit)
        assert sorted(torch.cat(parts).tolist()) == list(range(len(b))) and all(0 < len(x) <= (limit or 40) for x in parts)


@pytest.mark.parametrize("train,valid", [(1, 1), (3, 2)])
def test_search_with_very_few_prompts(train, valid):
    k = cw.EdgeKernel.from_hf(strong("gpt2"))
    data = pairs([2] * train, [9] * train, 1), pairs([3] * valid, [8] * valid, 2)
    s = CircuitSearch(k, *data, SearchConfig(sizes=(0.5, 0.1), steps=3))
    for size, mask in s.run().items():
        assert mask.sum() <= mib.budget(k.layout, size) and not (mask & ~k.layout.real).any()
