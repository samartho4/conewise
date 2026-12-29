"""The public entry point: a Hugging Face model you can ask causal questions."""

from __future__ import annotations

import contextlib
import math
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Optional, Sequence, Union

import numpy as np
import torch
from torch import Tensor

from .engine import HEAD_SITES, SITES, Edit, Engine, Run
from .metrics import Metric, logit_diff
from .plan import CostModel, Plan
from .sweep import Add, Constant, Do, Grid, Op, Replace, _checked, execute

if TYPE_CHECKING:
    from .circuits import Circuit

Text = Union[str, Sequence[str]]


@dataclass
class Pair:
    """Prompts, their counterfactuals, and the metric that tells them apart.

    ``clean`` and ``corrupt`` are right-padded token ids of equal shape.  ``read`` is the position whose
    next-token logits the metric looks at.  ``kind`` numbers the kinds of prompts, if there are several.
    """

    clean: Tensor
    corrupt: Tensor
    read: Tensor
    metric: Metric
    mask: Optional[Tensor] = None
    kind: Optional[Tensor] = None

    def __len__(self) -> int:
        return self.clean.shape[0]


class Model:
    """Wraps a Hugging Face causal language model without changing it.

    >>> import conewise as cw
    >>> m = cw.load("gpt2")
    >>> pair = m.pair("When John and Mary went to the store, John gave a drink to",
    ...               "When John and Mary went to the store, Mary gave a drink to", " Mary", " John")
    >>> m.patch(pair, "resid_pre")            # every layer x every position
    >>> m.patch(pair, "z")                    # every attention head
    """

    def __init__(self, hf_model, tokenizer=None):
        self.hf = hf_model.eval()
        self.tokenizer = tokenizer
        self.engine = Engine(hf_model)
        self.n_layers, self.n_heads = self.engine.layout.n_layers, self.engine.layout.n_heads
        self.d_model = self.engine.layout.d_model
        self._reuse: Optional[str] = None  # decided by verify(): "full", "layers" or "none"
        self._kernel = None  # the copy of the weights that circuit() works with
        self._kernel_places: list = []  # and the devices it is on

    # ---- inputs --------------------------------------------------------------------------------
    @property
    def device(self) -> torch.device:
        return self.engine.device

    def tokens(self, text: Text, bos: Optional[bool] = None) -> tuple[Tensor, Tensor]:
        """Right-padded token ids and lengths.  ``bos``: force (True), forbid (False) or tokenizer default."""
        if self.tokenizer is None:
            raise ValueError("this Model has no tokenizer; pass token ids instead of text")
        texts = [text] if isinstance(text, str) else list(text)
        ids = [self.tokenizer(t, add_special_tokens=bos is None)["input_ids"] for t in texts]
        if bos:
            start = self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else self.tokenizer.eos_token_id
            ids = [[start, *x] for x in ids]
        return self._pad(ids)

    def _pad(self, ids: Sequence[Sequence[int]]) -> tuple[Tensor, Tensor]:
        lengths = torch.tensor([len(x) for x in ids])
        pad = 0
        if self.tokenizer is not None:
            pad = next((t for t in (self.tokenizer.pad_token_id, self.tokenizer.eos_token_id) if t is not None), 0)
        out = torch.full((len(ids), int(lengths.max())), pad, dtype=torch.long)
        for i, x in enumerate(ids):
            out[i, : len(x)] = torch.as_tensor(x)
        return out.to(self.device), lengths

    def token(self, text: Text, n: int = 1) -> Tensor:
        """First token id of each answer string (one string is repeated ``n`` times)."""
        texts = [text] * n if isinstance(text, str) else list(text)
        return torch.tensor([self.tokenizer(t, add_special_tokens=False)["input_ids"][0] for t in texts])

    def pair(self, clean: Union[Text, Tensor], corrupt: Union[Text, Tensor], answer=None, foil=None, *,
             metric: Optional[Metric] = None, bos: Optional[bool] = None, kind: Optional[Sequence] = None) -> Pair:  # fmt: skip
        """Build matched prompts.  ``answer`` and ``foil`` are strings or token ids; or pass a ``metric``.

        ``kind`` is optional and says for every prompt what kind it is, for example which sentence it comes from.
        A circuit search then looks for a circuit that is right for every kind, and not only on average.
        """
        if isinstance(clean, Tensor):
            a, b = clean.to(self.device), corrupt.to(self.device)
            la = lb = torch.full((a.shape[0],), a.shape[1])
        else:
            (a, la), (b, lb) = self.tokens(clean, bos), self.tokens(corrupt, bos)
        if a.shape != b.shape or not torch.equal(la, lb):
            raise ValueError(
                f"clean and corrupt prompts must have the same number of tokens (got {la.tolist()} and {lb.tolist()}); "
                "patching is position by position"
            )
        if metric is None:
            if answer is None or foil is None:
                raise ValueError("give an answer and a foil, or a metric")
            ids = [
                self.token(x, len(a))
                if isinstance(x, str) or (isinstance(x, (list, tuple)) and isinstance(x[0], str))
                else torch.as_tensor(x)
                for x in (answer, foil)
            ]
            metric = logit_diff(*(i.view(-1).expand(len(a)) for i in ids))
        mask = None
        if int(la.min()) != int(la.max()):
            mask = (torch.arange(a.shape[1])[None] < la[:, None]).long().to(self.device)
        if kind is not None:
            if len(kind) != len(a):
                raise ValueError(f"{len(a)} prompts, but the kind of {len(kind)}")
            names, number = kind.tolist() if isinstance(kind, Tensor) else kind, {}
            kind = torch.tensor([number.setdefault(k, len(number)) for k in names])
        return Pair(a, b, (la - 1).to(self.device), metric, mask, kind)

    def _token_labels(self, ids: Tensor) -> Optional[list]:
        """The token at each position, or ``None`` where prompts disagree."""
        if self.tokenizer is None:
            return None
        same = (ids == ids[:1]).all(0).tolist()
        return [self.tokenizer.decode([t]).strip() or "_" if ok else None for t, ok in zip(ids[0].tolist(), same)]

    # ---- running -------------------------------------------------------------------------------
    @torch.no_grad()
    def run(self, tokens: Tensor, sites: Sequence[str] = (), mask: Optional[Tensor] = None) -> Run:
        """One forward pass; the result has ``.activation(site, layer)`` for every requested site."""
        unknown = set(sites) - set(SITES)
        if unknown:
            raise ValueError(f"unknown sites {sorted(unknown)}; choose from {SITES}")
        self._check()
        return self.engine.run(tokens.to(self.device), [s for s in sites if s != "resid_pre"], mask)

    def _check(self) -> None:
        if self._reuse is None:
            self.verify()

    def verify(self, tolerance: float = 1e-3) -> str:
        """Compare replays with full forward passes on this model and keep the fastest mode that agrees.

        Runs once per model, on short random prompts.  Returns ``"full"`` (layers and positions are
        reused), ``"layers"`` (only layers) or ``"none"`` (every intervention is a full forward pass).
        """
        g = torch.Generator().manual_seed(0)
        vocab = self.engine.layout.lm_head.weight.shape[0]
        ids = torch.randint(0, vocab, (2, 7), generator=g).to(self.device)
        other = ids.clone()
        other[:, 3] = torch.randint(0, vocab, (2,), generator=g).to(self.device)
        metric = Metric("mean", lambda z, _: z[:, 0], torch.tensor([[1], [2]]))
        tolerance = max(tolerance, 4 * torch.finfo(self.engine.layout.lm_head.weight.dtype).eps)  # rounding of the model itself
        with torch.no_grad():
            base, src = self.engine.run(ids, ("z",)), self.engine.run(other, ("z",))
            direct = self.hf(input_ids=ids, use_cache=False).logits[:, -1].float()
            last, some = base.resid[self.n_layers][:, -1], torch.arange(min(vocab, 256), device=self.device).expand(2, -1)
            ours = self.engine.logits(last), self.engine.logits(last, some)  # all tokens, and the shortcut for single ones
        limit = tolerance * max(1.0, float(direct.abs().max()))
        if not all((direct[:, : z.shape[1]] - z.float()).abs().max() <= limit for z in ours):
            raise RuntimeError(
                f"conewise does not reproduce the logits of {type(self.hf).__name__} with attention "
                f"{self.hf.config._attn_implementation!r}: it has a special attention or readout that is not supported"
            )

        def edit(site: str, layer: int, stretch: int, **where) -> list[Do]:
            """Move an activation ``stretch`` times as far as the other prompt would."""
            op, here = Replace(src, site, layer), base.activation(site, layer)
            op.value = here + stretch * (op.value - here)
            return [Do(site, layer, op, **where)]

        read, mid = torch.full((2,), 6), self.n_layers // 2
        for stretch in (1, 4, 16, 64, 256):  # an edit whose effect is within the tolerance would test nothing
            cells = [
                edit("resid_pre", 0, stretch, pos=3),
                edit("resid_pre", mid, stretch, pos=3),
                edit("z", mid, stretch, unit=0),
            ]
            want, base_want, _ = execute(self.engine, base, cells, metric, read, naive=True)
            if (want - base_want).abs().amax(1).min() > 4 * limit:
                break
        early, early_base, _ = execute(self.engine, base, cells[:1], metric, torch.full((2,), 2), naive=True)
        causal = (early - early_base).abs().max() <= limit  # does position 2 see an edit at position 3?
        for mode in ("full", "layers") if causal else ():
            try:
                got, _, _ = execute(
                    self.engine, base, cells, metric, read, reuse_positions=mode == "full", cost=CostModel(0.0, 10**9)
                )
                if (got - want).abs().max() <= limit:
                    self._reuse = mode
                    return mode
            except Exception:  # whatever goes wrong inside an unknown architecture, full passes still work
                pass
        warnings.warn(
            "replays do not match full forward passes for this architecture; falling back to full passes", stacklevel=2
        )
        self._reuse = "none"
        return "none"

    def sweep(self, base: Run, cells: Sequence[Sequence[Do]], metric: Metric, read: Tensor, mask=None, naive=False):
        """Evaluate arbitrary interventions.  ``cells[i]`` is a list of :class:`Do` applied together."""
        self._check()
        mode = "none" if naive else self._reuse
        return execute(self.engine, base, cells, metric, read, naive=mode == "none", reuse_positions=mode == "full",
                       attention_mask=mask)  # fmt: skip

    # ---- sweeps --------------------------------------------------------------------------------
    def patch(self, pair: Pair, site: str = "resid_pre", *, layers: Optional[Sequence[int]] = None, positions="auto",
              units="auto", direction: str = "denoise", naive: bool = False) -> Grid:  # fmt: skip
        """Activation patching over a grid of sites.

        ``direction="denoise"`` runs the corrupt prompts and patches clean activations in;
        ``"noise"`` runs the clean prompts and patches corrupt activations in.  By default head sites
        sweep every layer and head (patched at all positions) and other sites every layer and position.
        ``positions`` may be ``"each"``, ``"all"`` or a list; ``units`` may be ``"each"``, ``None`` or a list.
        """
        if direction not in ("denoise", "noise"):
            raise ValueError("direction must be 'denoise' or 'noise'")
        site = "resid_pre" if site == "resid" else site
        if site not in SITES:
            raise ValueError(f"unknown site {site!r}; choose one of {SITES}")
        head_site = site in HEAD_SITES
        if positions == "auto":
            positions = "all" if head_site else "each"
        if units == "auto":
            units = "each" if head_site else None
        base_ids, src_ids = (pair.corrupt, pair.clean) if direction == "denoise" else (pair.clean, pair.corrupt)
        base, src = self.run(base_ids, (site,), pair.mask), self.run(src_ids, (site,), pair.mask)
        layers = list(range(self.n_layers)) if layers is None else list(layers)
        ops = {l: Replace(src, site, l) for l in layers}
        return self._grid(site, base, src, ops, pair, layers, positions, units, naive)

    def ablate(self, pair: Pair, site: str = "z", value: Union[str, float, Tensor] = "zero", *, layers=None, positions="all",
               units="auto", naive: bool = False) -> Grid:  # fmt: skip
        """Replace activations by zero, by their mean over the prompts, or by a given value, on the clean prompts."""
        base = self.run(pair.clean, (site,), pair.mask)
        layers = list(range(self.n_layers)) if layers is None else list(layers)
        ops: dict[int, Op] = {}
        for l in layers:
            if not isinstance(value, str):
                ops[l] = Constant(value)
            elif value == "zero":
                ops[l] = Constant(0.0)
            elif value == "mean":
                a = base.activation(site, l)
                real = a[pair.mask.bool()] if pair.mask is not None else a.flatten(0, 1)
                ops[l] = Constant(real.mean(0))
            else:
                raise ValueError("value must be 'zero', 'mean', a number or a tensor")
        units = ("each" if site in HEAD_SITES else None) if units == "auto" else units
        return self._grid(site, base, None, ops, pair, layers, positions, units, naive)

    def steer(self, pair: Pair, vector: Tensor, coefficients: Sequence[float] = (1.0,), *, layers=None, positions="all",
              naive: bool = False) -> Grid:  # fmt: skip
        """Add ``c * vector`` to the residual stream entering each layer, for every coefficient ``c``."""
        base = self.run(pair.clean, (), pair.mask)
        layers = list(range(self.n_layers)) if layers is None else list(layers)
        coef = torch.tensor([c for _ in layers for c in coefficients], dtype=torch.float32, device=self.device)
        op = Add(vector.to(self.device), coef)
        cells = [[Do("resid_pre", l, op, pos=None)] for l in layers for _ in coefficients]
        if positions != "all":
            cells = [[Do("resid_pre", l, op, pos=p) for p in positions] for l in layers for _ in coefficients]
        values, base_value, plan = self.sweep(base, cells, pair.metric, pair.read, pair.mask, naive)
        axes = [("layer", layers), ("coefficient", list(coefficients))]
        return Grid(values.view(len(layers), len(coefficients), -1), axes, base_value, None, "resid_pre", plan)

    def attribute(self, pair: Pair, site: str = "z", *, layers=None, positions="auto", units="auto",
                  direction: str = "denoise") -> Grid:  # fmt: skip
        """Attribution patching: estimate :meth:`patch` for the whole grid from one backward pass.

        The estimate is linear, ``(source - base) . d metric / d activation``.  It is cheap and usually ranks
        interventions well, but it can be far off for single cells; see :meth:`screen`.
        """
        if direction not in ("denoise", "noise"):
            raise ValueError("direction must be 'denoise' or 'noise'")
        site = "resid_pre" if site == "resid" else site
        if site == "pattern" or site not in SITES:
            raise ValueError(f"cannot attribute to site {site!r}")
        head_site = site in HEAD_SITES
        positions = ("all" if head_site else "each") if positions == "auto" else positions
        units = ("each" if head_site else None) if units == "auto" else units
        base_ids, src_ids = (pair.corrupt, pair.clean) if direction == "denoise" else (pair.clean, pair.corrupt)
        src = self.run(src_ids, (site,), pair.mask)
        layers = list(range(self.n_layers)) if layers is None else list(layers)
        ex = torch.arange(len(pair), device=self.device)
        tok = None if pair.metric.tokens is None else pair.metric.tokens.to(self.device)
        keep_last = not head_site and units is not None  # the last axis is the unit
        frozen = [p for p in self.hf.parameters() if p.requires_grad]
        first = self.engine.layout.layers[0]

        def need_grad(_mod, args, kwargs):
            x = args[0] if args else kwargs["hidden_states"]
            x = x.detach().requires_grad_(True)
            return ((x, *args[1:]), kwargs) if args else (args, {**kwargs, "hidden_states": x})

        with self.engine._lock:
            for p in frozen:
                p.requires_grad_(False)
            handle = first.register_forward_pre_hook(need_grad, with_kwargs=True)
            try:
                with torch.enable_grad():
                    base = self.engine.run(base_ids, [site] if site != "resid_pre" else [], pair.mask, keep_grad=True)
                    z = self.engine.logits(base.resid[self.n_layers][ex, pair.read], tok)
                    value = pair.metric.fn(z if z.dtype == torch.float64 else z.float(), ex)
                    value.sum().backward()
            finally:
                handle.remove()
                for p in frozen:
                    p.requires_grad_(True)
        est = []
        for l in layers:
            a = base.activation(site, l)
            part = ((src.activation(site, l) - a.detach()) * a.grad).float()
            est.append(part if keep_last else part.sum(-1))  # [B, T] or [B, T, units]
        e = torch.stack(est)  # [layers, B, T, (units)]
        axes = [("layer", layers)]
        if units is None and e.dim() == 4:
            e = e.sum(-1)
        if units is not None:
            unit = list(range(e.shape[-1])) if units == "each" else list(units)
            e = e[..., unit].movedim(-1, 1)  # [layers, units, B, T]
            axes.append(("head" if head_site else "unit", unit))
        if positions == "all":
            e = e.sum(-1)
        else:
            pos = list(range(e.shape[-1])) if positions == "each" else list(positions)
            e = e[..., pos].movedim(-1, -2)
            axes.append(("position", pos))
        with torch.no_grad():
            target = self._metric_of(src, pair)
        base_value = value.detach()
        plan = Plan(int(e[..., 0].numel()), len(pair), self.n_layers, base.shape[1], *(np.zeros(0, dtype=np.int64),) * 4)
        return Grid(base_value + e, axes, base_value, target, site, plan, self._token_labels(base_ids))

    def screen(self, pair: Pair, site: str = "z", k: int = 20, *, direction: str = "denoise", **kw) -> list[dict]:
        """Estimate every intervention with :meth:`attribute`, then measure the ``k`` largest exactly.

        Returns rows with ``estimate`` and ``effect``, sorted by the exact effect.
        """
        est = self.attribute(pair, site, direction=direction, **kw)
        rows = est.top(k)
        site = est.site
        base_ids, src_ids = (pair.corrupt, pair.clean) if direction == "denoise" else (pair.clean, pair.corrupt)
        base, src = self.run(base_ids, (site,), pair.mask), self.run(src_ids, (site,), pair.mask)
        ops = {l: Replace(src, site, l) for l in {r["layer"] for r in rows}}
        cells = [
            [Do(site, r["layer"], ops[r["layer"]], unit=r.get("head", r.get("unit")), pos=r.get("position"))] for r in rows
        ]
        values, base_value, _ = self.sweep(base, cells, pair.metric, pair.read, pair.mask)
        exact = Grid(values, [("row", list(range(len(rows))))], base_value, est.target, site, est.plan).effect()
        for r, v in zip(rows, exact.tolist()):
            r["estimate"] = r.pop("effect")
            r["effect"] = round(v, 4)
        return sorted(rows, key=lambda r: -abs(r["effect"]))

    def circuit(
        self,
        pair: Pair,
        size: float = 0.01,
        objective: str = "match",
        *,
        steps: Optional[int] = None,
        seed: int = 0,
        progress=None,
        device: Union[str, torch.device, Sequence, None] = None,
    ) -> "Circuit":
        """Find a small set of edges that carries a behaviour.  ``size`` is the share of all edges it may use.

        ``pair`` should hold a few dozen prompts or more.  ``objective="match"`` looks for a circuit that has the
        logit difference of the model on every prompt, ``"maximise"`` for the one with the largest.  More
        ``steps`` give better circuits (see :func:`~conewise.circuits.find_circuit`).  ``progress=print`` shows how
        far it is.

        The search works on a copy of the weights, which is kept for the next call.  ``device`` says where: by default
        where the model is.  A large model can stay in main memory while ``device="cuda"`` has only the copy, in half
        precision, and ``device=["cuda:0", "cuda:1"]`` splits the copy.
        """
        from .circuits import find_circuit

        kernel, prompts = self._edges(pair, device)
        return self._sign(find_circuit(kernel, prompts, size, objective, steps, seed, progress), pair)

    def measure(self, circuit: "Circuit", pair: Pair, *, device: Union[str, torch.device, Sequence, None] = None) -> "Circuit":
        """Test a circuit on other prompts: your own circuit, or one that somebody shared.

        Returns a circuit with the same edges.  Its faithfulness and the effects of its edges are those on ``pair``.
        """
        from .circuits import measure_circuit

        kernel, prompts = self._edges(pair, device)
        mine, other = kernel.layout, circuit.layout
        if mine != other:
            raise ValueError(
                f"the circuit belongs to a model with {other.n_layers} layers of {other.n_heads} heads, "
                f"this one has {mine.n_layers} layers of {mine.n_heads} heads"
            )
        out = self._sign(measure_circuit(kernel, circuit.mask, prompts), pair)
        if circuit.model and out.model and circuit.model != out.model:
            warnings.warn(f"the circuit was found in {circuit.model}, and this model is {out.model}", stacklevel=2)
        return out

    def circuit_from(self, edges: Iterable) -> "Circuit":
        """The circuit with exactly these edges, for example to change a circuit by hand.

        ``edges`` are pairs of names such as ``("a9.h9", "logits")`` or ``("m0", "a3.h0<q>")``, or rows of
        :meth:`Circuit.edges`.  The circuit has no numbers yet: :meth:`measure` tests it.

            >>> smaller = m.circuit_from(circuit.edges()[:200])  # the 200 strongest
        """
        from .circuits import Circuit
        from .edges import EdgeLayout

        config = self.hf.config
        parallel = config.model_type == "gpt_neox" and bool(config.use_parallel_residual)
        layout = EdgeLayout(self.n_layers, self.n_heads, parallel)
        row, column = ({name: i for i, name in enumerate(names)} for names in (layout.src_names, layout.dst_names))
        mask = torch.zeros(layout.real.shape, dtype=torch.bool)
        for edge in edges:
            source, target = (edge["source"], edge["target"]) if isinstance(edge, dict) else edge
            if source not in row or target not in column:
                raise ValueError(
                    f"no connection from {source!r} to {target!r}. A source is 'input', a head like 'a1.h0' or an MLP like "
                    "'m1'. A target is an input of a head, 'a1.h0<q>', 'a1.h0<k>' or 'a1.h0<v>', or an MLP, or 'logits'"
                )
            if not layout.real[row[source], column[target]]:
                raise ValueError(f"no connection from {source!r} to {target!r}: the target comes first in the model")
            mask[row[source], column[target]] = True
        return Circuit(mask, torch.zeros(mask.shape), layout, math.nan, 0, None, self._name(), self.d_model)

    def _edges(self, pair: Pair, device) -> tuple:
        """The edge kernel on the right device, and the prompts in its format."""
        from .edges import EdgeKernel, PairBatch, fast_dtype

        if pair.metric.name != "logit_diff":
            raise ValueError("circuits work with a logit difference; build the pair with an answer and a foil")
        places = [torch.device(d) for d in (device if isinstance(device, (list, tuple)) else [device or self.device])]
        if self._kernel is None or self._kernel_places != places:
            self._kernel = None  # frees the memory of the old copy first
            self._kernel, self._kernel_places = EdgeKernel.from_hf(self.hf, fast_dtype(places[0]), places), places
        prompts = (pair.clean, pair.corrupt, pair.read, pair.metric.tokens, pair.kind)
        return self._kernel, PairBatch(*(None if t is None else t.cpu() for t in prompts))

    def _name(self) -> str:
        """The name of the model on the Hub, or nothing if it is a folder on this machine."""
        name = str(getattr(self.hf.config, "_name_or_path", "") or "")
        return name if re.fullmatch(r"[\w.-]+(/[\w.-]+)?", name) and not Path(name).exists() else ""

    def _sign(self, circuit: "Circuit", pair: Pair) -> "Circuit":
        """Note which model and which prompts a circuit is about, for its page on the Hub."""
        circuit.model = self._name()
        if self.tokenizer is not None:
            for i in range(min(4, len(pair))):
                n = int(pair.read[i]) + 1
                texts = [pair.clean[i, :n], pair.corrupt[i, :n], *pair.metric.tokens[i].view(-1, 1)]
                circuit.examples.append([self.tokenizer.decode(t.tolist()) for t in texts])
        return circuit

    def _grid(self, site, base, src, ops, pair, layers, positions, units, naive) -> Grid:
        T = base.shape[1]
        pos = list(range(T)) if positions == "each" else ([None] if positions == "all" else list(positions))
        n_units = base.activation(site, layers[0]).shape[2] if units is not None else 0
        unit = [None] if units is None else (list(range(n_units)) if units == "each" else list(units))
        cells = [[Do(site, l, ops[l], unit=u, pos=p)] for l in layers for u in unit for p in pos]
        values, base_value, plan = self.sweep(base, cells, pair.metric, pair.read, pair.mask, naive)
        axes = [("layer", layers)]
        if units is not None:
            axes.append(("head" if site in HEAD_SITES else "unit", unit))
        if positions != "all":
            axes.append(("position", pos))
        target = None if src is None else self._metric_of(src, pair)
        shape = (*(len(a) for _, a in axes), -1)
        return Grid(values.view(shape), axes, base_value, target, site, plan, self._token_labels(base.input_ids))

    @torch.no_grad()
    def _metric_of(self, run: Run, pair: Pair) -> Tensor:
        ex = torch.arange(len(pair), device=self.device)
        tok = None if pair.metric.tokens is None else pair.metric.tokens.to(self.device)
        z = self.engine.logits(run.resid[self.n_layers][ex, pair.read], tok)
        return pair.metric.fn(z if z.dtype == torch.float64 else z.float(), ex)

    # ---- live interventions --------------------------------------------------------------------
    @contextlib.contextmanager
    def intervene(self, *interventions: Do):
        """Apply interventions to every forward pass inside the block, including ``hf.generate``.

        Positions are not supported here because generation feeds one token at a time.
        """
        from .engine import Tap

        self._check()
        tap = Tap()
        for d in interventions:
            d = _checked(d, self.n_layers)
            if d.pos is not None:
                raise ValueError("intervene() applies to every position; use sweep() for single positions")
            tap.edits.setdefault((d.site, d.layer), []).append(_Everywhere(d))
        lay, handles = self.engine.layout, []

        def pre(l):
            def hook(_mod, args, kwargs):
                if args:
                    return (tap.visit("resid_pre", l, args[0]), *args[1:]), kwargs
                return args, {**kwargs, "hidden_states": tap.visit("resid_pre", l, kwargs["hidden_states"])}

            return hook

        with self.engine.tapped(tap):
            try:
                for l in range(self.n_layers):
                    if tap.wants("resid_pre", l):
                        handles.append(lay.layers[l].register_forward_pre_hook(pre(l), with_kwargs=True))
                yield self
            finally:
                for h in handles:
                    h.remove()


class _Everywhere(Edit):
    """An edit of every row of whatever batch comes by."""

    def __init__(self, d: Do):
        super().__init__(d.site, d.layer, None, None, None, None, None)
        self.d = d

    def apply(self, x: Tensor) -> Tensor:
        n = x.shape[0]
        if isinstance(self.d.op, Replace) and (n, x.shape[1]) != tuple(self.d.op.value.shape[:2]):
            raise ValueError(
                "Replace() holds the activations of one set of prompts; it cannot be used on other tokens "
                "(for example while generating)"
            )
        rows = torch.arange(n, device=x.device)
        units = None if self.d.unit is None else torch.full_like(rows, self.d.unit)
        sel = (rows, slice(None)) if units is None else (rows, slice(None), units)
        x = x.clone()
        x[sel] = self.d.op(x[sel], rows, None, units, slice(0, x.shape[1]), torch.zeros_like(rows)).to(x.dtype)
        return x


def load(name: str, *, dtype: Union[str, torch.dtype] = "auto", device: Optional[str] = None, **kwargs) -> Model:
    """Load a model and tokenizer from the Hugging Face Hub or a local folder.

    Extra arguments go to ``from_pretrained``; those that say where to find the files (``revision``,
    ``cache_dir``, ``token``, ``local_files_only``, ``trust_remote_code``) also apply to the tokenizer.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    where = {k: kwargs[k] for k in ("revision", "cache_dir", "token", "local_files_only", "trust_remote_code") if k in kwargs}
    hf = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **kwargs)
    if device is not None:
        hf = hf.to(device)
    return Model(hf, AutoTokenizer.from_pretrained(name, **where))
