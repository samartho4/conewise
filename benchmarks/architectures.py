"""Which models does conewise support?  Ask every causal language model type in the installed transformers.

For each type this builds a tiny random model, attaches conewise, runs ``Model.verify()``, and compares activation
patching at every site and layer with an independent reference (``_reference.py``): complete forward passes under plain
PyTorch hooks.  conewise may refuse a model, but a model that it accepts must give the numbers of the reference.  If one
does not, the exit status is 1.

    python benchmarks/architectures.py                                   # all types, some minutes on one core
    python benchmarks/architectures.py --only gpt2 falcon --json out.json
    python benchmarks/architectures.py --markdown docs/compatibility.md  # writes the page in the docs
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
import textwrap
import warnings
from pathlib import Path

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedConfig
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES as TYPES

if importlib.util.find_spec("conewise") is None:  # not installed: use the version in this checkout
    sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from _reference import Reference, strengthen

import conewise as cw
from conewise.engine import HEAD_SITES

# --------------------------------------------------------------------------------------------------
# Tiny models
# --------------------------------------------------------------------------------------------------
VOCAB, LAYERS, TOO_BIG = 97, 4, 15e6
DEPTHS = ("num_hidden_layers", "num_layers", "decoder_layers", "encoder_layers", "depth")
# Each setting is used by the types whose config has it.  The sliding window is shorter than the prompts below.
TINY = {
    **dict.fromkeys(DEPTHS, LAYERS),
    **dict.fromkeys(("hidden_size", "d_model", "embed_dim", "embedding_size", "word_embed_proj_dim", "embed_input_dim"), 32),
    **dict.fromkeys(("num_attention_heads", "num_heads", "decoder_attention_heads", "encoder_attention_heads"), 4),
    **dict.fromkeys(("intermediate_size", "n_inner", "ffn_dim", "dff", "decoder_ffn_dim", "encoder_ffn_dim"), 48),
    **dict.fromkeys(("num_experts", "num_local_experts", "moe_num_experts", "n_routed_experts"), 4),
    **dict.fromkeys(("num_experts_per_tok", "moe_k", "moe_topk"), 2),
    **dict.fromkeys(("n_shared_experts", "num_shared_experts", "moe_num_shared_experts"), 1),
    **dict.fromkeys(("moe_intermediate_size", "shared_expert_intermediate_size", "moe_shared_expert_intermediate_size"), 24),
    **dict.fromkeys(("head_dim", "qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim", "query_pre_attn_scalar"), 8),
    "vocab_size": VOCAB, "num_key_value_heads": 2, "max_position_embeddings": 64, "n_ctx": 64, "rotary_dim": 4,
    "sliding_window": 4, "first_k_dense_replace": 1, "moe_layer_start_index": 1, "n_group": 1, "topk_group": 1,
    "kv_lora_rank": 8, "q_lora_rank": 16, "hidden_size_per_layer_input": 8, "vocab_size_per_layer_input": VOCAB,
    "laurel_rank": 4, "mamba_n_heads": 4, "image_size": 16, "patch_size": 8, "pad_token_id": 0, "bos_token_id": 1,
    "eos_token_id": 2,
}  # fmt: skip
ROPE = {"rope_type": "default", "rope_theta": 10000.0}
SPECIAL = {  # types that need more than that
    "cohere_compass_text": {"rope_parameters": {"full_attention": ROPE, "sliding_attention": ROPE}},
    "dbrx": {"attn_config": {"rope_theta": 10000.0, "kv_n_heads": 2, "clip_qkv": 8},
             "ffn_config": {"ffn_hidden_size": 32, "moe_num_experts": 4, "moe_top_k": 2}},
    "falcon_h1": {"mamba_d_head": 8, "mamba_n_heads": 8, "mamba_d_ssm": 64},
    "gemma3n_text": {"layer_types": ["sliding_attention", "full_attention"] * 2, "intermediate_size": [48] * LAYERS,
                     "activation_sparsity_pattern": [0.0] * LAYERS, "num_kv_shared_layers": 0},
    "gpt_neo": {"attention_types": [[["global", "local"], 2]], "window_size": 3},
    "lfm2": {"layer_types": ["conv", "full_attention"] * 2},
    "lfm2_moe": {"layer_types": ["conv", "full_attention"] * 2},
    "mamba2": {"num_heads": 8},
    "xmod": {"default_language": "en_XX"},
    "zaya": {"num_experts_per_tok": 1},
}  # fmt: skip


def tiny_settings(config: PreTrainedConfig) -> dict:
    """What to pass to a config of this kind to make it small, nested configs included."""
    known = {*config.to_dict(), *config.attribute_map}  # the second holds other names for the same settings
    small = {k: v for k, v in TINY.items() if k in known}
    if "qk_rope_head_dim" in known:  # multi-head latent attention has no grouped keys
        small["num_key_value_heads"] = 4
    for name in getattr(config, "sub_configs", None) or {}:
        part = getattr(config, name, None)
        if isinstance(part, PreTrainedConfig):
            small[name] = {"model_type": part.model_type} | tiny_settings(part)
            if part is not config.get_text_config():  # an image or audio tower, with another number of layers
                small[name] |= {k: 2 for k in DEPTHS if k in small[name]}
    return small


def tiny_model(model_type: str) -> torch.nn.Module:
    """A small random model of this type.  Raises if there is no such thing."""
    settings = tiny_settings(AutoConfig.for_model(model_type)) | SPECIAL.get(model_type, {})
    config = None
    while config is None:
        try:
            config = AutoConfig.for_model(model_type, **settings)
        except Exception as e:  # some configs refuse a setting; leave it out if the message names it
            refused = [k for k in settings if f"'{k}'" in str(e)]
            if not refused:
                raise
            settings = {k: v for k, v in settings.items() if k not in refused}
    with torch.device("meta"):
        size = sum(p.numel() for p in AutoModelForCausalLM.from_config(config).parameters())
    if size > TOO_BIG:
        raise ValueError(f"the smallest version has {size / 1e6:.0f} million parameters")
    for change in (strengthen, lambda model: model):  # a few types overflow with larger weights
        torch.manual_seed(0)
        model = change(AutoModelForCausalLM.from_config(config).float().eval())
        with torch.no_grad():
            logits = model(input_ids=CLEAN, use_cache=False).logits
        if logits.isfinite().all() and logits.abs().max() < 1e4:
            return model
    raise ValueError("the tiny version does not give finite logits")


# --------------------------------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------------------------------
SITES = ("resid_pre", "z", "mlp_out", "attn_out", "q", "k", "v", "pattern", "mlp_act")  # the first three also with padding
POSITION = 5
CLEAN = torch.randint(3, VOCAB, (3, 9), generator=torch.Generator().manual_seed(5))
CORRUPT = CLEAN.clone()
for row, column in ((0, 2), (0, 5), (1, 4), (2, 5)):  # the prompts differ from their counterfactuals in different places
    CORRUPT[row, column] = (CLEAN[row, column] + 20) % (VOCAB - 3) + 3
ANSWER, FOIL = torch.tensor([10, 20, 30]), torch.tensor([40, 50, 60])


def compare(model: cw.Model, reference: Reference, site: str, padded: bool) -> dict:
    """Patch ``site`` in every layer with conewise and with the reference."""
    lengths = torch.tensor([9, 7, 8] if padded else [9, 9, 9])
    mask = (torch.arange(9)[None] < lengths[:, None]).long()
    clean, corrupt, mask = CLEAN * mask, CORRUPT * mask, mask if padded else None
    pair = cw.Pair(clean, corrupt, lengths - 1, cw.logit_diff(ANSWER, FOIL), mask)

    def metric(logits):
        at = logits[torch.arange(3), lengths - 1]
        return at[torch.arange(3), ANSWER] - at[torch.arange(3), FOIL]

    source, (logits, current) = reference.run(clean, mask)[1], reference.run(corrupt, mask)
    layers, base = [l for l in range(LAYERS) if (site, l) in source], metric(logits)
    if not layers:
        return {"result": "unavailable", "detail": "this architecture has no such activation"}
    per_token = all(source[site, l].shape[:2] == CLEAN.shape for l in layers)  # some experts get a flat list of tokens
    attempts = [(None, POSITION), (None, None)]
    if site in (*HEAD_SITES, "mlp_act") and per_token:  # first the head or neuron that differs most
        n = min(source[site, l].shape[2] for l in layers)
        change = [(source[site, l] - current[site, l])[:, :, :n].abs().transpose(0, 2).flatten(1).sum(1) for l in layers]
        attempts[0] = int(sum(change).argmax()), None if site in HEAD_SITES else POSITION
    limit = 3e-4 * max(1.0, float(logits.abs().max()))
    for unit, position in attempts:
        try:
            grid = model.patch(pair, site, layers=layers, units=None if unit is None else [unit],
                               positions="all" if position is None else [position])  # fmt: skip
        except Exception as e:
            return {"result": "unavailable", "detail": describe(e)}
        if not per_token:
            return {"result": "wrong", "detail": "patched a token of an activation that is not stored per token"}
        want = [metric(reference.run(corrupt, mask, (site, l, source[site, l], unit, position))[0]) for l in layers]
        want = torch.stack(want)
        error = max(float((grid.values.view_as(want) - want).abs().max()), float((grid.base - base).abs().max()))
        effect = float((want - base).abs().max())
        if not error <= limit:
            return {"result": "wrong", "error": error, "effect": effect}
        if effect > 10 * limit:
            return {"result": "exact", "error": error, "effect": effect}
    return {"result": "too weak", "error": error, "effect": effect}


def describe(e: Exception) -> str:
    return f"{type(e).__name__}: {' '.join(str(e).split())[:200]}"


def examine(model_type: str) -> dict:
    """Everything there is to know about one model type, as plain data."""
    out = {"type": model_type, "sites": {}}
    try:
        hf = tiny_model(model_type)
    except Exception as e:
        return out | {"outcome": "not tested", "detail": describe(e)}
    try:
        model = cw.Model(hf)
        outcome = model.verify()
    except Exception as e:
        return out | {"outcome": "refused", "detail": describe(e)}
    try:
        reference = Reference(hf, LAYERS)
        for site, padded in [(s, False) for s in SITES] + [(s, True) for s in SITES[:3]]:
            out["sites"][site + " (padded)" * padded] = compare(model, reference, site, padded)
    except Exception as e:  # compare() deals with errors from conewise, so this one is ours
        return out | {"sites": {}, "outcome": "not tested", "detail": f"accepted, but the reference fails: {describe(e)}"}
    if any(r["result"] == "wrong" for r in out["sites"].values()):
        outcome = "wrong"
    layout = model.engine.layout
    if out["sites"]["mlp_act"]["result"] == "exact":  # which neurons are these?
        names = {name for l in range(LAYERS) for name, m in layout.mlp(l).named_modules() if m is layout.mlp_out_proj(l)}
        out["shared_expert_only"] = any("expert" in name for name in names)
    return out | {"outcome": outcome, "detail": ""}


# --------------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------------
REASONS = {  # part of the error message -> what it means
    "no list of decoder layers": "No stack of layers that starts with attention, mostly state-space models and hybrids",
    "no final norm": "No final norm found, mostly encoders and encoder-decoder models",
    "does not go through the attention": "Attention code of their own, which conewise cannot see",
    "does not reproduce the logits": "Attention or readout that conewise does not reproduce",
    "": "Other reasons, which the error message does not explain well",
}


def names(some: list, title: str = "") -> str:
    """The model types as a paragraph or, with a title, as an item of a list.  Nothing if there are none."""
    text = ", ".join(f"`{r['type']}`" for r in some) + "."
    text = f"- {title} ({len(some)}): {text}" if title else text
    indent = "  " if title else ""
    return textwrap.fill(text, 110, subsequent_indent=indent, break_on_hyphens=False, break_long_words=False) if some else ""


def markdown(results: list[dict], versions: dict) -> str:
    """Fill in ``_compatibility.md``."""
    fields = dict(versions, total=len(results))
    for outcome in ("wrong", "full", "layers", "none", "refused", "not tested"):
        some = [r for r in results if r["outcome"] == outcome]
        fields[outcome.replace(" ", "_")], fields["n_" + outcome.replace(" ", "_")] = names(some), len(some)
    bugs = "**Some models are accepted, but give wrong numbers. These are bugs, so do not use conewise with them:** "
    fields["wrong"] = bugs + fields["wrong"] if fields["wrong"] else "No model that conewise accepted gave a wrong number."
    refused, reasons = [r for r in results if r["outcome"] == "refused"], []
    for key, reason in REASONS.items():
        reasons.append(names([r for r in refused if key in r["detail"]], reason))
        refused = [r for r in refused if key not in r["detail"]]
    accepted = [r for r in results if r["sites"]]
    sites = [names([r for r in accepted if r["sites"][s]["result"] == "unavailable"], f"`{s}`") for s in SITES]
    shared = "`mlp_act` works, but in expert layers it holds only the neurons of the shared expert"
    sites.append(names([r for r in accepted if r.get("shared_expert_only")], shared))
    weak = [r for r in accepted if any(s["result"] == "too weak" for s in r["sites"].values())]
    sites.append(names(weak, "The effect was too small to judge at some site"))
    fields |= {"refused": "\n".join(filter(None, reasons)), "sites": "\n".join(filter(None, sites))}
    fields["error"] = f"{max(s.get('error', 0.0) for r in accepted for s in r['sites'].values()):.0e}"
    return Path(__file__).with_name("_compatibility.md").read_text().format(**fields)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="+", metavar="TYPE", choices=list(TYPES), help="try these model types only")
    parser.add_argument("--json", type=Path, metavar="FILE", help="write all results, with errors and effects, to FILE")
    parser.add_argument("--markdown", type=Path, metavar="FILE", help="write a page for the docs to FILE")
    args = parser.parse_args()
    if args.only and args.markdown:
        parser.error("--markdown describes all model types, so it does not go with --only")
    torch.set_num_threads(1)  # more threads do not help such small models
    transformers.utils.logging.set_verbosity_error()
    warnings.filterwarnings("ignore")
    versions = {"conewise": cw.__version__, "transformers": transformers.__version__, "torch": torch.__version__,
                "python": platform.python_version()}  # fmt: skip
    results = []
    for model_type in args.only or sorted(TYPES):
        results.append(r := examine(model_type))
        odd = [f"{site}: {s['result']}" for site, s in r["sites"].items() if s["result"] != "exact"]
        print(f"{model_type:28} {r['outcome']:11} {r['detail'] or '; '.join(odd)}"[:200], flush=True)
    if args.json:
        args.json.write_text(json.dumps({"versions": versions, "results": results}, indent=1) + "\n")
    if args.markdown:
        args.markdown.write_text(markdown(results, versions))
    wrong = [r["type"] for r in results if r["outcome"] == "wrong"]
    print(f"\n{len(results)} model types, {len(wrong)} accepted but wrong {' '.join(wrong)}")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
