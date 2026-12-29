"""Who gets the drink, in other models: the table in docs/who-gets-the-drink.md.

    python benchmarks/drink/other_models.py EleutherAI/pythia-410m
    python benchmarks/drink/other_models.py NousResearch/Meta-Llama-3.1-8B     (8 GB of memory, nine minutes on two CPU cores)

192 sentences for each model.  Everything is computed in float32, but the weights stay in memory as they are in the file: every
layer is widened right before it runs.  So Llama 3.1 8B needs no large machine.  The script needs only torch and transformers.
"""

import pathlib
import random
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "examples"))
from who_gets_the_drink import MEN, SENTENCES, WOMEN  # noqa: E402


def rows(tokenizer, per_sentence=24, seed=1):
    """``(a man gives, a woman gives, her name, his name)``.  Every name is one token, and either can be named first."""
    one = lambda name: len(tokenizer(" " + name, add_special_tokens=False)["input_ids"]) == 1  # noqa: E731
    men, women, r, out = list(filter(one, MEN)), list(filter(one, WOMEN)), random.Random(seed), []
    for sentence in SENTENCES:
        for i in range(per_sentence):
            him, her = r.choice(men), r.choice(women)
            he, she = r.choice([n for n in men if n != him]), r.choice([n for n in women if n != her])
            two = (him, her) if i % 2 else (her, him)
            out.append((sentence.format(*two, he), sentence.format(*two, she), " " + her, " " + him))
    return out


def in_float32(model):
    """Every layer computes in float32, one after the other.  The weights in memory do not change."""
    kept, base = {}, model.base_model

    def widen(module, args):
        for p in module.parameters():
            kept[p] = p.data
            p.data = p.data.float()

    def back(module, args, out):
        for p in module.parameters():
            p.data = kept.pop(p)

    for module in (*base.layers, getattr(base, "norm", None) or base.final_layer_norm):
        module.register_forward_pre_hook(widen)
        module.register_forward_hook(back)


@torch.inference_mode()
def lead(model, tokenizer, texts, her, him):
    """The logit of her name minus the logit of his, for every sentence."""
    first = lambda name: tokenizer(name, add_special_tokens=False)["input_ids"][0]  # noqa: E731
    start = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    ids = [[start, *tokenizer(t, add_special_tokens=False)["input_ids"]] for t in texts]
    last = torch.tensor([len(x) - 1 for x in ids])
    tokens = torch.tensor([x + [start] * (int(last.max()) + 1 - len(x)) for x in ids])
    mask = (torch.arange(tokens.shape[1])[None] <= last[:, None]).long()
    embed, unembed = model.get_input_embeddings(), model.get_output_embeddings().weight
    scale = getattr(embed, "scalar_embed_scale", 1.0)  # Gemma
    states = model.base_model(inputs_embeds=embed.weight[tokens].float() * scale, attention_mask=mask, use_cache=False)
    states, cap, out = states.last_hidden_state, getattr(model.config, "final_logit_softcapping", None), []
    for state, a, b in zip(states[torch.arange(len(ids)), last], her, him):
        logits = unembed[[first(a), first(b)]].float() @ state
        out.append(logits if cap is None else cap * torch.tanh(logits / cap))
    return torch.stack(out).diff(dim=1).neg().flatten()


if __name__ == "__main__":
    for name in sys.argv[1:]:
        tokenizer, model = AutoTokenizer.from_pretrained(name), AutoModelForCausalLM.from_pretrained(name, dtype="auto").eval()
        if name.split("/")[-1].startswith("gpt2"):
            model = model.float()
        man, woman, her, him = map(list, zip(*rows(tokenizer)))
        if next(model.parameters()).dtype != torch.float32:
            in_float32(model)
            both = lead(model, tokenizer, man + woman, her * 2, him * 2)
        else:
            from who_gets_the_drink import lead as plain

            both = plain(model, tokenizer, man + woman, her * 2, him * 2)
        by_man, by_woman = both.chunk(2)
        share = lambda x: f"{x.float().mean():.0%}"  # noqa: E731
        print(
            f"{name:34} a man gives: the woman in {share(by_man > 0)}   a woman gives: {share(by_woman > 0)}   "
            f"towards the other gender in {share(by_man > by_woman)}, by {(by_man - by_woman).mean():.2f} logits",
            flush=True,
        )
