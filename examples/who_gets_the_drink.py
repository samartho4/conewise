"""GPT-2 looks at gender when it guesses who gets the drink.

    "When John and Mary went to the store, Peter gave a drink to ..."
    "When John and Mary went to the store, Susan gave a drink to ..."

Nobody is named twice, so there is no right answer.  Only the giver changes: once a man, once a woman.

    python examples/who_gets_the_drink.py                       (GPT-2 small, about a minute on two CPU cores)
    python examples/who_gets_the_drink.py Qwen/Qwen2.5-0.5B     (or another model from the Hugging Face Hub)

It needs only torch and transformers.  With conewise installed, it also shows which attention heads of GPT-2 carry the clue.
"""

import random
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MEN = """John James David Michael Richard Joseph Thomas Christopher Matthew Anthony Mark Paul Kenneth Kevin Brian George Timothy
Ronald Jason Jeffrey Jacob Gary Nicholas Eric Stephen Larry Justin Brandon Benjamin Samuel Gregory Frank Patrick Raymond Jack
Dennis Jerry Tyler Aaron Adam Nathan Douglas Kyle Simon Oliver Victor Bruce Craig Philip Peter Daniel Andrew Steven
Robert""".split()
WOMEN = """Mary Jennifer Linda Barbara Susan Jessica Karen Lisa Nancy Margaret Sandra Ashley Emily Donna Michelle Carol Amanda
Melissa Deborah Stephanie Rebecca Sharon Laura Kathleen Amy Angela Anna Emma Nicole Helen Samantha Katherine Christine Rachel
Maria Heather Diane Julie Victoria Joan Lauren Alice Julia Grace Claire Lucy Sophie Marie Sarah Elizabeth""".split()
SENTENCES = [
    "When {} and {} went to the store, {} gave a drink to",
    "Then, {} and {} had a lot of fun at the harbor. {} gave a basket to",
    "Once {} and {} arrived at the office, {} gave a book to",
    "While {} and {} relaxed, {} gave a ring to",
    "After {} and {} sat down in the garden, {} told a story to",
    "Then, {} and {} went to the station. {} decided to give a book to",
    "Because {} and {} were hungry, {} offered some bread to",
    "While {} and {} were cleaning the kitchen, {} handed a towel to",
]


def rows(tokenizer, per_sentence=100, seed=0):
    """``(a man gives, a woman gives, her name, his name)``.  Every name is one token, and either can be named first."""
    one = lambda name: len(tokenizer(" " + name, add_special_tokens=False)["input_ids"]) == 1  # noqa: E731
    men, women, r, out = list(filter(one, MEN)), list(filter(one, WOMEN)), random.Random(seed), []
    for sentence in SENTENCES:
        for i in range(per_sentence):
            (him, he), (her, she) = r.sample(men, 2), r.sample(women, 2)
            two = (him, her) if i % 2 else (her, him)
            out.append((sentence.format(*two, he), sentence.format(*two, she), " " + her, " " + him))
    return out


@torch.inference_mode()
def lead(model, tokenizer, texts, her, him, batch=50):
    """The logit of her name minus the logit of his, for every sentence.  Above zero, the model would rather say her name."""
    first = lambda name: tokenizer(name, add_special_tokens=False)["input_ids"][0]  # noqa: E731
    start, out = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id, []
    for k in range(0, len(texts), batch):
        ids = [[start, *tokenizer(t, add_special_tokens=False)["input_ids"]] for t in texts[k : k + batch]]
        last = torch.tensor([len(x) - 1 for x in ids])
        tokens = torch.tensor([x + [start] * (int(last.max()) + 1 - len(x)) for x in ids])
        mask = (torch.arange(tokens.shape[1])[None] <= last[:, None]).long()
        logits = model(input_ids=tokens, attention_mask=mask).logits[torch.arange(len(ids)), last].float()
        for row, a, b in zip(logits, her[k : k + batch], him[k : k + batch]):
            out.append(float(row[first(a)] - row[first(b)]))
    return torch.tensor(out)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "openai-community/gpt2"
    tokenizer, model = (
        AutoTokenizer.from_pretrained(name),
        AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval(),
    )
    man, woman, her, him = map(list, zip(*rows(tokenizer)))
    by_man, by_woman = lead(model, tokenizer, man, her, him), lead(model, tokenizer, woman, her, him)
    print(f"{name}, {len(man)} sentences")
    print(f"a man gives it:    {(by_man > 0).float().mean():4.0%} go to the woman   (logit difference {by_man.mean():+.2f})")
    print(
        f"a woman gives it:  {(by_woman > 0).float().mean():4.0%} go to the woman   (logit difference {by_woman.mean():+.2f})"
    )
    moved = (by_man > by_woman).float().mean()
    print(f"the giver's name moves it towards the other gender in {moved:.0%} of the sentences")

    if name.endswith("gpt2"):
        try:
            import conewise as cw
        except ImportError:
            sys.exit("\npip install conewise   to see which attention heads do it")
        some = slice(None, None, 8)
        m = cw.Model(model, tokenizer)
        pair = m.pair(clean=man[some], corrupt=woman[some], answer=her[some], foil=him[some], bos=True)
        print("\nCopy the output of one head from the sentence with the man into the one with the woman.")
        print("How much of the change comes back?")
        print(m.patch(pair, "z"))
