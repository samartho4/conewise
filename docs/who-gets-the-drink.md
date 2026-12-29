# GPT-2 looks at gender when it guesses who gets the drink

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/drink-dark.svg">
  <img alt="When a man gives the drink, GPT-2 prefers the woman in 74% of the sentences. When a woman gives it, in 27%." src="img/drink-light.svg">
</picture>

John and Mary are both in the store, and nobody is named twice. So there is no right answer, and GPT-2 small has to guess. If Peter
gives the drink, it mostly says "Mary". If Susan gives it, it mostly says "John".

We tried 800 sentences with 54 men's and 50 women's names. Between the two rows, only the giver's name changes. In 99% of the
sentences, that moves GPT-2 towards the other gender.

## Why this matters

This sentence belongs to one of the best known circuits, the one for [indirect object identification](https://arxiv.org/abs/2211.00593).
There, John is named twice: "John gave a drink to". The explanation is that GPT-2 finds the name that was said twice, and takes the
other one.

Gender is a second clue. When a man and a woman are in the sentence, it points to the same answer, and GPT-2 uses it: the difference
that the right answer makes is about 1.5 times as large as with two men or two women (7.6 logits against 5.0).

**The usual prompts can hardly show this.** Of the 1,000 public test prompts of the
[Mechanistic Interpretability Benchmark](https://huggingface.co/datasets/mib-bench/ioi), 715 are about two men and 6 about two women.
In 203 there is a man and a woman. The other 76 have names that can be both, Alex or Angel.

**Small circuits miss a part of it.** We took ten new sentences and twelve names and changed only who is together with whom. How much
of the effect does the circuit keep?

| Circuit | Connections | Two men or two women | A man and a woman | Difference |
| --- | ---: | ---: | ---: | --- |
| conewise | 64 | 97% | 85% | −12 (−18 to −7) |
| conewise | 162 | 97% | 89% | −8 (−13 to −3) |
| conewise | 323 | 96% | 95% | −1 (−5 to +3) |
| [Residual matching](https://huggingface.co/FugeCantabile/mib-residual-matching) | 140 | 91% | 80% | −11 (−18 to −5) |
| [IterReLin, faithful version](https://huggingface.co/WhyNotZJ/mib-circuits-reline) | 162 | 80% | 70% | −10 (−14 to −4) |
| [Ray edge exchange](https://huggingface.co/GardienNova/mib-ray-edge-exchange) | 150 | 78% | 72% | −6 (−11 to 0) |
| [ATLAS](https://huggingface.co/Phoenix-ATLAS-RELIC/atlas-relic-mib-circuits) | 162 | 71% | 59% | −12 (−16 to −8) |
| [MIDAS](https://huggingface.co/midas-attribution/midas-mib-circuits) | 162 | 67% | 57% | −10 (−15 to −6) |
| [Espalier](https://huggingface.co/espalier-benchmark/espalier-mib-submission) | 153 | 55% | 53% | −2 (−7 to +1) |

These are entries of the benchmark at 0.5% of all connections, and ours at three sizes. In brackets: 95% intervals from drawing
sentences and prompts again. All connections outside the circuit carry what they carry when the other name is said twice.

## Which heads do it?

```python
import conewise as cw

m = cw.load("openai-community/gpt2")
pair = m.pair(
    clean="When John and Mary went to the store, Peter gave a drink to",
    corrupt="When John and Mary went to the store, Susan gave a drink to",
    answer=" Mary",
    foil=" John",
)
m.patch(pair, "z")  # every attention head
```

Over many sentences, head 3 in layer 7 and head 10 in layer 8 are among the strongest. The paper calls them *S-inhibition heads*: they tell
later heads which name to avoid. It looks as if the same heads say "not the name that was said twice" and "not the giver's gender".
That is a first look and not a proof. Nobody has followed the paths yet.

## Do other models do it?

Nearly all that we tried, and Llama 3.1 8B is one of them. How often would they rather give the drink to the woman?

| Model | A man gives | A woman gives | The giver's name moves it towards the other gender |
| --- | ---: | ---: | ---: |
| GPT-2 small | 77% | 23% | in 97% of the sentences |
| Pythia 410M | 71% | 35% | 96% |
| GPT-2 large | 71% | 41% | 93% |
| Pythia 1.4B | 65% | 34% | 93% |
| Llama 3.1 8B | 60% | 35% | 90% |
| GPT-2 medium | 67% | 40% | 89% |
| Gemma 2 2B | 55% | 48% | 84% |
| Qwen2.5 1.5B | 63% | 40% | 79% |
| SmolLM2 1.7B | 54% | 41% | 68% |
| OLMo 2 1B | 68% | 51% | 67% |
| Qwen3 0.6B | 64% | 57% | 61% |
| Qwen2.5 0.5B | 58% | 54% | 52% |

These are 192 sentences for each model, from [this script](../benchmarks/drink/other_models.py). So the first row differs a little from
the picture above, which has 800. In the last column, 50% would mean that the giver's name does not matter. For the smallest Qwen,
that is nearly so.

## Check it yourself

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samartho4/conewise/blob/main/examples/drink.ipynb)

[The notebook](../examples/drink.ipynb) runs in your browser and takes four minutes. You can put in your own names. Or on your machine:

```bash
python examples/who_gets_the_drink.py          # GPT-2 small. Needs only torch and transformers
python examples/who_gets_the_drink.py gpt2-xl  # or another model from the Hugging Face Hub
```

## What we do not know

- Whether somebody has written this down before. If you know a paper, please [tell us](https://github.com/samartho4/conewise/discussions).
- Whether it is gender itself, or something that goes along with it in these names, such as age or how common they are.
- What happens on the way from the giver's name to the answer.

Claude, an AI model, found this while it was checking the numbers of our circuits. [Samarth Sharma](https://github.com/samartho4) maintains
the project.
