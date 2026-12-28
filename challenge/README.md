# How few connections does GPT-2 need?

> When Anna and Paul went to the store, Paul gave a drink to …

GPT-2 goes on with "Anna". It has 32,491 connections between its attention heads and MLPs, and most of them have nothing to do with
that. Which ones are enough?

This is an open challenge. Small circuits for this task exist, but they often fail as soon as the names or the sentence change.
So here, only circuits that hold in **new** sentences count.

## Rules

1. The model is GPT-2 small, `openai-community/gpt2`.
2. The referee, [referee.py](referee.py), has ten sentences and twelve names. In each sentence, the circuit
   has to keep 80% to 120% of what the whole model does: the difference between the logits of the right and the wrong name. All other
   connections carry what they carry when the other name is said twice.
3. Among the circuits that pass, the one with the fewest connections wins.
4. Please do not search on the ten sentences or the twelve names. Everything else is allowed: your own sentences, any library, or
   finding connections by hand. Say how you did it, so that others learn from it.
5. The referee may get new sentences one day. Then every circuit in the table is tested again. A circuit that only fits these ten
   will not survive that.

## Results

| Connections | Weakest and strongest sentence | Who | How | Circuit |
| ---: | --- | --- | --- | --- |
| 646 | 87% to 99% | conewise | searched on [the prompts of a benchmark](../benchmarks/mib/README.md) | [on Hugging Face](https://huggingface.co/samartho4/conewise-mib-circuits/blob/main/circuits/abs-True/ioi_gpt2/0.02_edges.pt) |

## Take part

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samartho4/conewise/blob/main/challenge/challenge.ipynb)
[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/samartho4/conewise/blob/main/challenge/challenge.ipynb)

[The notebook](challenge.ipynb) has everything: it checks the circuit at the top of the table, searches one of your own on
a free GPU, and puts it on the Hugging Face Hub. Or do it on your machine:

```python
circuit.push_to_hub("you/gpt2-names")
```

```bash
python challenge/referee.py you/gpt2-names
```

If it passes, post the link in [the discussion](https://github.com/samartho4/conewise/discussions), or add a line to the table in a
pull request. We run the referee once more and put it in.

Circuits from other libraries are welcome too. The file has the format of the
[Mechanistic Interpretability Benchmark](https://github.com/hannamw/MIB-circuit-track), and a list of connections is enough to make
one. Ask in the discussion if you need help.
