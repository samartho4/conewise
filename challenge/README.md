# How few connections does GPT-2 need?

> When Anna and Paul went to the store, Paul gave a drink to …

GPT-2 goes on with "Anna". It has 32,491 connections between its attention heads and MLPs, and most of them have nothing to do with
that. Which ones are enough?

This is an open challenge. Small circuits for this task exist, but they lose a part of the effect as soon as the names or the sentence
change. One reason is that [GPT-2 also looks at gender](../docs/who-gets-the-drink.md), and the usual prompts are mostly about two men.
So here, only circuits count that hold in **new** sentences, with a man and a woman in each of them.

## Results

| Connections | Weakest and strongest sentence | Who | How | Circuit |
| ---: | --- | --- | --- | --- |
| **324** | 83% to 108% | conewise | [the notebook](challenge.ipynb) as it is: 900 sentences from 30 openings and 30 endings | [file](circuits/conewise-324.json) |
| 646 | 87% to 99% | conewise | searched on [the prompts of a benchmark](../benchmarks/mib/README.md) | [Hub](https://huggingface.co/samartho4/conewise-mib-circuits/blob/main/circuits/abs-True/ioi_gpt2/0.02_edges.pt) |

Your name could be on top.

## Take part

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/samartho4/conewise/blob/main/challenge/challenge.ipynb)
[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/samartho4/conewise/blob/main/challenge/challenge.ipynb)

[The notebook](challenge.ipynb) needs about three minutes on a free GPU until you have a first circuit that passes. Then you make it
smaller. There are two ways to send it in:

- **As a file.** `referee.write(circuit, "your-name.json", ...)` makes a small text file. Add it to [circuits](circuits) in a pull
  request, and a line to the table. A robot runs the referee on it.
- **On the Hugging Face Hub.** `circuit.push_to_hub("you/gpt2-names")`, and post the link in
  [the discussion](https://github.com/samartho4/conewise/discussions/8). We test it and add it to the table.

On your machine, the referee is one line:

```bash
python challenge/referee.py your-name.json   # or you/gpt2-names
```

## Rules

1. The model is GPT-2 small, `openai-community/gpt2`.
2. [The referee](referee.py) has ten sentences and twelve names. In every sentence, the circuit has to keep 80% to 120% of what the
   whole model does: the difference between the logits of the right and the wrong name. All other connections carry what they carry
   when the other name is said twice.
3. Among the circuits that pass, the one with the fewest connections wins.
4. Please do not search on the ten sentences or the twelve names. Everything else is allowed: your own sentences, any library, or
   finding connections by hand. Say how you did it, so that others learn from it.
5. The referee may get new sentences one day. Then every circuit in the table is tested again. A circuit that only fits these ten
   will not survive that.
