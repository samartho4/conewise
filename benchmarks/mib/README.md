# Finding circuits: the MIB benchmark

The circuit track of the [Mechanistic Interpretability Benchmark](https://github.com/aaronmueller/MIB) asks for nine
circuits per task and model, with at most 0.1% to 50% of all edges. Every other edge carries the activation of a
counterfactual prompt. *Faithfulness* says how much of the model's logit difference is left: 1 is all of it, 0 is none.
Two scores summarise the nine values:

- **CPR**, the area under faithfulness. Higher is better, and there is no upper limit: a circuit may do the task more
  strongly than the model does.
- **CMD**, the area between faithfulness and 1. Lower is better, and 0 is perfect.

CPR rewards amplification, and CMD rewards an exact copy. If you want to explain a model, look at CMD.

<!-- TABLES -->
The columns with percentages are the faithfulness of the nine circuits.

### CPR (higher is better)

**GPT-2, IOI** (1,000 prompts)

| | CPR | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 8.836 | 8.672 to 9.006 | 0.10 | 0.43 | 2.07 | 5.03 | 9.50 | 11.05 | 11.50 | 11.74 | 11.74 |
| IterReLin | 8.756 | 8.591 to 8.926 | 0.68 | 1.54 | 3.51 | 5.90 | 9.20 | 10.78 | 11.42 | 11.62 | 11.62 |
| MAttr | 7.943 | 7.795 to 8.095 | 0.69 | 1.64 | 3.23 | 6.46 | 8.64 | 9.99 | 10.38 | 10.42 | 10.48 |

Difference of conewise, prompt by prompt, with 95% intervals: +0.080 against IterReLin (+0.062 to +0.097); +0.893 against MAttr (+0.865 to +0.921).

**Qwen2.5-0.5B, IOI** (1,000 prompts)

| | CPR | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 4.502 | 4.439 to 4.567 | 1.40 | 2.99 | 4.35 | 4.98 | 5.40 | 5.57 | 5.66 | 5.75 | 5.71 |
| IterReLin | 4.416 | 4.354 to 4.481 | 1.56 | 2.96 | 4.51 | 4.91 | 5.36 | 5.55 | 5.56 | 5.60 | 5.60 |
| MAttr | 4.062 | 4.006 to 4.121 | 1.69 | 3.09 | 4.39 | 4.84 | 5.12 | 5.19 | 5.20 | 5.10 | 5.08 |

Difference: +0.086 against IterReLin (+0.078 to +0.094); +0.440 against MAttr (+0.424 to +0.456).

**Qwen2.5-0.5B, multiple choice** (50 prompts)

| | CPR | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 7.555 | 7.276 to 7.870 | 1.85 | 3.16 | 5.34 | 6.57 | 8.17 | 9.40 | 9.77 | 9.93 | 9.93 |
| IterReLin | 7.515 | 7.232 to 7.834 | 2.67 | 3.35 | 5.18 | 6.80 | 8.11 | 9.40 | 9.78 | 9.86 | 9.86 |
| MAttr | 7.006 | 6.746 to 7.302 | 2.10 | 3.72 | 5.82 | 7.55 | 8.62 | 9.27 | 9.38 | 9.19 | 8.96 |

Difference: +0.040 against IterReLin (+0.034 to +0.046); +0.549 against MAttr (+0.523 to +0.575).

### CMD (lower is better)

**GPT-2, IOI** (1,000 prompts)

| | CMD | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RayEdge | 0.0087 | 0.0080 to 0.0095 | 0.17 | 0.77 | 0.85 | 0.94 | 0.90 | 0.97 | 0.99 | 1.01 | 1.00 |
| ResMatch2 | 0.0102 | 0.0091 to 0.0117 | 0.12 | 0.38 | 0.91 | 0.91 | 0.89 | 0.97 | 0.97 | 1.00 | 1.00 |
| Espalier | 0.0116 | 0.0109 to 0.0125 | 0.01 | 0.20 | 0.46 | 0.80 | 1.03 | 1.00 | 0.97 | 0.99 | 1.00 |
| ATLAS | 0.0139 | 0.0130 to 0.0148 | 0.11 | 0.23 | 0.62 | 0.78 | 1.07 | 0.98 | 0.95 | 0.99 | 1.00 |
| **conewise** | 0.0230 | 0.0207 to 0.0251 | 0.59 | 0.80 | 0.91 | 0.92 | 0.92 | 0.92 | 0.91 | 0.97 | 0.99 |
| IterReLin-faithful | 0.0346 | 0.0260 to 0.0429 | 0.68 | 0.82 | 0.87 | 0.89 | 0.90 | 0.89 | 0.89 | 0.96 | 0.97 |

## How the numbers were made

- **Search** on the training split. The validation split chooses between the circuits that a search proposes. All
  settings were chosen on validation prompts, too.
- **Scores** on the public test split. The CPR circuits were scored once, when the method was final. The CMD circuits were scored
  twice: the first ones got 0.037, which showed that they fit the validation prompts too closely. Circuits are now chosen by
  their error on every single prompt and not by the mean, and the table has the second score.
- **Everybody is scored with the same code.** Circuits of other submissions were downloaded from the repositories that
  the leaderboard links to, and scored on the same prompts by [`score_submissions.py`](score_submissions.py).
- **That code is not the official evaluator, but agrees with it.** See below.
- **Hardware:** two CPU cores with 6 GB of memory. No GPU.

To repeat it for GPT-2 and IOI:

```bash
conewise bench search --model gpt2 --task ioi --objective maximise --out circuits/ioi_gpt2 \
    --steps 800 600 500 500 500 400 300 250 250 --checkpoint search.ckpt   # about 40 minutes on two cores
python benchmarks/mib/score_submissions.py --model gpt2 --task ioi --ours circuits/ioi_gpt2
```

Small differences are normal, because processors round differently. Two of the nine GPT-2 circuits, at 0.1% and 0.5%, were
found by an earlier version of the search and will not come out the same. The steps for Qwen2.5-0.5B, both with
`--batch-size 8`, were `400 250 150 120 120 80 80 60 60` for IOI and `250 200 120 100 100 60 60 50 50` for multiple choice.
The multiple-choice circuits of 20% and 10% then got 250 and 150 steps more.

## What the numbers do not show

- **They are not leaderboard scores.** The leaderboard uses a private test split. These circuits have not been submitted.
- **Three of twelve columns.** The leaderboard also has Gemma 2, Llama 3.1 and three more tasks. They need more memory
  than this machine has, and the edge kernel does not support Gemma.
- **Submissions change.** The files were downloaded on 26 December 2026.

## Agreement with the official evaluator

The scores come from the edge kernel of conewise, because the official evaluator is slow on a CPU. The two were compared on
the same prompts, with the circuits of conewise:

| | prompts | CPR, official code | CPR, conewise | largest difference in faithfulness |
| --- | ---: | ---: | ---: | ---: |
| GPT-2, IOI | first 100 | 9.0169 | 9.0169 | 0.00001 |
| Qwen2.5-0.5B, multiple choice | first 10 | 7.5122 | 7.5122 | 0.00002 |

It also gives the scores that IterReLin published for its own circuits: 8.756 on GPT-2 and 7.515 on multiple choice. On
Qwen2.5-0.5B with IOI it gives 4.416, where 4.410 was published. That column was scored with bfloat16 matrix products to
save time, for all methods alike.

The official evaluator was run with one change that does not affect its results: a product that TransformerLens computes in a
slow way was replaced by the same product as an einsum.
