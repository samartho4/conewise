# Finding circuits: the MIB benchmark

The circuit track of the [Mechanistic Interpretability Benchmark](https://github.com/aaronmueller/MIB) asks for nine
circuits per task and model, with at most 0.1% to 50% of all edges. Every other edge carries the activation of a
counterfactual prompt. *Faithfulness* says how much of the model's logit difference is left: 1 is all of it, 0 is none.
Two scores summarise the nine values:

- **CMD**, the area between faithfulness and 1. Lower is better, and 0 means that the circuits behave like the model.
- **CPR**, the area under faithfulness. Higher is better, and there is no upper limit: a circuit may do the task more
  strongly than the model does.

The two want different circuits, so there is one search for each. If you want to explain a model, look at CMD.

## Public test split

All twelve pairs of a model and a task. IOI is the names task, ARC the AI2 Reasoning Challenge. A dash means that an entry
has no circuits for a pair.

### CMD (lower is better)

<!-- OVERVIEW-CMD -->
| | **conewise** | [Ray edge exchange](https://huggingface.co/GardienNova/mib-ray-edge-exchange) | [ATLAS-RELIC](https://huggingface.co/Phoenix-ATLAS-RELIC/atlas-relic-mib-circuits) | [Response-calibrated matching](https://huggingface.co/FugeCantabile/mib-response-calibrated-circuits) | [Espalier](https://huggingface.co/espalier-benchmark/espalier-mib-submission) | [IterReLin, faithful version](https://huggingface.co/WhyNotZJ/mib-circuits-reline) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-2, IOI | **0.0049** | 0.0087 | 0.0139 | 0.0102 | 0.0116 | 0.0346 |
| Qwen2.5-0.5B, IOI | 0.0043 | 0.0080 | 0.0072 | 0.0071 | 0.0095 | **0.0011** |
| Qwen2.5-0.5B, multiple choice | **0.0010** | 0.0035 | 0.0582 | 0.0035 | 0.0675 | 0.0046 |
<!-- /OVERVIEW-CMD -->

<details>
<summary>All sizes, with 95% intervals</summary>

The columns with percentages are the faithfulness of the nine circuits.

<!-- CMD -->
**GPT-2, IOI** (1,000 prompts)

| | CMD | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 0.0049 | 0.0042 to 0.0055 | 0.507 | 0.978 | 0.955 | 0.977 | 0.971 | 0.981 | 0.994 | 1.010 | 0.999 |
| Ray edge exchange | 0.0087 | 0.0080 to 0.0095 | 0.167 | 0.772 | 0.848 | 0.936 | 0.901 | 0.969 | 0.995 | 1.010 | 1.003 |
| Response-calibrated matching | 0.0102 | 0.0091 to 0.0117 | 0.122 | 0.385 | 0.909 | 0.907 | 0.892 | 0.967 | 0.974 | 1.002 | 1.004 |
| Espalier | 0.0116 | 0.0109 to 0.0125 | 0.012 | 0.196 | 0.457 | 0.804 | 1.029 | 1.000 | 0.971 | 0.991 | 1.003 |
| ATLAS-RELIC | 0.0139 | 0.0130 to 0.0148 | 0.107 | 0.230 | 0.617 | 0.782 | 1.069 | 0.977 | 0.955 | 0.992 | 1.003 |
| IterReLin, faithful version | 0.0346 | 0.0260 to 0.0429 | 0.679 | 0.822 | 0.872 | 0.885 | 0.896 | 0.893 | 0.893 | 0.961 | 0.973 |

Difference of conewise, prompt by prompt, with 95% intervals: -0.0038 against Ray edge exchange (-0.0047 to -0.0030); -0.0053 against Response-calibrated matching (-0.0069 to -0.0042); -0.0067 against Espalier (-0.0079 to -0.0057); -0.0090 against ATLAS-RELIC (-0.0101 to -0.0079); -0.0298 against IterReLin, faithful version (-0.0380 to -0.0211).

**Qwen2.5-0.5B, IOI** (1,000 prompts)

| | CMD | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IterReLin, faithful version | 0.0011 | 0.0003 to 0.0080 | 0.982 | 1.005 | 1.005 | 1.005 | 1.005 | 1.001 | 1.001 | 1.001 | 1.001 |
| **conewise** | 0.0043 | 0.0034 to 0.0051 | 0.864 | 0.930 | 0.942 | 0.963 | 0.967 | 0.993 | 1.004 | 0.991 | 0.999 |
| Response-calibrated matching | 0.0071 | 0.0054 to 0.0087 | 0.447 | 0.637 | 0.959 | 0.991 | 0.946 | 0.984 | 0.993 | 0.989 | 0.997 |
| ATLAS-RELIC | 0.0072 | 0.0063 to 0.0084 | 0.310 | 0.425 | 0.702 | 0.888 | 1.009 | 0.995 | 0.975 | 0.998 | 0.997 |
| Ray edge exchange | 0.0080 | 0.0068 to 0.0092 | 0.679 | 0.947 | 0.929 | 0.912 | 0.950 | 0.981 | 0.971 | 0.989 | 0.998 |
| Espalier | 0.0095 | 0.0086 to 0.0106 | 0.294 | 0.461 | 0.885 | 1.007 | 1.070 | 0.951 | 0.967 | 0.998 | 0.997 |

Difference of conewise, prompt by prompt, with 95% intervals: -0.0038 against Ray edge exchange (-0.0047 to -0.0027); -0.0028 against Response-calibrated matching (-0.0043 to -0.0013); -0.0053 against Espalier (-0.0063 to -0.0044); -0.0030 against ATLAS-RELIC (-0.0040 to -0.0021); +0.0031 against IterReLin, faithful version (-0.0040 to +0.0043).

**Qwen2.5-0.5B, multiple choice** (50 prompts)

| | CMD | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 0.0010 | 0.0008 to 0.0029 | 0.996 | 1.003 | 0.988 | 0.991 | 1.012 | 1.001 | 1.005 | 1.000 | 0.999 |
| Response-calibrated matching | 0.0035 | 0.0027 to 0.0089 | 0.272 | 0.588 | 0.959 | 1.000 | 0.988 | 0.990 | 0.990 | 0.999 | 0.999 |
| Ray edge exchange | 0.0035 | 0.0018 to 0.0085 | 0.665 | 1.012 | 1.001 | 1.015 | 1.007 | 1.001 | 1.004 | 1.012 | 1.001 |
| IterReLin, faithful version | 0.0046 | 0.0004 to 0.0173 | 0.994 | 1.006 | 1.014 | 1.009 | 1.009 | 1.006 | 1.006 | 1.006 | 1.006 |
| ATLAS-RELIC | 0.0582 | 0.0522 to 0.0642 | 0.475 | 0.661 | 0.876 | 1.163 | 1.652 | 1.288 | 0.928 | 0.878 | 1.003 |
| Espalier | 0.0675 | 0.0636 to 0.0713 | 0.306 | 0.296 | 0.559 | 0.653 | 0.762 | 0.455 | 0.672 | 0.955 | 0.997 |

Difference of conewise, prompt by prompt, with 95% intervals: -0.0025 against Ray edge exchange (-0.0067 to +0.0000); -0.0024 against Response-calibrated matching (-0.0072 to -0.0006); -0.0665 against Espalier (-0.0698 to -0.0616); -0.0572 against ATLAS-RELIC (-0.0623 to -0.0505); -0.0036 against IterReLin, faithful version (-0.0151 to +0.0013).

<!-- /CMD -->

</details>

### CPR (higher is better)

<!-- OVERVIEW-CPR -->
| | **conewise** | [MAttr](https://huggingface.co/aryaman/mattr-mib-circuits) | [IterReLin](https://huggingface.co/WhyNotZJ/mib-circuits-reline) |
| --- | ---: | ---: | ---: |
| GPT-2, IOI | **8.96** | 7.94 | 8.76 |
| Qwen2.5-0.5B, IOI | **4.68** | 4.06 | 4.42 |
| Qwen2.5-0.5B, multiple choice | **7.65** | 7.01 | 7.51 |
<!-- /OVERVIEW-CPR -->

<details>
<summary>All sizes, with 95% intervals</summary>

<!-- CPR -->
**GPT-2, IOI** (1,000 prompts)

| | CPR | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 8.955 | 8.786 to 9.126 | 0.18 | 0.18 | 2.96 | 5.77 | 9.25 | 10.96 | 11.70 | 11.89 | 11.93 |
| IterReLin | 8.756 | 8.591 to 8.926 | 0.68 | 1.54 | 3.51 | 5.90 | 9.20 | 10.78 | 11.42 | 11.62 | 11.62 |
| MAttr | 7.943 | 7.795 to 8.096 | 0.69 | 1.64 | 3.23 | 6.46 | 8.64 | 9.99 | 10.38 | 10.42 | 10.48 |

Difference of conewise, prompt by prompt, with 95% intervals: +0.199 against IterReLin (+0.179 to +0.218); +1.013 against MAttr (+0.982 to +1.043).

**Qwen2.5-0.5B, IOI** (1,000 prompts)

| | CPR | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 4.676 | 4.611 to 4.744 | 1.40 | 2.99 | 4.20 | 4.95 | 5.39 | 5.81 | 5.85 | 5.98 | 5.98 |
| IterReLin | 4.416 | 4.354 to 4.481 | 1.56 | 2.96 | 4.51 | 4.91 | 5.36 | 5.55 | 5.56 | 5.60 | 5.60 |
| MAttr | 4.062 | 4.007 to 4.121 | 1.69 | 3.09 | 4.39 | 4.84 | 5.12 | 5.19 | 5.20 | 5.10 | 5.08 |

Difference of conewise, prompt by prompt, with 95% intervals: +0.260 against IterReLin (+0.249 to +0.272); +0.614 against MAttr (+0.596 to +0.633).

**Qwen2.5-0.5B, multiple choice** (50 prompts)

| | CPR | 95% interval | 0.1% | 0.2% | 0.5% | 1% | 2% | 5% | 10% | 20% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **conewise** | 7.651 | 7.366 to 7.979 | 2.53 | 3.42 | 5.71 | 7.37 | 8.78 | 9.64 | 9.89 | 10.02 | 10.02 |
| IterReLin | 7.515 | 7.232 to 7.834 | 2.67 | 3.35 | 5.18 | 6.80 | 8.11 | 9.40 | 9.78 | 9.86 | 9.86 |
| MAttr | 7.006 | 6.746 to 7.302 | 2.10 | 3.72 | 5.82 | 7.55 | 8.62 | 9.27 | 9.38 | 9.19 | 8.96 |

Difference of conewise, prompt by prompt, with 95% intervals: +0.137 against IterReLin (+0.125 to +0.148); +0.645 against MAttr (+0.615 to +0.678).

<!-- /CPR -->

</details>

## Prompts that nobody has seen

The leaderboard uses a private split. For the names task, that split has names and objects that are not in the public data
([paper](https://arxiv.org/abs/2504.13151), section 2.1). So all circuits were also scored on prompts with names, objects and
nouns that occur in no public split and in none of our searches ([`unseen_prompts.py`](unseen_prompts.py)). There are 1,000
such prompts for the names task, in the sentence patterns of the public test split, and 1,000 for multiple choice (500 for
Qwen2.5).

CMD:

<!-- OVERVIEW-UNSEEN-CMD -->
| | **conewise** | [Ray edge exchange](https://huggingface.co/GardienNova/mib-ray-edge-exchange) | [ATLAS-RELIC](https://huggingface.co/Phoenix-ATLAS-RELIC/atlas-relic-mib-circuits) | [Response-calibrated matching](https://huggingface.co/FugeCantabile/mib-response-calibrated-circuits) | [Espalier](https://huggingface.co/espalier-benchmark/espalier-mib-submission) | [IterReLin, faithful version](https://huggingface.co/WhyNotZJ/mib-circuits-reline) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-2, IOI | **0.0037** | 0.0113 | 0.0084 | 0.0119 | 0.0094 | 0.2344 |
| Qwen2.5-0.5B, IOI | **0.0035** | 0.0110 | 0.0164 | 0.0121 | 0.0089 | 0.0678 |
| Qwen2.5-0.5B, multiple choice | 0.0009 | 0.0040 | 0.0585 | 0.0031 | 0.0719 | **0.0002** |
<!-- /OVERVIEW-UNSEEN-CMD -->

CPR:

<!-- OVERVIEW-UNSEEN-CPR -->
| | **conewise** | [MAttr](https://huggingface.co/aryaman/mattr-mib-circuits) | [IterReLin](https://huggingface.co/WhyNotZJ/mib-circuits-reline) |
| --- | ---: | ---: | ---: |
| GPT-2, IOI | **7.99** | 5.92 | 5.86 |
| Qwen2.5-0.5B, IOI | **4.03** | 2.65 | 3.14 |
| Qwen2.5-0.5B, multiple choice | **7.66** | 7.00 | 7.53 |
<!-- /OVERVIEW-UNSEEN-CPR -->

We do not know how the other circuits were trained, and some may have been chosen with the public test split in mind, as the
benchmark allows. These tables show how well circuits carry over to new words, not who has the better method.

## How the numbers were made

- **Training prompts.** For the names task and multiple choice: the sentence patterns of the public training and validation
  splits, filled with their names and objects and with new ones ([`wider_prompts.py`](wider_prompts.py)). For arithmetic and ARC:
  the public training split. Nothing that occurs in the public test split was used.
- **CMD circuits** come from `MatchSearch` and **CPR circuits** from `CircuitSearch`. [How it works](../../docs/how-it-works.md)
  explains both. For GPT-2 and Qwen2.5, the CPR search first ran on the public training split and then continued on the wider
  prompts. All settings are in [`entry.py`](entry.py) for these two models, and in [`large.py`](large.py) for the others.
- **Choosing.** Circuits and settings were chosen on held-out prompts, never on the test split.
- **Looks at the public test split.** Every circuit in the tables was scored once. Earlier versions for GPT-2 and Qwen2.5 had
  been scored before: one of each CPR set (8.84, 4.50 and 7.55), and two of the GPT-2 CMD set (0.037 and 0.023).
- **Everybody is scored with the same code.** Circuits of other submissions were downloaded between 26 and 29 December 2026 from
  the repositories that the leaderboard links to, and scored on the same prompts by [`score_submissions.py`](score_submissions.py).
- **Which other entries.** For GPT-2 and Qwen2.5, we scored all with public circuits and show the best ones. For Gemma 2 and
  Llama 3.1, we scored the entry with the highest CPR on the leaderboard (MAttr), and for CMD those that try to match the
  model and have circuits for all twelve pairs.
- **That code is not the official evaluator, but agrees with it.** See below.
- **Hardware.** GPT-2 and Qwen2.5: two CPU cores with 6 GB of memory. Gemma 2: two NVIDIA T4 GPUs, one search on each. Llama 3.1:
  two T4 GPUs together. The CMD circuits of IOI and arithmetic come from one NVIDIA L4, as do the two smallest ones of ARC
  Challenge. On the GPUs, searches and scores used float16.

To repeat it for GPT-2 and the names task:

```bash
# circuits for CMD, about 45 minutes on two cores
python benchmarks/mib/entry.py match --model gpt2 --task ioi --out circuits
# circuits for CPR, about 40 and 15 minutes
conewise bench search --model gpt2 --task ioi --objective maximise --out first/ioi_gpt2 \
    --steps 800 600 500 500 500 400 300 250 250 --checkpoint first.ckpt
python benchmarks/mib/entry.py maximise --model gpt2 --task ioi --out circuits --start first/ioi_gpt2
# scores of all submissions and of yours
python benchmarks/mib/score_submissions.py --model gpt2 --task ioi --ours circuits/abs-True/ioi_gpt2
```

Small differences are normal, because processors round differently. The first CPR search used these steps for Qwen2.5-0.5B, both
with `--batch-size 8`: `400 250 150 120 120 80 80 60 60` for the names task and `250 200 120 100 100 60 60 50 50` for multiple
choice.

## What the numbers do not show

- **They are not leaderboard scores.** The leaderboard uses its private split.
- **A high CPR is not an explanation.** Those circuits amplify the behaviour many times over.

## Agreement with the official evaluator

The scores come from the edge kernel of conewise, because the official evaluator is slow on a CPU. The two were compared on
the same prompts:

<!-- OFFICIAL -->
| circuits | prompts | official code | conewise | largest difference in faithfulness |
| --- | --- | ---: | ---: | ---: |
| GPT-2, IOI, for CMD | first 100 | 0.0038 | 0.0038 | 0.000000 |
| GPT-2, IOI, for CPR | first 100 | 9.1860 | 9.1860 | 0.000006 |
| Qwen2.5-0.5B, IOI, for CMD | first 20 | 0.0046 | 0.0046 | 0.000001 |
| Qwen2.5-0.5B, IOI, for CPR | first 20 | 4.8200 | 4.8200 | 0.000003 |
| Qwen2.5-0.5B, multiple choice, for CMD | first 10 | 0.0029 | 0.0029 | 0.000001 |
| Qwen2.5-0.5B, multiple choice, for CPR | first 10 | 7.6023 | 7.6023 | 0.000007 |
| Gemma 2 2B, IOI, for CMD | first 40 | 0.0070 | 0.0061 | 0.003 |
| Gemma 2 2B, IOI, for CPR | first 40 | 5.1173 | 5.1089 | 0.014 |
| Gemma 2 2B, multiple choice, for CMD | all 50 | 0.0012 | 0.0016 | 0.003 |
| Gemma 2 2B, multiple choice, for CPR | all 50 | 4.9487 | 4.9564 | 0.021 |
| Gemma 2 2B, ARC Easy, for CMD | first 10 | 0.0073 | 0.0093 | 0.006 |
| Gemma 2 2B, ARC Easy, for CPR | first 10 | 5.6905 | 5.6929 | 0.019 |
| Llama 3.1 8B, IOI, for CMD | first 20 | 0.0037 | 0.0035 | 0.001 |

The files were loaded with `Graph.from_pt`, exactly as they are published. For GPT-2 and Qwen2.5, both ran in float32. For Gemma 2
and Llama 3.1, the official code ran in bfloat16, as on the leaderboard, and conewise in float16. Rounding explains the larger
differences there: on a small Gemma 2 with random weights and equal precision, the two agree to about 0.0000001.
<!-- /OFFICIAL -->

The kernel also gives the scores that IterReLin published for its own circuits: 8.756 on GPT-2 and 7.515 on multiple choice. On
Qwen2.5-0.5B with the names task it gives 4.416, where 4.410 was published. That column was scored with bfloat16 matrix products
to save time, for all methods alike.

The official evaluator was run with two changes that do not affect its results. A product that TransformerLens computes in a
slow way was replaced by the same product as an einsum. And Llama 3.1 was loaded without folding the layer norms into the
weights, because there was no room for a second copy.
