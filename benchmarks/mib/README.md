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

1,000 prompts for the names task (IOI), 50 for multiple choice. The columns with percentages are the faithfulness of the nine
circuits.

### CMD (lower is better)

<!-- CMD -->
<!-- /CMD -->

### CPR (higher is better)

<!-- CPR -->
<!-- /CPR -->

## Prompts that nobody has seen

The leaderboard uses a private split. For the names task, that split has names and objects that are not in the public data
([paper](https://arxiv.org/abs/2504.13151), section 2.1). So all circuits were also scored on prompts with names, objects and
nouns that occur in no public split and in none of our searches ([`unseen_prompts.py`](unseen_prompts.py)). The names task
has 1,000 such prompts, in the sentence patterns of the public test split. Multiple choice has 500.

CMD:

<!-- OVERVIEW-UNSEEN-CMD -->
<!-- /OVERVIEW-UNSEEN-CMD -->

CPR:

<!-- OVERVIEW-UNSEEN-CPR -->
<!-- /OVERVIEW-UNSEEN-CPR -->

We do not know how the other circuits were trained, and some may have been chosen with the public test split in mind, as the
benchmark allows. These tables show how well circuits carry over to new words, not who has the better method.

## How the numbers were made

- **Training prompts.** The sentence patterns of the public training and validation splits, filled with their names and objects
  and with new ones ([`wider_prompts.py`](wider_prompts.py)). Nothing that occurs in the public test split was used.
- **CMD circuits** come from `MatchSearch`. **CPR circuits** come from `CircuitSearch`, first on the public training split, then
  continued on the wider prompts. All settings are in [`entry.py`](entry.py). [How it works](../../docs/how-it-works.md)
  explains both.
- **Choosing.** Circuits and settings were chosen on held-out prompts, never on the test split.
- **Looks at the public test split.** Every circuit in the tables was scored once. Earlier versions had been scored before:
  one of each CPR set (8.84, 4.50 and 7.55), and two of the GPT-2 CMD set (0.037 and 0.023).
- **Everybody is scored with the same code.** Circuits of other submissions were downloaded on 26 December 2026 from the repositories
  that the leaderboard links to, and scored on the same prompts by [`score_submissions.py`](score_submissions.py).
- **That code is not the official evaluator, but agrees with it.** See below.
- **Hardware:** two CPU cores with 6 GB of memory. No GPU.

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
- **Three of twelve columns.** The leaderboard also has Gemma 2, Llama 3.1 and three more tasks. The searches support both
  models, but they need more memory than this machine has.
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

The files were loaded with `Graph.from_pt`, exactly as they are published, and scored in float32.
<!-- /OFFICIAL -->

The kernel also gives the scores that IterReLin published for its own circuits: 8.756 on GPT-2 and 7.515 on multiple choice. On
Qwen2.5-0.5B with the names task it gives 4.416, where 4.410 was published. That column was scored with bfloat16 matrix products
to save time, for all methods alike.

For Gemma 2, the two were compared on a small model with random weights. They agree to about 0.0000001.

The official evaluator was run with one change that does not affect its results: a product that TransformerLens computes in a
slow way was replaced by the same product as an einsum.
