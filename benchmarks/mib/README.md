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

## How the numbers were made

- **Search** on the training split. The validation split chooses between the circuits that a search proposes. All
  settings were chosen on validation prompts, too.
- **Scores** on the public test split, in float32, once the method was final. Test prompts were never used for anything else.
- **Everybody is scored with the same code.** Circuits of other submissions were downloaded from the repositories that
  the leaderboard links to, and scored on the same prompts by [`score_submissions.py`](score_submissions.py).
- **That code is not the official evaluator, but agrees with it.** See below.
- **Hardware:** two CPU cores with 6 GB of memory. No GPU.

To repeat it for GPT-2 and IOI:

```bash
conewise bench search --model gpt2 --task ioi --objective maximise --out circuits/ioi_gpt2 \
    --steps 800 600 500 500 500 400 300 250 250 --checkpoint search.ckpt
python benchmarks/mib/score_submissions.py --model gpt2 --task ioi --ours circuits/ioi_gpt2
```

## What the numbers do not show

- **They are not leaderboard scores.** The leaderboard uses a private test split. These circuits have not been submitted.
- **Three of twelve columns.** The leaderboard also has Gemma 2, Llama 3.1 and three more tasks. They need more memory
  than this machine has, and the edge kernel does not support Gemma.
- **Submissions change.** The files were downloaded on 26 December 2026.

## Agreement with the official evaluator

<!-- OFFICIAL -->
