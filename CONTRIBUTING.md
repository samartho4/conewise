# Contributing

Thank you for looking here. You do not need to write code to help:

- **Tell us about a number that looks wrong.** That is the most useful report there is. A short script and the names of the
  model and the prompts are enough. [Open an issue](https://github.com/samartho4/conewise/issues/new/choose)
- **Try your model:** `python benchmarks/exactness.py your/model` compares conewise with full runs. Post what it prints
  [here](https://github.com/samartho4/conewise/issues/2).
- **Test a circuit** from [the Hub](https://huggingface.co/models?other=conewise) on prompts of your own, and say where it breaks.
- **Show what you found**, or ask, in the [discussions](https://github.com/samartho4/conewise/discussions). No question is too small.

## Code

```bash
git clone https://github.com/samartho4/conewise && cd conewise
pip install -e '.[dev]'
pytest -m "not slow"   # about five minutes, no downloads
ruff check . && ruff format .
```

[Good first issues](https://github.com/samartho4/conewise/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) are small and
say where to start. For something larger, please open an issue first, so that nobody does work that does not fit.

Everything is in `src/conewise`, and every file starts with a paragraph on what it does:

| Files | What they do |
| --- | --- |
| `plan.py`, `engine.py`, `sweep.py` | find out what a change can reach, run only that, and return the numbers |
| `_layout.py` | finds the layers, heads and MLPs of a Hugging Face model |
| `edges.py`, `mixing.py` | effects of single connections |
| `match.py`, `circuits.py`, `mib.py` | the two circuit searches, and the benchmark |
| `share.py` | circuits as files and on the Hugging Face Hub |
| `mcp.py`, `sandbox.py`, `capsule.py` | what an agent uses |

What a change needs:

- **Exactness comes first.** Every optimisation needs a test that compares it with a complete forward pass (`naive=True`) or, for
  circuits, with the brute-force reference in `tests/test_edges.py`.
- **New architectures** usually need no code. Add a tiny config to `tests/models.py`; the whole engine suite then runs on it.
- **Claims about speed or quality** need a script in `benchmarks/`, repeated and interleaved measurements, and the cases where it
  does not help.
- **Work with an AI model is welcome**, since conewise was written with one. Read what you send, run it, and say what you did not
  check.

## A new version

For maintainers: write the number into `src/conewise/__init__.py` and `CITATION.cff`, and what changed into `CHANGELOG.md`. Then
publish a release on GitHub with the tag `v` and the number. PyPI gets it by itself.
