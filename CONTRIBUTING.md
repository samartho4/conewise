# Contributing

Bug reports with a small example are the most useful contribution. Pull requests are welcome.

- **Exactness comes first.** Every optimisation needs a test that compares it with a complete forward pass
  (`naive=True`) or, for circuits, with the brute-force reference in `tests/test_edges.py`.
- **New architectures** usually need no code. Add a tiny config to `tests/models.py`; the whole engine suite then
  runs on it.
- **Performance claims** need a reproducible script in `benchmarks/`, repeated and interleaved measurements, and
  the cases where it does not help.
- Run `pytest`, `ruff check .` and `ruff format .` before you send a change.
