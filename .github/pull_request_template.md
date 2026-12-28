**What changes, and why?**

**How do you know that it is right?** For an optimisation: a test against `naive=True` or the brute-force reference. For a claim about
speed or quality: the script and the numbers, also those where it does not help.

- [ ] `pytest -m "not slow"`, `ruff check .` and `ruff format .` pass
- [ ] A line in `CHANGELOG.md`, if users will notice the change
