# Security

## Report a problem

Please do not open a public issue. Use [Report a vulnerability](https://github.com/samartho4/conewise/security/advisories/new)
instead: only you and the maintainer can read it. Fixes go into the newest version.

These are problems that we want to hear about:

- Code in the sandbox (`conewise box`, or `run_python` of the MCP server) reaches the network, writes outside its folder, or
  goes on after its run has ended.
- Opening a circuit (`Circuit.load`), or looking into a capsule (`conewise show`), runs code from it.

## What to expect

- **The sandbox is made for the mistakes of an agent**, and not for an attacker with an exploit for the Linux kernel. Code in it can
  read every file that you can read. Put code that you do not trust into a virtual machine as well.
- **Not every machine offers every protection.** `conewise doctor` says what works on yours. Without the basic ones, conewise does not
  run the code, unless you ask for it with `--no-strict`.
- **Running a capsule runs its code with your rights.** If you do not know the author, look inside first: `conewise show --code file.cone`.
- **`trust_remote_code=True` runs code from the page of a model.** conewise never sets it by itself.

[Working with an agent](docs/agents.md#the-sandbox) has the whole list.
