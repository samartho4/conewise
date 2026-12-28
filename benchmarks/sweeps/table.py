"""Print the results of ``run.py`` as Markdown: ``python benchmarks/sweeps/table.py results.json``."""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def markdown(header: list, rows: list, align: str = "---:") -> list:
    rule = ["---", *[align] * (len(header) - 1)]
    return ["| " + " | ".join(map(str, row)) + " |" for row in (header, rule, *rows)] + [""]


def seconds(s: float) -> str:
    return f"{s:.0f}" if s >= 100 else f"{s:.1f}" if s >= 10 else f"{s:.2f}" if s >= 1 else f"{s:.3f}"


def time_cell(result: dict | None) -> str:
    if not result or "seconds" not in result:
        return "failed"
    s = result["seconds"]
    text = f"{seconds(s['median'])} ({seconds(s['min'])} to {seconds(s['max'])})"
    return f"~{text} [{result['cells_run'] / result['cells']:.0%}]" if result["extrapolated"] else text


def speedup_cell(other: dict | None, ours: dict | None) -> str:
    """Ratio of the times within each round, so that a slow spell of the machine hits both sides."""
    if not (other and ours and "seconds" in other and "seconds" in ours):
        return "n/a"
    own = {x["round"]: x["sweep_s"] for x in ours["rounds"] if not x["warm_up"]}
    ratios = [x["sweep_s"] / own[x["round"]] for x in other["rounds"] if x["round"] in own]
    mark = "~" if other["extrapolated"] or ours["extrapolated"] else ""
    return f"{mark}{statistics.median(ratios):.1f}x ({min(ratios):.1f} to {max(ratios):.1f})"


def agreement_cell(result: dict | None) -> str:
    if not result or "agreement" not in result:
        return "n/a"
    a = result["agreement"]
    return f"{a['max_abs_difference']:.0e}{'' if a['ok'] else ' **disagrees**'} ({a['cells_compared']} cells)"


def model_section(model: str, report: dict) -> list:
    found = {(r["contender"], r["workload"]): r for r in report["results"] if r["model"] == model}
    about = report["contenders"][model]
    names = list(about)
    grids = {r["workload"]: " x ".join(map(str, r["grid"])) for r in found.values()}
    header = ["", *(f"{w} ({grid})" for w, grid in grids.items())]

    def grid_table(cell, contenders):
        return markdown(header, [[f"`{n}`", *(cell(n, w) for w in grids)] for n in contenders])

    out = [f"## {model}, {report['inputs'][model]['token_length']} tokens per prompt", ""]
    out += ["Seconds per sweep: median (min to max) over the rounds. `~` marks an extrapolated time: only the share of the"]
    out += ["grid given in brackets was run.", ""]
    out += grid_table(lambda n, w: time_cell(found.get((n, w))), names)
    if "conewise" in names:
        out += [
            "How many times faster conewise is, compared within each round: median (min to max). Below 1x it is slower.",
            "",
        ]
        others = [n for n in names if n != "conewise"]
        out += grid_table(lambda n, w: speedup_cell(found.get((n, w)), found.get(("conewise", w))), others)
    out += ["Largest absolute difference from `hf-hooks` in the logit difference, over the cells that both ran:", ""]
    out += grid_table(lambda n, w: agreement_cell(found.get((n, w))), [n for n in names if n != "hf-hooks"])

    plans = [(w, found["conewise", w]["plan"]) for w in grids if "plan" in found.get(("conewise", w), {})]
    if plans:
        out += ["What conewise leaves out on these prompts (counted, not timed). The other contenders compute all of it:", ""]
        rows = [
            [w, f"{(p['no_op'] + p['dead']) / (p['n_cells'] * p['n_examples']):.0%}", f"{p['work'] / p['naive_work']:.1%}"]
            for w, p in plans
        ]
        out += markdown(
            ["", "patches that cannot change the metric", "layers x positions computed, of one full pass per cell"], rows
        )

    rows = []
    for n in names:
        packages = ", ".join(f"{k} {v}" for k, v in about[n].get("versions", {}).items() if k != "python")
        memory = [r["memory_mb"] for (k, _), r in found.items() if k == n and "memory_mb" in r]
        peak = f"{max(m['sweep_extra'] for m in memory):.0f} MB" if memory else "n/a"
        rows.append([f"`{n}`", packages, f"{about[n].get('setup_s', 0):.1f} s", peak])
    out += [
        "Versions, time to wrap the loaded model (once per model, not part of the sweep times above; for conewise this includes"
    ]
    out += ["`m.verify()`), and the most memory a sweep needed on top of the loaded model:", ""]
    out += markdown(["", "versions", "set-up", "memory"], rows, align="---")

    tried = [(n, v, min(t)) for n in names for v, t in about[n].get("tuning", {}).get("tried_s_per_cell", {}).items()]
    if tried:
        out += ["Variants that were tried, in short runs on the first sweep. The fastest one of each contender was used:", ""]
        kept = {n: about[n]["tuning"]["variant"] for n, _, _ in tried}
        rows = [[f"`{n}`", v, f"{1e3 * t:.0f}" if t > 0.02 else f"{1e3 * t:.2f}", "yes" if kept[n] == v else ""]
                for n, v, t in tried]  # fmt: skip
        out += markdown(["", "variant", "ms per cell", "used"], rows, align="---")

    problems = [f"`{n}`: {about[n]['failed'].splitlines()[-1]}" for n in names if "failed" in about[n]]
    problems += [f"`{n}`, {w}: {r['failed'].splitlines()[-1]}" for (n, w), r in found.items() if "failed" in r]
    faults = sum(x["major_faults"] for r in found.values() for x in r["rounds"] if not x["warm_up"])
    if faults > 100:
        problems.append(
            f"{faults} page faults were served from disk during timed runs: the machine was short of memory, distrust the times"
        )
    return out + (["Problems:", "", *(f"* {p}" for p in problems), ""] if problems else [])


def render(report: dict) -> str:
    m, s = report["machine"], report["settings"]
    out = []
    if s["smoke"] or s["max_rows"] is not None:
        out += ["**Test run on a small part of every grid.** It shows that the harness works; the timings mean nothing.", ""]
    gpu = next((c["gpu"] for about in report["contenders"].values() for c in about.values() if c.get("gpu")), None)
    where = gpu or f"{m['cpu']}, {m['threads']} of {m['cores']} cores"
    out += [f"{where}, {s.get('dtype', 'float32')}."]
    out += [f"{s['prompts']} prompts per sweep, {s['rounds']} timed round{'s' if s['rounds'] > 1 else ''} after a warm-up.", ""]
    for model in report["contenders"]:
        out += model_section(model, report)
    return "\n".join(out)


if __name__ == "__main__":
    print(render(json.loads(Path(sys.argv[1]).read_text())))
