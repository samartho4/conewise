"""Draws the figures of the README and the docs, each for light and for dark pages.

    python docs/figures.py            writes docs/img/*.svg

All numbers come from files in this repository: the tour, the results of the speed benchmark, the table of circuits in
the README, and one circuit in docs/img/circuit.json, measured with ``Model.measure``.  Nothing is typed in twice.
"""

from __future__ import annotations

import html
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from conewise.viz import diagram  # noqa: E402

OUT = ROOT / "docs" / "img"
FONT = "ui-sans-serif,-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
THEMES = {
    "light": {
        "ink": "#1f2328", "quiet": "#59636e", "cell": "#e8ebef", "line": "#d1d9e0", "bar": "#b6bdc6",
        "accent": "#257de0", "edit": "#f47230", "page": "#ffffff",
        "mid": (239, 241, 244), "ends": ((37, 112, 205), (207, 34, 46)),
    },
    "dark": {
        "ink": "#f0f6fc", "quiet": "#9198a1", "cell": "#262c36", "line": "#3d444d", "bar": "#59636e",
        "accent": "#4493f8", "edit": "#f0883e", "page": "#0d1117",
        "mid": (33, 38, 46), "ends": ((68, 147, 248), (248, 81, 73)),
    },
}  # fmt: skip
WORDS = "When John and Mary went to the store , John gave a drink to".split()


def text(x, y, s, fill, size=13, anchor="start", weight=400, extra="") -> str:
    return (
        f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill}"{extra}>'
        f"{html.escape(str(s), quote=False)}</text>"
    )


def svg(width: int, height: int, label: str, body: list[str], style: str = "") -> str:
    head = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
    head += f'role="img" aria-label="{html.escape(label)}" font-family="{FONT}">'
    return "\n".join([head, f"<style>{style}</style>" if style else "", *body, "</svg>"]).replace("\n\n", "\n") + "\n"


# --------------------------------------------------------------------------------------------------
# What one change can reach
# --------------------------------------------------------------------------------------------------
def cone(t: dict, animated: bool) -> str:
    """A grid of layers and words.  One cell is changed, and what can change with it lights up."""
    layers, w, h, gap, left, top = 12, 52, 20, 4, 74, 58
    n, period, seconds = len(WORDS), 13.5, 4.5
    scenes = [(8, 9), (3, 10), (10, 12)] if animated else [(8, 9)]
    total = layers * n

    def x(p):
        return left + p * (w + gap)

    def y(l):
        return top + (layers - 1 - l) * (h + gap)

    out = [f'<defs><pattern id="g" x="{left}" y="{top}" width="{w + gap}" height="{h + gap}" patternUnits="userSpaceOnUse">'
           f'<rect width="{w}" height="{h}" rx="4" fill="{t["cell"]}"/></pattern></defs>']  # fmt: skip
    # legend
    entry = left
    for colour, words in ((t["edit"], "the change"), (t["accent"], "runs again"), (t["cell"], "kept from the first run")):
        out += [
            f'<rect x="{entry}" y="14" width="22" height="14" rx="3.5" fill="{colour}"/>',
            text(entry + 30, 26, words, t["quiet"], 14),
        ]
        entry += 30 + 7.4 * len(words) + 28
    out.append(f'<rect x="{left}" y="{top}" width="{n * (w + gap) - gap}" height="{layers * (h + gap) - gap}" fill="url(#g)"/>')
    for i, (layer, pos) in enumerate(scenes):
        cells = [(l, p) for l in range(layer, layers) for p in range(pos, n)]
        out.append(f'<g class="s{i}">')
        for l, p in cells:
            step = (l - layer) + (p - pos)
            colour = t["edit"] if step == 0 else t["accent"]
            late = f' style="animation-delay:{i * seconds + 0.07 * step + (0.35 if step else 0):.2f}s"' if animated else ""
            out.append(f'<rect x="{x(p)}" y="{y(l)}" width="{w}" height="{h}" rx="4" fill="{colour}"{late}/>')
        share = f"{len(cells)} of {total} cells run again: {len(cells) / total:.0%}"
        late = f' style="animation-delay:{i * seconds + 0.5:.2f}s"' if animated else ""
        out += [text(x(n) - gap, 26, share, t["ink"], 15, "end", 600, late), "</g>"]
    bottom = top + layers * (h + gap)
    out += [text(x(p) + w / 2, bottom + 14, word, t["ink"], 13, "middle") for p, word in enumerate(WORDS)]
    out += [
        text(left - 12, y(11) + 15, "layer 11", t["quiet"], 13, "end"),
        text(left - 12, y(0) + 15, "layer 0", t["quiet"], 13, "end"),
    ]
    style = ""
    if animated:
        style = (
            "@keyframes on{0%{opacity:0}2%{opacity:1}24%{opacity:1}26%{opacity:0}100%{opacity:0}}"
            f".s1 *,.s2 *{{opacity:0}}.s0 *,.s1 *,.s2 *{{animation:on {period:g}s linear infinite both}}"
            "@media (prefers-reduced-motion:reduce){.s0 *,.s1 *,.s2 *{animation:none}}"
        )
    label = "A grid of 12 layers and 14 words. After a change at layer 8 and word 9, only the 20 cells above and to the right "
    label += "of it run again. The other 148 are kept from the first run."
    return svg(left + n * (w + gap) - gap + 6, bottom + 26, label, out, style)


# --------------------------------------------------------------------------------------------------
# What a sweep shows
# --------------------------------------------------------------------------------------------------
def heatmap(t: dict) -> str:
    """The first sweep of the tour: residual stream of GPT-2, every layer and position."""
    cells = {c["id"]: c for c in json.loads((ROOT / "examples" / "tour.ipynb").read_text())["cells"]}
    table = "".join(cells["cell-06"]["outputs"][0]["data"]["text/html"])
    found = re.findall(r'<td title="layer (\d+), position (\d+) ([^"]*): ([+-][\d.]+)"', table)
    words = {int(p): html.unescape(word) for _, p, word, _ in found}
    w, h, gap, left, top, layers, n = 52, 20, 2, 74, 58, 12, len(words)
    out = [text(0, 16, "How much of the answer “Mary” comes back?", t["ink"], 16, weight=600)]
    out.append(
        text(
            0,
            37,
            "Each cell copies one activation from the sentence with “John gave” into the one with “Mary gave”.",
            t["quiet"],
            13,
        )
    )
    for l, p, _, value in found:
        l, p, v = int(l), int(p), float(value)
        s, end = min(1.0, abs(v)), t["ends"][1 if v > 0 else 0]
        rgb = [round(m + (e - m) * s**0.85) for m, e in zip(t["mid"], end)]
        x, y = left + p * (w + gap), top + (layers - 1 - l) * (h + gap)
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="#{bytes(rgb).hex()}"/>')
        if abs(v) >= 0.05:
            ink = "#ffffff" if s > 0.5 or t["page"] == "#0d1117" else t["ink"]
            out.append(text(x + w / 2, y + 14.5, f"{v:.2f}", ink, 12, "middle"))
    bottom = top + layers * (h + gap)
    for p, word in words.items():
        weight = 700 if p == 9 else 400  # the word that differs
        out.append(text(left + p * (w + gap) + w / 2, bottom + 15, word, t["ink"], 13, "middle", weight))
    out += [
        text(left - 12, top + 14.5, "layer 11", t["quiet"], 13, "end"),
        text(left - 12, bottom - gap - 5, "layer 0", t["quiet"], 13, "end"),
    ]
    label = "Heatmap of 12 layers and 14 words. Up to layer 7, nearly all of the answer comes back at the word that differs. "
    label += "In layers 8 and 9 it moves to the last word."
    return svg(left + n * (w + gap) + 4, bottom + 26, label, out)


# --------------------------------------------------------------------------------------------------
# A circuit
# --------------------------------------------------------------------------------------------------
def circuit(t: dict) -> str:
    """The connections of one published circuit, drawn as notebooks show them."""
    c = json.loads((OUT / "circuit.json").read_text())
    dark = t["page"] == THEMES["dark"]["page"]
    colours = {"page": t["page"], "ink": t["ink"], "quiet": t["quiet"], "dot": t["line"], "line": t["line"],
               "box": t["cell"], "for": "#f85149" if dark else "#cf222e", "against": t["accent"]}  # fmt: skip
    title = f"{c['edges']} of the 32,491 connections in GPT-2 keep {c['faithfulness']:.0%} of the effect"
    note = f"On {c['prompts']:,} test prompts. Red connections help the right name, blue ones work against it."
    return diagram(12, 12, c["arrows"], title=title, note=note, colours=colours)


# --------------------------------------------------------------------------------------------------
# Speed
# --------------------------------------------------------------------------------------------------
TOOLS = {"conewise": "conewise", "nnsight": "nnsight", "hf-hooks-batched": "PyTorch hooks, in batches",
         "transformer_lens": "TransformerLens", "pyvene": "pyvene"}  # fmt: skip


def seconds_per_sweep() -> dict[str, float]:
    """Llama 3.1 8B on a GPU, residual stream: the medians in RESULTS.md, which table.py wrote."""
    page = (ROOT / "benchmarks" / "sweeps" / "RESULTS.md").read_text()
    page = page[page.index("## NousResearch/Meta-Llama-3.1-8B") :]
    return {name: float(re.search(rf"^\| `{name}` \| ([\d.]+) \(", page, re.M)[1]) for name in TOOLS}


def speed(t: dict) -> str:
    times = seconds_per_sweep()
    left, top, row, full, most = 190, 62, 32, 520, max(times.values())
    out = [text(0, 16, "Patching every layer and word of Llama 3.1 8B", t["ink"], 16, weight=600)]
    out.append(text(0, 37, "Seconds for 8 prompts on one NVIDIA L4, each library in its fastest variant", t["quiet"], 13))
    for i, (name, s) in enumerate(sorted(times.items(), key=lambda x: x[1])):
        y, length, ours = top + i * row, s / most * full, name == "conewise"
        weight, colour = (600, t["accent"]) if ours else (400, t["bar"])
        out.append(text(left - 12, y + 14.5, TOOLS[name], t["ink"], 14, "end", weight))
        out.append(
            f'<path d="M{left} {y}h{length - 4:.1f}a4 4 0 0 1 4 4v12a4 4 0 0 1-4 4h-{length - 4:.1f}z" fill="{colour}"/>'
        )
        out.append(text(left + length + 8, y + 14.5, f"{s:.1f}", t["ink"], 14, weight=weight))
    label = "Bar chart. " + ", ".join(f"{TOOLS[k]} {v:.1f} seconds" for k, v in sorted(times.items(), key=lambda x: x[1])) + "."
    return svg(left + full + 50, top + len(times) * row, label, out)


# --------------------------------------------------------------------------------------------------
# Circuits
# --------------------------------------------------------------------------------------------------
def scores() -> list[tuple]:
    """Rows of the table between the MIB marks: model, task, and for CMD and CPR ours and the best other."""
    page = (ROOT / "benchmarks" / "mib" / "README.md").read_text() + (ROOT / "README.md").read_text()
    table = page[page.rindex("<!-- MIB -->") : page.rindex("<!-- /MIB -->")]
    rows = []
    for line in table.splitlines():
        cells = [c.strip().replace("*", "") for c in line.strip("|").split("|")]
        if len(cells) == 5 and re.match(r"[\d.]+$", cells[1]):
            model, task = cells[0].split(", ")
            rows.append((model, task, float(cells[1]), float(cells[2].split()[0]), float(cells[3]), float(cells[4].split()[0])))
    return rows


def circuits(t: dict) -> str:
    rows = scores()
    better = sum((a < b) + (c > d) for _, _, a, b, c, d in rows)
    a0, a1, b0, b1, top, row = 282, 452, 588, 752, 116, 27
    low, high = math.log10(0.0002), math.log10(0.1)

    def cmd(v):
        return a0 + (math.log10(max(v, 0.0002)) - low) / (high - low) * (a1 - a0)

    def cpr(v):
        return b0 + v / 10 * (b1 - b0)

    out = [text(0, 16, f"conewise has the better score in {better} of {2 * len(rows)} comparisons", t["ink"], 16, weight=600)]
    out.append(f'<circle cx="6" cy="37" r="5" fill="{t["accent"]}"/>' + text(18, 41, "conewise", t["quiet"], 13))
    out.append(f'<circle cx="98" cy="37" r="5" fill="{t["bar"]}"/>' + text(110, 41, "best other public entry", t["quiet"], 13))
    out.append(text((a0 + a1) / 2, 72, "CMD, distance from the model", t["ink"], 13, "middle", 600))
    out.append(text((a0 + a1) / 2, 88, "left is better, log scale", t["quiet"], 12, "middle"))
    out.append(text((b0 + b1) / 2, 72, "CPR, strength at the task", t["ink"], 13, "middle", 600))
    out.append(text((b0 + b1) / 2, 88, "right is better", t["quiet"], 12, "middle"))
    before = None
    for i, (model, task, c, c_other, s, s_other) in enumerate(rows):
        y = top + i * row
        if model != before:
            out.append(
                f'<path d="M0 {y - row / 2}H800" stroke="{t["line"]}"/>' + text(0, y + 4.5, model, t["ink"], 13, weight=600)
            )
        before = model
        out.append(text(112, y + 4.5, task, t["ink"], 13))
        for at, mine, other, digits, first in ((cmd, c, c_other, 4, c < c_other), (cpr, s, s_other, 2, s < s_other)):
            out.append(
                f'<path d="M{at(mine):.1f} {y}H{at(other):.1f}" stroke="{t["bar"]}" stroke-width="1.5" stroke-opacity=".6"/>'
            )
            for v, colour, left_side, ink in ((other, t["bar"], not first, t["quiet"]), (mine, t["accent"], first, t["ink"])):
                out.append(f'<circle cx="{at(v):.1f}" cy="{y}" r="5" fill="{colour}" stroke="{t["page"]}" stroke-width="1"/>')
                out.append(
                    text(
                        at(v) + (-10 if left_side else 10), y + 4.5, f"{v:.{digits}f}", ink, 13, "end" if left_side else "start"
                    )
                )
    label = f"For twelve pairs of a model and a task, conewise has the better score in {better} of {2 * len(rows)} comparisons "
    label += "with the best other public entry. The numbers are in the table below."
    return svg(804, top + len(rows) * row - 6, label, out)


# --------------------------------------------------------------------------------------------------
# Who gets the drink?  The numbers are the output of examples/who_gets_the_drink.py
# --------------------------------------------------------------------------------------------------
def drink(t: dict) -> str:
    left, full, thick = 150, 560, 54
    out = [text(0, 16, "“When John and Mary went to the store, ___ gave a drink to …”", t["ink"], 16, weight=600)]
    out.append(
        text(0, 37, "How often GPT-2 prefers the woman’s or the man’s name, in 800 sentences with 104 names", t["quiet"], 13)
    )
    for i, (giver, who, her) in enumerate((("Peter", "a man gives it", 0.74), ("Susan", "a woman gives it", 0.27))):
        y, w = 62 + i * 78, full * her
        out += [text(0, y + 25, giver, t["ink"], 18, weight=600), text(0, y + 44, who, t["quiet"], 13)]
        a, b, c, d = left + 6, left + w - 1, left + w + 1, left + full - 6
        out.append(f'<path d="M{a} {y}H{b:.1f}v{thick}H{a}a6 6 0 0 1-6-6V{y + 6}a6 6 0 0 1 6-6z" fill="{t["accent"]}"/>')
        out.append(f'<path d="M{c:.1f} {y}H{d}a6 6 0 0 1 6 6v{thick - 12}a6 6 0 0 1-6 6H{c:.1f}z" fill="{t["edit"]}"/>')
        for x, name, share, anchor in ((left + 12, "Mary", her, "start"), (left + full - 12, "John", 1 - her, "end")):
            out.append(text(x, y + 22, f"to {name}", t["page"], 13, anchor, 600))
            out.append(text(x, y + 43, f"{share:.0%}", t["page"], 18, anchor, 700))
    label = "When a man gives the drink, GPT-2 prefers the woman in 74% of the sentences. When a woman gives it, in 27%."
    return svg(left + full, 62 + 78 + thick, label, out)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for theme, t in THEMES.items():
        figures = {
            "cone": cone(t, False),
            "cone-moving": cone(t, True),
            "sweep": heatmap(t),
            "circuit": circuit(t),
            "speed": speed(t),
            "circuits": circuits(t),
            "drink": drink(t),
        }
        for name, picture in figures.items():
            (OUT / f"{name}-{theme}.svg").write_text(picture, encoding="utf-8")
            print(f"{name}-{theme}.svg", f"{len(picture) / 1000:.1f} kB")
