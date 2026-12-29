"""Heatmaps as plain HTML and circuits as SVG: no plotting library, works in notebooks, reports and chat windows."""

from __future__ import annotations

import html
import math
from typing import Optional, Sequence

# A blue - neutral - red scale that stays readable for the common forms of colour blindness.
_NEG, _MID, _POS = (33, 102, 172), (247, 247, 247), (178, 24, 43)


def _colour(x: float, limit: float) -> tuple[str, str]:
    """Background and text colour for a value on a scale from ``-limit`` to ``limit``."""
    if not math.isfinite(x):
        return "#dddddd", "#111111"
    t = max(-1.0, min(1.0, x / limit)) if limit else 0.0
    end = _POS if t > 0 else _NEG
    rgb = [round(m + (e - m) * abs(t) ** 0.8) for m, e in zip(_MID, end)]
    luminance = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255
    return "#{:02x}{:02x}{:02x}".format(*rgb), "#111111" if luminance > 0.55 else "#ffffff"


def heatmap(values: Sequence[Sequence[float]], rows: Sequence, columns: Sequence, *, row_name: str = "", column_name: str = "",
            title: str = "", limit: Optional[float] = None) -> str:  # fmt: skip
    """A table coloured by value.  Every cell carries its exact value, visible or on hover."""
    flat = [abs(v) for r in values for v in r if math.isfinite(v)]
    limit = limit or (max(flat) if flat else 1.0) or 1.0
    show = len(columns) <= 24
    cell = "min-width:2.6em;" if show else "min-width:0.9em;"
    box = "font:12px/1.35 system-ui,sans-serif;overflow-x:auto;color:#111;background:#fff;padding:8px;border-radius:6px"
    head = (
        "color:#111;background:#fff;border:0;font-weight:500;"  # said again for each, because notebooks have their own styles
    )
    out = [f'<div style="{box}">']
    if title:
        out.append(f'<div style="font-weight:600;margin:0 0 6px">{html.escape(title)}</div>')
    out.append('<table style="border-collapse:separate;border-spacing:1px;border:0;font:inherit"><thead><tr>')
    out.append(f'<th style="{head}text-align:left">{html.escape(row_name)} \\ {html.escape(column_name)}</th>')
    out += [f'<th style="{head}text-align:center;padding:0 3px;white-space:pre">{html.escape(str(c))}</th>' for c in columns]
    out.append("</tr></thead><tbody>")
    for name, line in zip(rows, values):
        out.append(f'<tr><th style="{head}text-align:right;padding:2px 6px 2px 3px">{html.escape(str(name))}</th>')
        for c, v in zip(columns, line):
            bg, fg = _colour(v, limit)
            tip = html.escape(f"{row_name} {name}, {column_name} {c}: {v:+.4f}", quote=True)
            text = f"{v:+.2f}" if show else ""
            style = f"background:{bg};color:{fg};{cell}border:0;text-align:center;padding:2px 3px"
            out.append(f'<td title="{tip}" style="{style}">{text}</td>')
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


LIGHT = {"page": "#ffffff", "ink": "#111111", "quiet": "#66707a", "box": "#eef1f4", "line": "#c9d0d8", "dot": "#d5dbe1",
         "for": "#b2182b", "against": "#2166ac", "plain": "#7d8894"}  # fmt: skip


def diagram(n_layers: int, n_heads: int, edges: Sequence[tuple[str, str, Optional[float]]], *, title: str = "", note: str = "",
            colours: Optional[dict] = None, fluid: bool = False) -> str:  # fmt: skip
    """A circuit as a picture: the input at the bottom, one row per layer, the logits on top.

    ``edges`` are ``(source, target, effect)`` with names like ``input``, ``a9.h6``, ``m9`` and ``logits``.  Lines are
    wider for larger effects, and an effect of ``None`` is not known.  With ``fluid``, the picture is as wide as the page
    allows, which notebooks need: some of them would cut it off.
    """
    c = {**LIGHT, **(colours or {})}
    left, top = 62, 34 + 18 * bool(title) + 18 * bool(note)
    column = max(22.0, min(64.0, 800 / (n_heads + 1.5)))
    row = 46 if n_layers <= 16 else 32
    width, height = left + column * (n_heads + 1.5) + 10, top + row * (n_layers + 1) + 24
    box, long = min(column - 6, 42), column >= 40

    def place(name: str) -> tuple[float, float]:
        if name in ("input", "logits"):
            return left + column * (n_heads + 1.5) / 2, top + (row * (n_layers + 1) if name == "input" else 0)
        layer, _, head = name[1:].partition(".h")
        x = left + column * (int(head) + 0.5 if head else n_heads + 1)
        return x, top + row * (n_layers - int(layer))

    def text(x, y, words, colour, size=12, anchor="middle", weight=400) -> str:
        style = f'font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{colour}"'
        return f'<text x="{x:.1f}" y="{y:.1f}" {style}>{html.escape(words, quote=False)}</text>'

    size = f'width="100%" style="max-width:{width:.0f}px"' if fluid else f'width="{width:.0f}" height="{height:.0f}"'
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" {size} role="img" '
           f'aria-label="{html.escape(title or "circuit", quote=True)}" font-family="system-ui,sans-serif">',
           f'<rect width="100%" height="100%" rx="6" fill="{c["page"]}"/>']  # fmt: skip
    if title:
        out.append(text(12, 22, title, c["ink"], 13, "start", 600))
    if note:
        out.append(text(12, 22 + 18 * bool(title), note, c["quiet"], 12, "start"))
    every = 1 if n_layers <= 16 else 4
    for l in range(n_layers):
        y = top + row * (n_layers - l)
        if l % every == 0 or l == n_layers - 1:
            out.append(text(left - 10, y + 4, f"layer {l}", c["quiet"], 11, "end"))
        out += [f'<circle cx="{left + column * (h + 0.5):.1f}" cy="{y}" r="1.6" fill="{c["dot"]}"/>' for h in range(n_heads)]
        out.append(f'<circle cx="{left + column * (n_heads + 1):.1f}" cy="{y}" r="1.6" fill="{c["dot"]}"/>')
    known = [abs(v) for *_, v in edges if v is not None]
    most = max(known, default=0.0) or 1.0
    for source, target, v in sorted(edges, key=lambda e: abs(e[2] or 0.0)):  # the strongest on top
        (x0, y0), (x1, y1) = place(source), place(target)
        y0, y1 = y0 - 9, y1 + 9
        bend = max(18.0, 0.45 * (y0 - y1))  # from a head to the MLP of its layer, the line makes a small arc
        share = 0.25 if v is None else math.sqrt(abs(v) / most)
        colour = c["plain"] if v is None else c["for"] if v > 0 else c["against"]
        tip = f"{source} to {target}" + ("" if v is None else f": {v:+.3f}")
        curve = f"M{x0:.1f} {y0:.1f}C{x0:.1f} {y0 - bend:.1f} {x1:.1f} {y1 + bend:.1f} {x1:.1f} {y1:.1f}"
        look = f'stroke="{colour}" stroke-width="{0.6 + 3.4 * share:.2f}" stroke-opacity="{0.18 + 0.62 * share:.2f}"'
        out.append(f'<path d="{curve}" fill="none" {look}><title>{tip}</title></path>')
    for name in sorted({n for a, b, _ in edges for n in (a, b)}):
        x, y = place(name)
        words = name if name in ("input", "logits") else "MLP" if name[0] == "m" else name[1:].replace("h", "")
        if name[0] == "a" and not long:
            words = words.partition(".")[2]
        w = 56 if name in ("input", "logits") else max(box, 28 if words == "MLP" else 0)
        out.append(f'<rect x="{x - w / 2:.1f}" y="{y - 9:.1f}" width="{w:.1f}" height="18" rx="5" fill="{c["box"]}" '
                   f'stroke="{c["line"]}"/>')  # fmt: skip
        out.append(text(x, y + 4, words, c["ink"], 11))
    return "\n".join([*out, "</svg>"])
