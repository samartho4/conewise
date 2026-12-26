"""Heatmaps as plain HTML: no plotting library, works in notebooks, reports and chat windows."""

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
    out = [f'<div style="{box}">']
    if title:
        out.append(f'<div style="font-weight:600;margin:0 0 6px">{html.escape(title)}</div>')
    out.append('<table style="border-collapse:separate;border-spacing:1px"><thead><tr>')
    out.append(f'<th style="text-align:left;font-weight:500">{html.escape(row_name)} \\ {html.escape(column_name)}</th>')
    out += [f'<th style="font-weight:500;padding:0 3px;white-space:pre">{html.escape(str(c))}</th>' for c in columns]
    out.append("</tr></thead><tbody>")
    for name, line in zip(rows, values):
        out.append(f'<tr><th style="text-align:right;font-weight:500;padding-right:6px">{html.escape(str(name))}</th>')
        for c, v in zip(columns, line):
            bg, fg = _colour(v, limit)
            tip = html.escape(f"{row_name} {name}, {column_name} {c}: {v:+.4f}", quote=True)
            text = f"{v:+.2f}" if show else ""
            style = f"background:{bg};color:{fg};{cell}text-align:center;padding:2px 3px"
            out.append(f'<td title="{tip}" style="{style}">{text}</td>')
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)
