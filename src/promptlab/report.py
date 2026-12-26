"""A one-page HTML report with a Pareto chart and a half-normal plot, without extra packages."""

from html import escape

import numpy as np

from .analysis import best_prompt, effects, half_normal

BLUE, ORANGE, GREY = "#257de0", "#e0601f", "#9a9a9a"


def pareto_svg(found, alpha=0.05, top=15) -> str:
    rows = found[:top]
    big = max(abs(e.effect) + 2 * e.se for e in rows) or 1
    left, width, h = 230, 640, 26
    s = ""
    for i, e in enumerate(rows):
        y, w = i * h + 6, abs(e.effect) / big * (width - left - 70)
        lo = max(0, abs(e.effect) - 2 * e.se) / big * (width - left - 70)
        hi = (abs(e.effect) + 2 * e.se) / big * (width - left - 70)
        color = GREY if e.p_holm >= alpha else BLUE if e.effect > 0 else ORANGE
        name = e.name if len(e.name) < 32 else e.name[:30] + "…"
        s += (
            f'<text x="{left - 8}" y="{y + 14}" text-anchor="end">{escape(name)}</text>'
            f'<rect x="{left}" y="{y}" width="{w:.1f}" height="18" rx="3" fill="{color}"/>'
            f'<line x1="{left + lo:.1f}" x2="{left + hi:.1f}" y1="{y + 9}" y2="{y + 9}" stroke="#191919"/>'
            f'<text x="{left + hi + 6:.1f}" y="{y + 14}">{100 * e.effect:+.1f}</text>'
        )
    return f'<svg viewBox="0 0 {width} {len(rows) * h + 10}" role="img" aria-label="Pareto chart">{s}</svg>'


def half_normal_svg(found, alpha=0.05) -> str:
    q, a = half_normal([e.effect for e in found])
    order = sorted(found, key=lambda e: abs(e.effect))
    W, H, m = 640, 300, 46
    fx = lambda v: m + v / (a[-1] * 1.25 or 1) * (W - m - 12)  # noqa: E731
    fy = lambda v: H - m - v / (q[-1] * 1.1) * (H - m - 12)  # noqa: E731
    s = f'<line x1="{m}" x2="{W - 12}" y1="{H - m}" y2="{H - m}" stroke="#191919"/>'
    for v, w, e in zip(q, a, order):
        clear = e.p_holm < alpha
        s += f'<circle cx="{fx(w):.1f}" cy="{fy(v):.1f}" r="4" fill="{BLUE if clear else GREY}"/>'
        if clear:
            s += f'<text x="{fx(w) + 8:.1f}" y="{fy(v) + 4:.1f}">{escape(e.name)}</text>'
    s += f'<text x="{W / 2}" y="{H - 14}" text-anchor="middle">size of the effect</text>'
    s += f'<text transform="translate(16 {H / 2}) rotate(-90)" text-anchor="middle">half-normal quantile</text>'
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Half-normal plot">{s}</svg>'


def html(spec, Y, alpha=0.05) -> str:
    d, found = spec.design, effects(spec.design, Y)
    best = best_prompt(d, Y)
    line = lambda e: (  # noqa: E731
        f"<tr><td>{escape(e.name)}</td><td>{100 * e.effect:+.1f}</td><td>{100 * e.se:.1f}</td>"
        f"<td>{e.p_holm:.3f}</td><td>{escape(', '.join(e.also)) or '–'}</td></tr>"
    )
    chosen = ", ".join(n for n, v in best.items() if v) or "nothing: keep the short prompt"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>{escape(spec.name)}</title><style>
body{{font:16px/1.5 system-ui,sans-serif;max-width:760px;margin:2em auto;padding:0 1em;color:#191919}}
svg{{width:100%;font-size:12px}}table{{border-collapse:collapse;font-size:14px}}
td,th{{text-align:right;padding:4px 12px 4px 0;border-bottom:1px solid #ddd}}
td:first-child,th:first-child,td:last-child,th:last-child{{text-align:left}}
</style></head><body><h1>{escape(spec.name)}</h1>
<p>{d.runs} prompt versions ({d.kind}{f", resolution {d.resolution}" if d.resolution else ""}),
{Y.shape[1]} items each, {Y.size} answers. Mean score {100 * np.mean(Y):.1f} %.</p>
<p><b>Switch on:</b> {escape(chosen)}. Check this version once more on new items.</p>
<h2>Effects in percentage points</h2>{pareto_svg(found, alpha)}
<p>Blue raises the score, orange lowers it, grey is not clear (Holm, {100 * alpha:.0f} %). Lines: ± 2 standard errors.</p>
<h2>Half-normal plot</h2>{half_normal_svg(found, alpha)}
<h2>All effects</h2><table><tr><th>Effect</th><th>Points</th><th>Error</th><th>p, adjusted</th>
<th>Cannot be told apart from</th></tr>{"".join(map(line, found))}</table></body></html>
"""
