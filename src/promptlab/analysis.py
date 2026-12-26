"""Effects of the levers, with errors that respect that all prompts saw the same items."""

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .designs import Design, aliases, model_matrix


@dataclass(frozen=True)
class Effect:
    name: str
    levers: tuple[int, ...]
    effect: float  # change of the score from 'off' to 'on'
    se: float
    p: float
    p_holm: float
    also: tuple[str, ...]  # effects that cannot be told apart from this one


def effects(d: Design, Y, order: int = 2) -> list[Effect]:
    """Estimate all effects up to `order`, strongest first. Aliased effects share one line.

    Y has one row per prompt and one column per item. The effect is computed for every item
    separately; its spread over the items gives the standard error.
    """
    Y = np.atleast_2d(np.asarray(Y, float))
    if Y.shape[0] != d.runs:
        raise ValueError(f"{d.runs} rows of scores are needed")
    n = Y.shape[1]
    X, terms = model_matrix(d, order)
    mixed = aliases(d, order)
    per_item = 2 * X.T @ Y / d.runs
    mean = per_item.mean(1)
    label = [" x ".join(d.names[i] for i in t) for t in terms]
    if n > 1:
        se = per_item.std(1, ddof=1) / np.sqrt(n)
        t = np.divide(mean, se, out=np.full(len(mean), np.inf), where=se > 0)
        t = np.where((se == 0) & (mean == 0), 0, t)
        p = 2 * stats.t.sf(np.abs(t), n - 1)
    else:  # one number per prompt: Lenth's method, over the columns that are not repeated
        seen, own = [], []
        for i in range(len(mean)):
            if not any(abs(abs(X[:, i] @ X[:, j]) - d.runs) < 1e-9 for j in seen):
                seen.append(i)
                own.append(mean[i])
        se = np.full(len(mean), lenth(own))
        df = max(1, len(own) / 3)
        p = 2 * stats.t.sf(np.abs(mean) / np.maximum(se, 1e-300), df)
    done, keep = set(), []
    for i, name in enumerate(label):
        if name in done:
            continue
        same = [b for b, r in mixed[name] if abs(abs(r) - 1) < 1e-9]
        done |= {name, *same}
        keep.append((i, name, tuple(same)))
    raw = p[[i for i, *_ in keep]]
    rank = np.argsort(raw)
    holm = np.empty(len(raw))
    holm[rank] = np.minimum(1, np.maximum.accumulate(raw[rank] * (len(raw) - np.arange(len(raw)))))
    out = [
        Effect(name, terms[i], float(mean[i]), float(se[i]), float(p[i]), float(h), same)
        for (i, name, same), h in zip(keep, holm)
    ]
    return sorted(out, key=lambda e: -abs(e.effect))


def lenth(x) -> float:
    """Lenth's pseudo standard error: works without replicates if most effects are small."""
    a = np.abs(np.asarray(x, float))
    s0 = 1.5 * np.median(a)
    small = a[a < 2.5 * s0]
    return float(1.5 * np.median(small)) if small.size else float(s0)


def half_normal(x) -> tuple[np.ndarray, np.ndarray]:
    """Quantiles and sorted absolute effects. Inactive effects lie on a line through 0."""
    a = np.sort(np.abs(np.asarray(x, float)))
    q = stats.norm.ppf(0.5 + 0.5 * (np.arange(1, a.size + 1) - 0.5) / a.size)
    return q, a


def best_prompt(d: Design, Y, alpha: float = 0.1) -> dict[str, bool]:
    """On or off for every lever: the best combination under the effects with p < alpha.

    A lever without a clear effect stays off. That is the shorter prompt.
    """
    found = [e for e in effects(d, Y) if e.p < alpha]
    k = len(d.names)
    grid = ((np.arange(2**k)[:, None] >> np.arange(k)) & 1) * 2 - 1 if k <= 14 else None
    if grid is None:
        on = {e.levers[0] for e in found if len(e.levers) == 1 and e.effect > 0}
        return {n: i in on for i, n in enumerate(d.names)}
    value = sum(
        (e.effect / 2 * np.prod(grid[:, e.levers], axis=1) for e in found), np.zeros(len(grid))
    )
    value = value - 1e-9 * (grid > 0).sum(1)
    return {n: bool(v > 0) for n, v in zip(d.names, grid[np.argmax(value)])}


def cost_of_one_at_a_time(k: int, controls: str = "equal") -> float:
    """Calls that changing one lever at a time needs, relative to a factorial of equal precision.

    'equal': every version answers the same number of items. 'best': the baseline answers sqrt(k)
    times as many, which is optimal for comparisons with a baseline.
    """
    return (k + 1) / 2 if controls == "equal" else (1 + np.sqrt(k)) ** 2 / 4
