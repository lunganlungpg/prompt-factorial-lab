"""Rebuild results/ and assets/: python examples/run.py [--quick]"""

import sys

import figstyle as fs
import matplotlib.pyplot as plt
import numpy as np

import promptlab as P

QUICK = "--quick" in sys.argv
REP = 40 if QUICK else 2000
NAMES = ["persona", "steps", "examples", "format", "polite", "temperature", "context"]
TRUTH = {
    "steps": 0.7,
    "examples": 0.5,
    "temperature": -0.4,
    ("steps", "examples"): -0.5,
}


def model(seed, sd=1.5):
    return P.SimulatedModel(TRUTH, intercept=0.3, difficulty_sd=sd, rng=seed)


def grid(k=7):
    return ((np.arange(2**k)[:, None] >> np.arange(k)) & 1).astype(float)


ALL = grid()
VALUE = np.array([model(0).accuracy(dict(zip(NAMES, row))) for row in ALL])
MAIN = np.array([VALUE[ALL[:, j] > 0].mean() - VALUE[ALL[:, j] == 0].mean() for j in range(7)])
BASE = np.array([VALUE[2**j] - VALUE[0] for j in range(7)])  # effect of the first change alone
ACTIVE = np.abs(MAIN) > 1e-6


def one_at_a_time(m, calls):
    """Baseline and one version per lever; the same items for all."""
    n = calls // 8
    X = np.vstack([-np.ones(7, int), 2 * np.eye(7, dtype=int) - 1])
    Y = m.scores(P.Design(X, tuple(NAMES), "one at a time"), n)
    D = Y[1:] - Y[0]
    e, se = D.mean(1), D.std(1, ddof=1) / np.sqrt(n)
    return e, se, {a: bool(v > 1.645 * s) for a, v, s in zip(NAMES, e, se)}, 8


def step_by_step(m, calls):
    """Try the levers one after the other and keep each change that looks better."""
    n, on = calls // 14, dict.fromkeys(NAMES, False)
    e = np.zeros(7)
    for j, a in enumerate(NAMES):
        X = np.array([[1 if (on[b] or (r and b == a)) else -1 for b in NAMES] for r in (0, 1)])
        Y = m.scores(P.Design(X, tuple(NAMES), "pair"), n)
        e[j] = np.mean(Y[1] - Y[0])
        on[a] = bool(e[j] > 0)
    return e, np.full(7, np.nan), on, 8


def factorial(design):
    def go(m, calls):
        Y = m.scores(design, calls // design.runs)
        found = P.effects(design, Y)
        single = {e.levers[0]: e for e in found if len(e.levers) == 1}
        e = np.array([single[j].effect for j in range(7)])
        se = np.array([single[j].se for j in range(7)])
        return e, se, P.best_prompt(design, Y), design.runs

    return go


METHODS = {
    "one at a time": one_at_a_time,
    "step by step, keep if better": step_by_step,
    "fraction, 8 prompts": factorial(P.fraction(7, 8, NAMES)),
    "Plackett-Burman, 12 prompts": factorial(P.plackett_burman(12, 7, NAMES)),
    "fraction, 16 prompts": factorial(P.fraction(7, 16, NAMES)),
    "all 128 prompts": factorial(P.full_factorial(7, NAMES)),
}


def compare():
    rows = []
    for calls in (640, 1280, 2560):
        for name, go in METHODS.items():
            out = [go(model(s), calls) for s in range(REP)]
            e = np.array([o[0] for o in out])
            se = np.array([o[1] for o in out])
            target = BASE if name == "one at a time" else MAIN
            clear = np.abs(e) > 1.96 * se
            pick = [VALUE[sum(o[2][a] << j for j, a in enumerate(NAMES))] for o in out]
            rows.append(
                {
                    "calls": calls,
                    "method": name,
                    "prompts": out[0][3],
                    "error_points": 100 * float(np.sqrt(np.mean((e - target) ** 2)))
                    if name != "step by step, keep if better"
                    else float("nan"),
                    "found": float(clear[:, ACTIVE].mean())
                    if not np.isnan(se).any()
                    else float("nan"),
                    "false_alarms": float(clear[:, ~ACTIVE].mean())
                    if not np.isnan(se).any()
                    else float("nan"),
                    "lost_accuracy": 100 * float(VALUE.max() - np.mean(pick)),
                }
            )
    fs.table("comparison", rows, 3)
    return rows


def pairing():
    """The same items for all prompts, or new items for every prompt."""
    rows, d = [], P.fraction(7, 16, NAMES)
    for sd in (0.0, 1.0, 2.0, 3.0):
        same, new = [], []
        for s in range(REP):
            m = model(s, sd)
            Y = m.scores(d, 40)
            same.append(2 * d.matrix[:, 1] @ Y.mean(1) / 16)
            Z = np.array([m.scores(P.Design(r[None], d.names, "one"), 40)[0] for r in d.matrix])
            new.append(2 * d.matrix[:, 1] @ Z.mean(1) / 16)
        a, b = 100 * np.std(same), 100 * np.std(new)
        rows.append(
            {
                "difficulty_sd": sd,
                "error_same_items": a,
                "error_new_items": b,
                "calls_saved": 1 - (a / b) ** 2,
            }
        )
    fs.table("pairing", rows, 3)


def cost():
    rows = [
        {
            "levers": k,
            "one_at_a_time": P.cost_of_one_at_a_time(k),
            "one_at_a_time_large_baseline": P.cost_of_one_at_a_time(k, "best"),
            "saved": 1 - 1 / P.cost_of_one_at_a_time(k),
        }
        for k in (3, 5, 7, 11, 15)
    ]
    fs.table("cost", rows, 3)


def picture(rows):
    d = P.fraction(7, 16, NAMES)
    found = P.effects(d, model(5).scores(d, 160))
    fig, ax = plt.subplots(1, 3, figsize=(12.6, 4.1), width_ratios=[1, 1.15, 1.1])
    ax[0].imshow(
        d.matrix, cmap=plt.matplotlib.colors.ListedColormap(["#ecebe6", fs.BLUE]), aspect="auto"
    )
    ax[0].set(
        xticks=range(7),
        yticks=range(0, 16, 5),
        yticklabels=range(1, 17, 5),
        title="16 prompts, blue = on",
    )
    ax[0].set_xticklabels(NAMES, rotation=60, ha="right")
    ax[0].set_ylabel("prompt")
    ax[0].grid(False)
    top = found[:8][::-1]
    color = [fs.GREY if e.p_holm > 0.05 else fs.BLUE if e.effect > 0 else fs.ORANGE for e in top]
    ax[1].barh(
        range(8),
        [100 * abs(e.effect) for e in top],
        xerr=[200 * e.se for e in top],
        color=color,
        ecolor="#191919",
    )
    ax[1].set(
        yticks=range(8), xlabel="size of the effect, points", title="Pareto chart, 2560 calls"
    )
    ax[1].set_yticklabels([e.name + (" *" if e.also else "") for e in top])
    ax[1].grid(axis="y", visible=False)
    use = [r for r in rows if r["calls"] == 1280]
    ax[2].barh(range(len(use)), [r["lost_accuracy"] for r in use][::-1], color=fs.BLUE)
    ax[2].set(
        yticks=range(len(use)),
        xlabel="points below the best prompt",
        title="Quality of the chosen prompt",
    )
    ax[2].set_yticklabels([r["method"] for r in use][::-1])
    ax[2].grid(axis="y", visible=False)
    fs.save(fig, "effects")


if __name__ == "__main__":
    print("true average effects, points:", dict(zip(NAMES, np.round(100 * MAIN, 2))))
    print("effects of the first change:", dict(zip(NAMES, np.round(100 * BASE, 2))))
    table = compare()
    pairing()
    cost()
    if not QUICK:
        picture(table)
