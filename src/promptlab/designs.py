"""Two-level screening designs: regular fractions, Plackett-Burman, and what is aliased with what."""

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

LETTERS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"  # without I, which stands for the mean

# Generators of minimum-aberration fractions (Box, Hunter and Hunter; Wu and Hamada)
GENERATORS = {
    (8, 4): ["ABC"],
    (8, 5): ["AB", "AC"],
    (8, 6): ["AB", "AC", "BC"],
    (8, 7): ["AB", "AC", "BC", "ABC"],
    (16, 5): ["ABCD"],
    (16, 6): ["ABC", "BCD"],
    (16, 7): ["ABC", "BCD", "ACD"],
    (16, 8): ["BCD", "ACD", "ABC", "ABD"],
    (32, 6): ["ABCDE"],
    (32, 7): ["ABCD", "ABDE"],
    (32, 8): ["ABC", "ABD", "BCDE"],
}
PB_FIRST_ROW = {
    12: "++-+++---+-",
    20: "++--++++-+-+----++-",
    24: "+++++-+-++--++--+-+----",
}


@dataclass(frozen=True)
class Design:
    """Rows are prompts to try, columns are levers, entries are -1 (off) or +1 (on)."""

    matrix: np.ndarray
    names: tuple[str, ...]
    kind: str
    words: tuple[str, ...] = field(default=())  # defining relation of a regular fraction

    @property
    def runs(self) -> int:
        return len(self.matrix)

    @property
    def resolution(self) -> int | None:
        """Length of the shortest word: III confuses single levers with pairs, IV pairs with pairs."""
        if self.kind == "Plackett-Burman":
            return 3
        return min((len(w) for w in self.words), default=None)


def _names(k, names):
    names = tuple(names) if names else tuple(LETTERS[:k])
    if len(names) != k or len(set(names)) != k:
        raise ValueError(f"{k} different names are needed")
    return names


def full_factorial(k: int, names=None) -> Design:
    i = np.arange(2**k)[:, None]
    return Design(((i >> np.arange(k)) & 1) * 2 - 1, _names(k, names), "full factorial")


def fraction(k: int, runs: int, names=None) -> Design:
    """Regular fraction 2^(k-p) with `runs` runs, of the highest possible resolution."""
    if runs == 2**k:
        return full_factorial(k, names)
    if (runs, k) not in GENERATORS:
        raise ValueError(f"no regular fraction stored for {k} levers in {runs} runs")
    base = int(np.log2(runs))
    X = full_factorial(base).matrix
    gens = GENERATORS[runs, k]
    extra = [np.prod(X[:, [LETTERS.index(c) for c in g]], axis=1) for g in gens]
    basic = [frozenset(g) | {LETTERS[base + j]} for j, g in enumerate(gens)]
    words = set()
    for m in range(1, len(basic) + 1):
        for some in combinations(basic, m):
            w = frozenset()
            for s in some:
                w = w ^ s
            words.add("".join(sorted(w)))
    matrix = np.column_stack([X, *extra])
    words = tuple(sorted(words, key=lambda w: (len(w), w)))
    return Design(matrix, _names(k, names), "regular fraction", words)


def plackett_burman(runs: int, k: int, names=None) -> Design:
    """Plackett-Burman design with 12, 20 or 24 runs for up to runs - 1 levers."""
    if runs not in PB_FIRST_ROW or not 1 <= k < runs:
        raise ValueError("12, 20 or 24 runs and fewer levers than runs, please")
    row = np.array([1 if c == "+" else -1 for c in PB_FIRST_ROW[runs]])
    X = np.vstack([*(np.roll(row, i) for i in range(runs - 1)), -np.ones(runs - 1, int)])
    return Design(X[:, :k], _names(k, names), "Plackett-Burman")


def foldover(d: Design) -> Design:
    """Add the mirror image. Afterwards no single lever is mixed up with a pair."""
    words = tuple(w for w in d.words if len(w) % 2 == 0)
    kind = "folded " + d.kind if not d.kind.startswith("folded") else d.kind
    return Design(np.vstack([d.matrix, -d.matrix]), d.names, kind, words)


def choose(k: int, max_runs: int = 16, names=None) -> Design:
    """The clearest design with at most max_runs prompts."""
    if not 2 <= k <= 23:
        raise ValueError("2 to 23 levers")
    options = [full_factorial(k, names)] if 2**k <= max_runs else []
    options += [fraction(k, r, names) for r, q in GENERATORS if q == k and r <= max_runs]
    options += [plackett_burman(r, k, names) for r in PB_FIRST_ROW if k < r <= max_runs]
    if not options:
        need = min(
            [2**k, *(r for r, q in GENERATORS if q == k), *(r for r in PB_FIRST_ROW if k < r)]
        )
        raise ValueError(f"{k} levers need at least {need} prompts")
    return max(options, key=lambda d: (d.resolution or 99, -d.runs))


def model_matrix(d: Design, order: int = 2) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    """Columns for all effects up to the given order, and the levers in each of them."""
    k = len(d.names)
    terms = [t for m in range(1, order + 1) for t in combinations(range(k), m)]
    return np.column_stack([np.prod(d.matrix[:, t], axis=1) for t in terms]), terms


def aliases(d: Design, order: int = 2) -> dict[str, list[tuple[str, float]]]:
    """For every effect the others it is mixed up with, and the correlation of the columns."""
    X, terms = model_matrix(d, order)
    R = X.T @ X / d.runs
    name = [" x ".join(d.names[i] for i in t) for t in terms]
    return {
        name[i]: [
            (name[j], float(R[i, j])) for j in range(len(name)) if j != i and abs(R[i, j]) > 1e-9
        ]
        for i in range(len(name))
    }
