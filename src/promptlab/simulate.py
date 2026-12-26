"""A pretend model with known levers, to test the method and to try the tool without a key."""

import re

import numpy as np


class SimulatedModel:
    """Right answers with probability logit^-1(intercept + difficulty(item) + effects).

    `effects` maps a tuple of lever names to its effect on the logit scale, with levers coded 0/1.
    """

    def __init__(self, effects, intercept=0.0, difficulty_sd=1.5, rng=None):
        self.effects = {tuple(k) if not isinstance(k, str) else (k,): v for k, v in effects.items()}
        self.intercept, self.sd = intercept, difficulty_sd
        self.rng = np.random.default_rng(rng)

    def probability(self, on, difficulty):
        """`on`: lever name -> 0/1 or array of them."""
        z = self.intercept + np.asarray(difficulty, float)
        for names, b in self.effects.items():
            z = z + b * np.prod([np.asarray(on[n], float) for n in names], axis=0)
        return 1 / (1 + np.exp(-z))

    def scores(self, design, items: int) -> np.ndarray:
        """Scores of all prompts on the same new items."""
        hard = self.rng.normal(0, self.sd, items)
        on = {n: (design.matrix[:, [j]] > 0) for j, n in enumerate(design.names)}
        p = np.broadcast_to(self.probability(on, hard[None]), (design.runs, items))
        return (self.rng.random(p.shape) < p).astype(float)

    def accuracy(self, on, points: int = 60) -> float:
        """Expected score of one version over all items (Gauss-Hermite quadrature)."""
        x, w = np.polynomial.hermite_e.hermegauss(points)
        return float((self.probability(on, self.sd * x) * w).sum() / w.sum())


def rule_model(prompt: str, temperature: float = 0.0, **_) -> str:
    """A toy 'model' that answers sums. It uses hints in the prompt, so levers have effects.

    Without 'step by step' it drops carries of longer sums; with a temperature above 0.5 it slips.
    """
    a, b = map(int, re.search(r"(\d+)\s*\+\s*(\d+)", prompt).groups())
    seed = a * 1000 + b
    total = a + b
    if "step by step" not in prompt.lower() and a % 10 + b % 10 >= 10:
        total -= 10
    if temperature > 0.5 and seed % 4 == 0:
        total += 1
    if "only the number" in prompt.lower():
        return str(total)
    return f"The sum of {a} and {b} is {total}. Check: {total} - {b} = {total - b}."
