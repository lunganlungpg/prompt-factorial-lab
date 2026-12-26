"""Fractional factorial experiments for prompts."""

from .analysis import (
    Effect,
    best_prompt,
    cost_of_one_at_a_time,
    effects,
    half_normal,
    lenth,
)
from .designs import (
    Design,
    aliases,
    choose,
    foldover,
    fraction,
    full_factorial,
    model_matrix,
    plackett_burman,
)
from .report import html
from .runner import SCORES, http_model, run
from .simulate import SimulatedModel, rule_model
from .spec import Lever, Spec, load

__version__ = "0.1.0"
__all__ = [
    "SCORES",
    "Design",
    "Effect",
    "Lever",
    "SimulatedModel",
    "Spec",
    "aliases",
    "best_prompt",
    "choose",
    "cost_of_one_at_a_time",
    "effects",
    "foldover",
    "fraction",
    "full_factorial",
    "half_normal",
    "html",
    "http_model",
    "lenth",
    "load",
    "model_matrix",
    "plackett_burman",
    "rule_model",
    "run",
]
