"""The experiment as a YAML file: levers, template, items, design."""

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .designs import Design, choose, fraction, full_factorial, plackett_burman


@dataclass
class Lever:
    name: str
    levels: tuple  # (off, on)
    setting: bool = False  # True: passed to the model (temperature), False: text in the prompt


@dataclass
class Spec:
    template: str
    levers: list[Lever]
    items: list[dict]
    design: Design
    fixed: dict = field(default_factory=dict)
    score: str = "contains"
    name: str = "prompt experiment"

    def prompt(self, run: int, item: dict) -> str:
        values = {
            lever.name: lever.levels[int(self.design.matrix[run, j] > 0)]
            for j, lever in enumerate(self.levers)
            if not lever.setting
        }
        text = self.template
        for key, value in {**values, **item}.items():  # str.format would trip over { in prompts
            text = text.replace("{" + key + "}", str(value))
        return text

    def settings(self, run: int) -> dict:
        return {
            **self.fixed,
            **{
                lever.name: lever.levels[int(self.design.matrix[run, j] > 0)]
                for j, lever in enumerate(self.levers)
                if lever.setting
            },
        }

    @property
    def calls(self) -> int:
        return self.design.runs * len(self.items)


def load(path) -> Spec:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf8"))
    missing = {"template", "levers", "items"} - set(raw)
    if missing:
        raise ValueError(f"missing in {path.name}: {', '.join(sorted(missing))}")
    levers = []
    for name, value in raw["levers"].items():
        setting = isinstance(value, dict)
        levels = value["setting"] if setting else value
        if not isinstance(levels, list) or len(levels) != 2 or levels[0] == levels[1]:
            raise ValueError(f"lever {name!r} needs two different levels: [off, on]")
        if not setting and "{" + name + "}" not in raw["template"]:
            raise ValueError(f"the template does not contain {{{name}}}")
        levers.append(Lever(name, tuple(levels), setting))
    items = raw["items"]
    if isinstance(items, str):
        with (path.parent / items).open(encoding="utf-8-sig", newline="") as f:
            items = list(csv.DictReader(f))
    if len(items) < 2 or "answer" not in items[0]:
        raise ValueError("at least two items with an 'answer' are needed")
    names, k = [x.name for x in levers], len(levers)
    want = raw.get("design", {})
    kind, runs = want.get("kind", "auto"), want.get("runs", 16)
    if kind == "auto":
        design = choose(k, runs, names)
    elif kind == "full":
        design = full_factorial(k, names)
    elif kind == "fraction":
        design = fraction(k, runs, names)
    elif kind == "plackett-burman":
        design = plackett_burman(runs, k, names)
    else:
        raise ValueError(f"unknown design {kind!r}")
    limit = want.get("items")
    if limit and limit < len(items):
        keep = np.random.default_rng(want.get("seed", 1)).permutation(len(items))[:limit]
        items = [items[i] for i in sorted(keep)]
    return Spec(
        raw["template"],
        levers,
        items,
        design,
        raw.get("fixed", {}),
        raw.get("score", "contains"),
        raw.get("name", path.stem),
    )
