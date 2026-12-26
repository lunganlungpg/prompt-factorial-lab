"""promptlab plan|run|report spec.yaml"""

import argparse
import sys
from pathlib import Path

from .analysis import effects
from .designs import aliases
from .report import html
from .runner import http_model, run
from .simulate import rule_model
from .spec import load


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="promptlab", description=__doc__)
    p.add_argument("command", choices=["plan", "run"])
    p.add_argument("spec")
    p.add_argument("--model", help="model name at the service; 'demo' needs no service")
    p.add_argument("--url", default="https://api.openai.com/v1/chat/completions")
    p.add_argument("--key-variable", default="OPENAI_API_KEY")
    p.add_argument("--max-calls", type=int, default=500)
    p.add_argument("--store", default="runs.jsonl")
    p.add_argument("--report", default="report.html")
    a = p.parse_args(argv)
    spec = load(a.spec)
    d = spec.design
    print(f"{len(d.names)} levers, {d.runs} prompts ({d.kind}), {len(spec.items)} items each")
    print(f"{spec.calls} calls. All combinations would be {2 ** len(d.names)} prompts.")
    if a.command == "plan":
        width = max(map(len, d.names))
        for i, row in enumerate(d.matrix, 1):
            on = [n for n, v in zip(d.names, row) if v > 0]
            print(f"{i:3d}  on: {', '.join(on) or '-'}")
        for name, other in aliases(d).items():
            same = [b for b, r in other if abs(abs(r) - 1) < 1e-9]
            if same and " x " not in name:
                print(f"{name:{width}s} cannot be told apart from {', '.join(same)}")
        print("\nPrompt 1, first item:\n" + spec.prompt(0, spec.items[0]))
        return 0
    if not a.model:
        p.error("run needs --model (or --model demo)")
    model = rule_model if a.model == "demo" else http_model(a.model, a.url, a.key_variable)
    Y = run(spec, model, a.store, a.max_calls)
    for e in effects(d, Y)[:8]:
        print(f"{100 * e.effect:+6.1f} ± {100 * e.se:4.1f}  p {e.p_holm:.3f}  {e.name}")
    Path(a.report).write_text(html(spec, Y), encoding="utf8")
    print(f"report: {a.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
