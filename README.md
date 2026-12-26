![prompt-factorial-lab](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/prompt-factorial-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/prompt-factorial-lab/actions/workflows/tests.yml)

Persona, step-by-step, examples, output format, temperature: which of them really improves the answers of a language model? Trying them one after the other wastes most of the calls. This package plans a balanced experiment that changes many levers at once, runs it, and shows what each lever does, with honest error bars.

**[Plan your experiment in the browser](https://lunganlungpg.github.io/prompt-factorial-lab/)** · [Maths](docs/methods.md)

![A plan with 16 prompts, a Pareto chart, and the quality of the chosen prompt](assets/effects.svg)

## Quick start

```bash
git clone https://github.com/lunganlungpg/prompt-factorial-lab
cd prompt-factorial-lab
pip install -e ".[dev]"
pytest
promptlab plan examples/sums.yaml                                  # shows the prompts, sends nothing
promptlab run examples/sums.yaml --model demo --max-calls 1000     # toy model, no key needed
```

The experiment is a file:

```yaml
template: |
  {persona}{steps}{format}What is {question}?
levers:                                   # [off, on]
  persona: ["", "You are a careful accountant. "]
  steps: ["", "Think step by step. "]
  format: ["", "Reply with only the number. "]
  temperature: {setting: [0.0, 1.0]}      # goes to the model, not into the text
items: sums.csv                           # one test question per line, with the right answer
score: number                             # or exact, contains, or your own function
design: {runs: 8}
```

`promptlab run spec.yaml --model NAME --url URL` works with every service or local server that has the common "chat completions" interface. The key is read from an environment variable. Every answer is kept in `runs.jsonl`, so a call is never paid twice, and `--max-calls` stops before anything is sent.

```python
import promptlab as P

d = P.choose(7, max_runs=16, names=["persona", "steps", "examples", "format", "polite", "warm", "context"])
print(d.kind, d.runs, "resolution", d.resolution)
scores = P.SimulatedModel({"steps": 0.7, "warm": -0.4}, rng=1).scores(d, items=100)  # or P.run(...)
for e in P.effects(d, scores)[:3]:
    print(f"{100 * e.effect:+.1f} ± {100 * e.se:.1f} points  {e.name}")
print(P.best_prompt(d, scores))
```

## What came out

A pretend model with seven levers. Three matter, two of these partly replace each other, four do nothing. 2000 repetitions, 1280 calls each. The best prompt is known, so the loss can be computed.

| Plan | Prompts to write | Error of an effect, points | Real effects found | Chosen prompt below the best, points |
| --- | ---: | ---: | ---: | ---: |
| One at a time | 8 | 4.6 | 51 % | 1.5 |
| Step by step, keep if better | 8 | – | – | 0.9 |
| Plackett–Burman | 12 | 2.6 | 66 % | 1.1 |
| Fraction | 8 | 2.8 | 80 % | 0.3 |
| Fraction | 16 | 2.3 | 75 % | 0.4 |
| All combinations | 128 | 2.4 | 73 % | 0.7 |

- **The saving of 75 % is real, against one at a time.** With 7 levers that method needs 4 times as many calls for the same precision (3.3 times with an optimal baseline). With 3 levers it is only 2 times.
- **A fraction does not save calls against all combinations.** Precision depends on the number of answers, not on the number of prompts. It saves the writing of 112 prompts.
- **Use the same questions for all prompts.** If questions differ a lot in difficulty, this alone saves 38 to 54 % of the calls. It is the cheapest improvement of any prompt test.
- **8 prompts look better here than they are.** In this plan the pair steps × examples is mixed up with temperature, and both happen to be negative, so they help each other to be found. The next time they may cancel. Its error stops shrinking with more calls. 16 prompts are the safer choice.
- **Plackett–Burman is not for prompts with interactions.** At 2560 calls it raised a false alarm for 15 % of the levers without effect, instead of 5 %.
- **Scores can fool you.** In the toy example "Reply with only the number" gains 70 points, but only because the scoring rule reads the last number of a longer answer. Look at some answers before you believe an effect.

```mermaid
flowchart LR
  Y[spec.yaml] --> D[Balanced plan] --> R[Runner, random order]
  I[Test questions] --> R
  R <--> S[(runs.jsonl)]
  R --> A[Effects per question] --> C[Pareto chart, half-normal plot]
  A --> B[Best prompt] --> N[Check on new questions]
```

## Limits

- **No real language model was tested for this repository.** The numbers above come from a pretend model, and the web interface was tested against a local server that imitates such a service.
- Levers have two levels. For the best temperature between 0 and 1 use a response surface.
- The right answer must be known, or your own function must give a score.
- `best_prompt` picks a winner from the same data, which flatters it. Check the winner on new questions.

## References

- Box, G. E. P., Hunter, J. S. and Hunter, W. G. (2005). *Statistics for Experimenters*, 2nd ed. Wiley.
- Lenth, R. V. (1989). Quick and easy analysis of unreplicated factorials. *Technometrics* 31, 469–473.
- Plackett, R. L. and Burman, J. P. (1946). The design of optimum multifactorial experiments. *Biometrika* 33, 305–325.
- Wu, C. F. J. and Hamada, M. S. (2009). *Experiments: Planning, Analysis, and Optimization*, 2nd ed. Wiley.
- Miller, E. (2024). Adding error bars to evals: a statistical approach to language model evaluations. arXiv:2411.00640.

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
