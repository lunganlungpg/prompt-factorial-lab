import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pytest

import promptlab as P
from promptlab.cli import main
from promptlab.designs import GENERATORS

SPEC = Path(__file__).parents[1] / "examples" / "sums.yaml"


@pytest.mark.parametrize("runs,k", list(GENERATORS))
def test_fractions_are_orthogonal_and_have_the_stated_words(runs, k):
    d = P.fraction(k, runs)
    assert d.matrix.shape == (runs, k)
    np.testing.assert_array_equal(d.matrix.T @ d.matrix, runs * np.eye(k))
    for w in d.words:  # the product of the columns of a word is constant
        col = np.prod(d.matrix[:, ["ABCDEFGHJ".index(c) for c in w]], axis=1)
        assert len(set(col)) == 1 and col[0] == 1
    assert len(d.words) == 2 ** (k - int(np.log2(runs))) - 1


def test_resolutions_match_the_tables():
    want = {(8, 4): 4, (8, 5): 3, (8, 6): 3, (8, 7): 3, (16, 5): 5, (16, 6): 4, (16, 7): 4}
    want |= {(16, 8): 4, (32, 6): 6, (32, 7): 4, (32, 8): 4}
    assert {q: P.fraction(q[1], q[0]).resolution for q in GENERATORS} == want


@pytest.mark.parametrize("runs", [12, 20, 24])
def test_plackett_burman(runs):
    d = P.plackett_burman(runs, runs - 1)
    np.testing.assert_array_equal(d.matrix.T @ d.matrix, runs * np.eye(runs - 1))
    a = P.aliases(P.plackett_burman(12, 5))
    # single levers are partly mixed with pairs that do not contain them: correlation 1/3
    assert {round(abs(r), 4) for _, r in a["A"]} == {0.3333}


def test_foldover_clears_single_levers():
    d = P.foldover(P.fraction(7, 8))
    assert d.runs == 16 and d.resolution == 4
    assert all(" x " not in b for b, _ in P.aliases(d)["A"])


def test_choice():
    assert P.choose(4, 16).kind == "full factorial"
    assert P.choose(4, 8).resolution == 4
    assert P.choose(7, 16).resolution == 4
    assert P.choose(11, 12).kind == "Plackett-Burman"
    with pytest.raises(ValueError, match="at least 12"):
        P.choose(9, 8)


def test_effects_equal_least_squares():
    rng = np.random.default_rng(1)
    d = P.fraction(5, 16)
    Y = rng.random((16, 9))
    X, terms = P.model_matrix(d)
    b = np.linalg.lstsq(np.column_stack([np.ones(16), X]), Y.mean(1), rcond=None)[0][1:]
    got = {e.levers: e.effect for e in P.effects(d, Y)}
    for t, v in zip(terms, b):
        assert got[t] == pytest.approx(2 * v)


def test_errors_are_right_when_items_differ():
    """The item difficulty cancels, so the stated errors must match the real spread."""
    d = P.fraction(4, 8)
    m = P.SimulatedModel({"A": 1.0}, difficulty_sd=2.5, rng=2)
    runs = [{e.name: e for e in P.effects(d, m.scores(d, 60))} for _ in range(1500)]
    for name in "AB":
        real = np.std([r[name].effect for r in runs])
        stated = np.sqrt(np.mean([r[name].se ** 2 for r in runs]))
        assert stated == pytest.approx(real, rel=0.08)
    share = np.mean([r["B"].p < 0.05 for r in runs])
    assert 0.03 < share < 0.07


def test_aliased_effects_are_reported_together():
    d = P.fraction(4, 8)
    found = P.effects(d, np.random.default_rng(1).random((8, 5)))
    assert len(found) == 7
    pair = next(e for e in found if e.name == "A x B")
    assert pair.also == ("C x D",)


def test_one_score_per_prompt_uses_lenth():
    d = P.fraction(7, 16)
    rng = np.random.default_rng(4)
    y = 0.5 + 0.2 * d.matrix[:, 2] + rng.normal(0, 0.02, 16)
    found = P.effects(d, y[:, None])
    assert found[0].name == "C" and found[0].p_holm < 0.01
    assert all(e.p_holm > 0.05 for e in found[1:])


def test_cost_formula():
    """Variance of the change of one lever, from the designs themselves."""
    k, N = 7, 640
    X = P.fraction(k, 8).matrix
    factorial = 4 * np.linalg.inv(X.T @ X * N / 8)[0, 0]
    one = 2 / (N / (k + 1))
    assert one / factorial == pytest.approx(P.cost_of_one_at_a_time(k)) == 4
    share = np.sqrt(k) / (k + np.sqrt(k))
    best = 1 / (N * share) + k / (N * (1 - share))
    assert best / factorial == pytest.approx(P.cost_of_one_at_a_time(k, "best"))


def test_best_prompt_uses_interactions():
    d = P.full_factorial(3)
    a, b = d.matrix[:, 0], d.matrix[:, 1]
    y = np.tile(0.5 + 0.02 * a + 0.02 * b - 0.1 * a * b, (6, 1)).T
    y = y + np.random.default_rng(1).normal(0, 1e-3, y.shape)
    on = P.best_prompt(d, y)
    assert on["A"] != on["B"]


def test_quadrature_matches_simulation():
    m = P.SimulatedModel({"A": 0.7, ("A", "B"): -0.4}, intercept=0.2, difficulty_sd=1.5, rng=1)
    d = P.full_factorial(2)
    y = m.scores(d, 200_000).mean(1)
    for row, v in zip(d.matrix, y):
        on = dict(zip("AB", (row > 0).astype(float)))
        assert v == pytest.approx(m.accuracy(on), abs=0.005)


def test_spec_run_cache_and_limit(tmp_path):
    spec = P.load(SPEC)
    assert spec.design.resolution == 5 and spec.calls == 640
    assert "accountant" not in spec.prompt(0, spec.items[0])
    assert spec.settings(15) == {"temperature": 1.0}
    calls = []

    def model(prompt, **s):
        calls.append(prompt)
        return P.rule_model(prompt, **s)

    store = tmp_path / "a.jsonl"
    with pytest.raises(RuntimeError, match="640 calls"):
        P.run(spec, model, store, max_calls=100)
    assert not calls
    Y = P.run(spec, model, store, rng=1)
    assert len(calls) == 640 and Y.shape == (16, 40)
    np.testing.assert_array_equal(P.run(spec, model, store), Y)
    assert len(calls) == 640  # nothing is sent twice
    top = P.effects(spec.design, Y)
    assert {e.name for e in top if e.p_holm < 0.05} >= {"steps", "temperature", "format"}
    best = P.best_prompt(spec.design, Y)
    assert best["steps"] and best["format"] and not best["temperature"]
    page = P.html(spec, Y)
    assert page.count("<svg") == 2 and "steps" in page


def test_http_interface(tmp_path, monkeypatch):
    seen = []

    class Service(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.headers["Authorization"], body))
            if len(seen) == 1:  # the first call is refused: try again
                self.send_response(429)
                self.end_headers()
                return
            out = json.dumps({"choices": [{"message": {"content": "42"}}]}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Service)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("LOCAL_KEY", "test-value")
    call = P.http_model("m", f"http://127.0.0.1:{server.server_port}/v1", "LOCAL_KEY")
    assert call("6 x 7?", temperature=0.2) == "42"
    server.shutdown()
    assert seen[1][0] == "Bearer test-value"
    assert seen[1][1]["temperature"] == 0.2 and seen[1][1]["messages"][0]["content"] == "6 x 7?"


def test_scores():
    assert P.SCORES["contains"]("The answer is Paris.", {"answer": "paris"}) == 1
    assert P.SCORES["contains"]("comparison", {"answer": "paris"}) == 0
    assert P.SCORES["exact"](" Yes ", {"answer": "yes"}) == 1
    assert P.SCORES["number"]("7 + 5 = 12.", {"answer": "12"}) == 1
    assert P.SCORES["number"]("none", {"answer": "12"}) == 0


def test_bad_specs(tmp_path):
    f = tmp_path / "s.yaml"
    f.write_text("template: '{a}{q}'\nlevers: {b: ['', 'x']}\nitems: [{q: 1, answer: 1}]\n")
    with pytest.raises(ValueError, match="does not contain"):
        P.load(f)
    f.write_text("levers: {}\n")
    with pytest.raises(ValueError, match="missing"):
        P.load(f)


def test_command_line(tmp_path, capsys):
    assert main(["plan", str(SPEC)]) == 0
    assert "640 calls" in capsys.readouterr().out
    args = ["run", str(SPEC), "--model", "demo", "--max-calls", "1000"]
    args += ["--store", str(tmp_path / "r.jsonl"), "--report", str(tmp_path / "r.html")]
    assert main(args) == 0
    assert (tmp_path / "r.html").read_text(encoding="utf8").startswith("<!DOCTYPE html>")


def test_every_model_gets_its_own_answers(tmp_path):
    """The store used to give the answers of the first model to the second one."""
    spec = P.load(SPEC)
    sent = []

    def make(label, answer):
        def model(prompt, **settings):
            sent.append(label)
            return answer

        model.label = label
        return model

    store = tmp_path / "r.jsonl"
    good, bad = make("small", "no idea"), make("large", "42")
    P.run(spec, good, store)
    first = len(sent)
    P.run(spec, bad, store)
    assert sent.count("large") == first  # nothing was taken from the other model
    P.run(spec, good, store)
    P.run(spec, bad, store)
    assert len(sent) == 2 * first  # and nothing is paid twice
    lines = [json.loads(x) for x in store.read_text(encoding="utf8").splitlines()]
    assert {(x["model"], x["answer"]) for x in lines} == {("small", "no idea"), ("large", "42")}
    assert P.http_model("a", "http://x").label != P.http_model("b", "http://x").label


def test_items_saved_by_a_spreadsheet(tmp_path):
    spec = "template: '{hint} {question}'\nlevers: {hint: ['', 'Think.']}\nitems: items.csv\ndesign: {kind: full}\n"
    (tmp_path / "s.yaml").write_text(spec)
    (tmp_path / "items.csv").write_text("question,answer\n1+1,2\n2+2,4\n", encoding="utf-8-sig")
    assert (
        P.load(tmp_path / "s.yaml").prompt(1, P.load(tmp_path / "s.yaml").items[0]) == "Think. 1+1"
    )


def test_a_failed_call_loses_no_answer_and_stops_the_bill(tmp_path):
    """All remaining calls used to be sent and paid, and their answers thrown away."""
    spec, sent, lock = P.load(SPEC), [], threading.Lock()
    broken = [True]

    def model(prompt, **settings):
        with lock:
            sent.append(prompt)
            number = len(sent)
        time.sleep(0.001)
        if broken[0] and number == 20:
            raise RuntimeError("the service answered 401")
        return "42"

    store, workers = tmp_path / "r.jsonl", 4
    with pytest.raises(RuntimeError, match="401.* answers are stored, .* missing: run again"):
        P.run(spec, model, store, workers=workers, rng=1)
    first = len(sent)
    assert first < 20 + 3 * workers < spec.calls  # nothing new was sent after the failure
    stored = len(store.read_text(encoding="utf8").splitlines())
    assert stored == first - 1  # every answer except the failed one
    broken[0] = False
    P.run(spec, model, store, workers=workers, rng=2)
    assert len(sent) == len(set(sent)) + 1  # only the failed call was repeated


def test_a_line_that_was_cut_off(tmp_path):
    spec, store = P.load(SPEC), tmp_path / "r.jsonl"
    P.run(spec, lambda prompt, **_: "42", store)
    text = store.read_text(encoding="utf8")
    store.write_text(text[:-9], encoding="utf8")
    calls = []
    P.run(spec, lambda prompt, **_: calls.append(1) or "42", store)
    assert len(calls) == 1 and store.read_text(encoding="utf8").count("\n") == text.count("\n")
    store.write_text("{broken\n" + text, encoding="utf8")
    with pytest.raises(ValueError, match="line 1 cannot be read"):
        P.run(spec, lambda prompt, **_: "42", store)
