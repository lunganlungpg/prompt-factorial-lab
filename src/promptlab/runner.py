"""Send the prompts, keep every answer on disk, never pay twice."""

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .spec import Spec

Model = Callable[..., str]  # model(prompt, **settings) -> answer


def _norm(x):
    return re.sub(r"\s+", " ", str(x)).strip().casefold()


SCORES: dict[str, Callable[[str, dict], float]] = {
    "exact": lambda text, item: float(_norm(text) == _norm(item["answer"])),
    "contains": lambda text, item: float(
        re.search(rf"(?<!\w){re.escape(_norm(item['answer']))}(?!\w)", _norm(text)) is not None
    ),
    "number": lambda text, item: float(
        bool(n := re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", "")))
        and abs(float(n[-1]) - float(item["answer"])) < 1e-9
    ),
}


def http_model(
    model: str,
    url: str = "https://api.openai.com/v1/chat/completions",
    key_variable: str = "OPENAI_API_KEY",
    timeout: float = 120,
    tries: int = 4,
) -> Model:
    """Any service or local server with the common 'chat completions' interface.

    The key is read from an environment variable and never written anywhere.
    """

    def call(prompt: str, system: str | None = None, **settings) -> str:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        body = json.dumps({"model": model, "messages": messages, **settings}).encode()
        head = {"Content-Type": "application/json"}
        if key := os.environ.get(key_variable):
            head["Authorization"] = f"Bearer {key}"
        for attempt in range(tries):
            try:
                request = urllib.request.Request(url, body, head)
                with urllib.request.urlopen(request, timeout=timeout) as r:
                    return json.load(r)["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as e:
                if e.code not in (408, 429, 500, 502, 503, 504) or attempt == tries - 1:
                    raise RuntimeError(f"the service answered {e.code}: {e.read()[:300]!r}") from e
            except urllib.error.URLError:
                if attempt == tries - 1:
                    raise
            time.sleep(2**attempt * 0.5)
        raise AssertionError

    call.label = f"{model} at {url}"
    return call


def _stored(store: Path) -> dict[str, str]:
    """Answers on disk. A last line that was cut off, for example by a crash, is removed."""
    if not store.exists():
        return {}
    known, lines = {}, store.read_text(encoding="utf8").splitlines(keepends=True)
    for i, line in enumerate(lines):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            if i < len(lines) - 1:
                raise ValueError(f"{store}, line {i + 1} cannot be read") from None
            store.write_text("".join(lines[:-1]), encoding="utf8")
            break
        known[r["key"]] = r["answer"]
    return known


def run(
    spec: Spec,
    model: Model,
    store="runs.jsonl",
    max_calls: int | None = None,
    workers: int = 4,
    score: Callable[[str, dict], float] | None = None,
    rng=None,
) -> np.ndarray:
    """Scores with one row per prompt version and one column per item.

    Every version answers the same items, in random order over time. Answers are kept in `store`;
    a second call only sends what is missing. `max_calls` stops before anything is sent.
    Answers belong to one model: a function with the attribute `label` (`http_model` sets it) only
    gets back its own answers.

    If a call fails for good, no new call is sent, the answers of the calls under way are stored,
    and the error says how many are missing.
    """
    score = score or SCORES[spec.score]
    store, label = Path(store), getattr(model, "label", "")
    known = _stored(store)
    jobs = []
    for i in range(spec.design.runs):
        for j, item in enumerate(spec.items):
            prompt, settings = spec.prompt(i, item), spec.settings(i)
            what = [prompt, settings, label] if label else [prompt, settings]
            text = json.dumps(what, sort_keys=True, ensure_ascii=False)
            jobs.append((i, j, prompt, settings, hashlib.sha256(text.encode()).hexdigest()[:24]))
    todo = {job[4]: job for job in jobs if job[4] not in known}
    if max_calls is not None and len(todo) > max_calls:
        raise RuntimeError(f"{len(todo)} calls are needed, but only {max_calls} are allowed")
    order = np.random.default_rng(rng).permutation(len(todo))
    queue = [list(todo.values())[i] for i in order]

    failed: Exception | None = None
    with store.open("a", encoding="utf8") as f, ThreadPoolExecutor(workers) as pool:
        waiting = {pool.submit(model, job[2], **job[3]): job for job in queue}
        for done in as_completed(waiting):
            job = waiting[done]
            if done.cancelled():
                continue
            if done.exception() is not None:
                failed = failed or done.exception()
                for other in waiting:  # send nothing more; calls under way are still collected
                    other.cancel()
                continue
            known[job[4]] = answer = done.result()
            line = {"key": job[4], "model": label, "run": job[0], "item": job[1], "answer": answer}
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
            f.flush()
    if failed is not None:
        left = sum(job[4] not in known for job in queue)
        raise RuntimeError(
            f"{failed} - {len(queue) - left} answers are stored, {left} are missing: run again"
        ) from failed
    Y = np.empty((spec.design.runs, len(spec.items)))
    for i, j, _, _, key in jobs:
        Y[i, j] = score(known[key], spec.items[j])
    return Y
