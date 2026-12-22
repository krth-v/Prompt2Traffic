"""Talks to the language model: a sentence becomes a scene, and a scene becomes the text for Cosmos.

The model's answer is never trusted. Code checks it and sends the mistakes back until they are fixed.
"""

from __future__ import annotations

import json
import re
from importlib.resources import files

import requests

from prompt2traffic import config, facts, form
from prompt2traffic.world import SceneError

DATA = files("prompt2traffic") / "data"


class WriterError(RuntimeError):
    pass


class Writer:
    def __init__(self, part):
        self.url, self.model = part["url"].rstrip("/"), part["model"]
        self.extra, self.timeout = part.get("extra", {}), part.get("timeout_s", 600)
        key = config.key(part)
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.strict = True  # whether the server can hold the answer to our form

    def ask(self, messages, schema=None):
        body = {"model": self.model, "messages": messages, "temperature": 0.3, **self.extra}
        if schema and self.strict:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "scene", "schema": schema}}
        try:
            reply = requests.post(f"{self.url}/chat/completions", json=body, headers=self.headers, timeout=self.timeout)
        except requests.RequestException as e:
            raise WriterError(f"No answer from the language model at {self.url} ({type(e).__name__}).") from None
        if reply.status_code in (400, 422) and "response_format" in body:
            self.strict = False
            return self.ask(messages, schema)
        if not reply.ok:
            raise WriterError(f"The language model at {self.url} said {reply.status_code}: {reply.text[:400]}")
        text = reply.json()["choices"][0]["message"].get("content") or ""
        return re.sub(r"(?s)^.*</think>", "", text).strip()


def _until_right(writer, messages, read, tries, schema=None):
    """Ask, check, send the mistakes back. read() returns the result or raises ValueError with the mistakes."""
    said = []
    for _ in range(tries):
        answer = writer.ask(messages, schema)
        try:
            return read(answer), said
        except ValueError as e:
            said.append(str(e))
            messages = [
                *messages,
                {"role": "assistant", "content": answer},
                {"role": "user", "content": f"This cannot be used yet: {e}\nFix it and answer again in full."},
            ]
    raise WriterError(f"The language model did not get it right in {tries} tries. Last problem: {said[-1]}")


def _json(text):
    found = re.search(r"(?s)\{.*\}", text)
    if not found:
        raise ValueError("The answer holds no JSON.")
    try:
        return json.loads(found[0])
    except json.JSONDecodeError as e:
        raise ValueError(f"The JSON is broken: {e}.") from None


def scene(writer, wish, old=None, tries=6):
    """A checked scene form for a sentence, or a changed copy of an old one. Also returns the mistakes on the way."""
    example = json.loads((DATA / "example.json").read_text())
    # Some servers ignore the schema that comes with the request, so the text holds it too.
    guide = (DATA / "scene_guide.md").read_text() + json.dumps(example)
    guide += "\n\nThe JSON must follow this schema:\n" + json.dumps(form.WRITTEN)
    ask = f"Request: {json.dumps(wish)}"
    kept = {}
    if old:
        kept = {k: old[k] for k in ("cameras", "seed") if k in old}
        current = {k: v for k, v in old.items() if k not in kept}
        ask = f"The scene now:\n{json.dumps(current)}\n\nChange only this, and keep the rest: {json.dumps(wish)}"

    def read(answer):
        new = {**_json(answer), **kept}
        form.build(new)
        return new

    messages = [{"role": "system", "content": guide}, {"role": "user", "content": ask}]
    return _until_right(writer, messages, read, tries, form.WRITTEN)


def prompt(writer, built, camera, wish="", tries=6):
    """The text that tells Cosmos what one camera sees."""
    rules = (DATA / "constitution.md").read_text()
    ask = f"FACTS\n{facts.describe(built, camera)}\n\nLOOK\n{json.dumps(built.form['look'])}"
    if wish:
        ask += f"\nThe person asked for: {json.dumps(wish)}"

    def read(answer):
        wrong = facts.problems(answer, built, camera)
        if wrong:
            raise SceneError(" ".join(wrong))
        return answer

    return _until_right(writer, [{"role": "system", "content": rules}, {"role": "user", "content": ask}], read, tries)
