"""Test doubles for Ollama and the prediction API, built on ``httpx.MockTransport``.

They speak the real wire formats (Ollama ``/api/chat`` with ``tool_calls``,
FastAPI ``/predict``), so the agent's HTTP clients are exercised for real.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from typing import Any

import httpx

SETOSA = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
VIRGINICA = {"sepal_length": 6.5, "sepal_width": 3.0, "petal_length": 5.5, "petal_width": 2.0}
SETOSA_MESSAGE = (
    "Can you classify this iris? Sepal length 5.1 cm, sepal width 3.5 cm, "
    "petal length 1.4 cm and petal width 0.2 cm."
)
VIRGINICA_MESSAGE = "Which species is this flower: 6.5, 3.0, 5.5, 2.0?"


def tool_call(name: str = "predict_iris_species", arguments: Any = None, **kwargs: Any) -> dict[str, Any]:
    """An Ollama assistant message that requests one tool call."""
    args = arguments if arguments is not None else kwargs
    return {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}


def text(content: str) -> dict[str, Any]:
    """An Ollama assistant message with plain text."""
    return {"role": "assistant", "content": content}


class FakeOllama:
    """Scripted Ollama server.

    ``replies`` are consumed one per ``/api/chat`` request. Each item may be an
    assistant message dict, an ``httpx.Response``, an exception to raise, or a
    callable taking the request payload and returning one of those.
    """

    def __init__(
        self,
        replies: Iterable[Any] = (),
        *,
        capabilities: Iterable[str] | None = ("completion", "tools", "thinking"),
        models: Iterable[str] = ("qwen3:1.7b",),
        show_error: Exception | httpx.Response | None = None,
        tags_error: Exception | None = None,
    ) -> None:
        self.replies = list(replies)
        self.capabilities = list(capabilities) if capabilities is not None else None
        self.models = list(models)
        self.show_error = show_error
        self.tags_error = tags_error
        self.chat_requests: list[dict[str, Any]] = []
        self.paths: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.paths.append(path)
        if path == "/api/tags":
            if self.tags_error:
                raise self.tags_error
            return httpx.Response(200, json={"models": [{"name": m, "digest": "abc"} for m in self.models]})
        if path == "/api/show":
            if isinstance(self.show_error, Exception):
                raise self.show_error
            if isinstance(self.show_error, httpx.Response):
                return self.show_error
            body: dict[str, Any] = {"template": "{{ .Prompt }}"}
            if self.capabilities is not None:
                body["capabilities"] = self.capabilities
            return httpx.Response(200, json=body)
        if path == "/api/chat":
            payload = json.loads(request.content)
            self.chat_requests.append(payload)
            if not self.replies:
                raise AssertionError("FakeOllama: unexpected extra /api/chat request")
            item = self.replies.pop(0)
            if callable(item):
                item = item(payload)
            if isinstance(item, Exception):
                raise item
            if isinstance(item, httpx.Response):
                return item
            return httpx.Response(200, json={"model": payload["model"], "message": item, "done": True,
                                             "done_reason": "stop", "eval_count": 7})
        return httpx.Response(404, text="404 page not found")


class FakePredictionAPI:
    """Fake ``/predict`` that answers like Role 1's API (or fails on purpose)."""

    def __init__(self, response: Callable[[dict], httpx.Response] | httpx.Response | Exception | None = None) -> None:
        self.response = response
        self.requests: list[httpx.Request] = []

    @property
    def predict_calls(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests if r.url.path == "/predict"]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "healthy", "model_loaded": True})
        if request.url.path != "/predict":
            return httpx.Response(404, json={"detail": "Not Found"})
        body = json.loads(request.content)
        if isinstance(self.response, Exception):
            raise self.response
        if isinstance(self.response, httpx.Response):
            return self.response
        if callable(self.response):
            return self.response(body)
        # Default: a tiny rule that mimics the real model on the classic examples.
        if body["petal_length"] < 2.5:
            return httpx.Response(200, json={"prediction": 0, "class_name": "setosa"})
        if body["petal_width"] < 1.75:
            return httpx.Response(200, json={"prediction": 1, "class_name": "versicolor"})
        return httpx.Response(200, json={"prediction": 2, "class_name": "virginica"})
