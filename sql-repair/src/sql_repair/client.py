"""A multi-turn chat call to an OpenAI-compatible endpoint (llama.cpp's llama-server on CPU), returning
the reply and the token counts the server reports, which the cost comparison needs."""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass


@dataclass(frozen=True)
class Reply:
    text: str
    prompt_tokens: int
    completion_tokens: int


class ChatClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8080/v1", max_tokens: int = 256,
                 temperature: float = 0.0, timeout_s: float = 120.0,
                 extra: dict | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.max_tokens, self.temperature, self.timeout_s = max_tokens, temperature, timeout_s
        self.extra = extra or {}  # more request fields, such as top_p or seed

    def body(self, messages: list[dict]) -> dict:
        return {"model": "model", "messages": messages, "temperature": self.temperature,
                "max_tokens": self.max_tokens, **self.extra}

    def __call__(self, messages: list[dict]) -> Reply:
        req = urllib.request.Request(self.url, json.dumps(self.body(messages)).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.load(resp)
        usage = data.get("usage") or {}
        return Reply(data["choices"][0]["message"]["content"], usage.get("prompt_tokens", 0),
                     usage.get("completion_tokens", 0))
