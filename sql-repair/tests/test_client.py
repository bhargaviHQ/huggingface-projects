import io
import json

from sql_repair import client
from sql_repair.client import ChatClient


def test_call_sends_the_conversation_and_reads_usage(monkeypatch):
    sent = {}

    def fake_urlopen(req, timeout):
        sent["url"], sent["body"], sent["timeout"] = req.full_url, json.loads(req.data), timeout
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "```sql\nSELECT 1\n```"}}],
                                      "usage": {"prompt_tokens": 120, "completion_tokens": 9}}).encode())

    monkeypatch.setattr(client.urllib.request, "urlopen", fake_urlopen)
    msgs = [{"role": "user", "content": "Q"}]
    reply = ChatClient("http://h:1/v1/", max_tokens=64, timeout_s=5)(msgs)
    assert reply.text == "```sql\nSELECT 1\n```" and (reply.prompt_tokens, reply.completion_tokens) == (120, 9)
    assert sent == {"url": "http://h:1/v1/chat/completions", "timeout": 5,
                    "body": {"model": "model", "messages": msgs, "temperature": 0.0, "max_tokens": 64}}


def test_extra_fields_are_sent():
    body = ChatClient(temperature=1.0, extra={"seed": 3, "top_k": 0}).body([])
    assert (body["temperature"], body["seed"], body["top_k"]) == (1.0, 3, 0)


def test_missing_usage_counts_as_zero(monkeypatch):
    monkeypatch.setattr(client.urllib.request, "urlopen",
                        lambda req, timeout: io.BytesIO(b'{"choices": [{"message": {"content": "x"}}]}'))
    assert ChatClient()([]).prompt_tokens == 0
