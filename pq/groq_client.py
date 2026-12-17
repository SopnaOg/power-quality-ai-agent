"""A tiny Groq client that looks like the Anthropic client to the agent loop.

Groq serves an OpenAI-style chat API. run_agent() speaks Anthropic-style messages
(content blocks, tool_use / tool_result), so this class translates both ways:

    client.messages.create(model, max_tokens, system, tools, messages) -> reply
    reply.stop_reason  ("tool_use" or "end_turn")
    reply.content      [Block(type="text", text=...), Block(type="tool_use", id, name, input)]

It uses only the standard library (urllib), so no extra package is needed.
The key is read from GROQ_API_KEY and is never logged or put in error messages.
"""
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


@dataclass
class Block:
    type: str
    text: str = ""
    id: str = ""
    name: str = ""
    input: dict = field(default_factory=dict)


@dataclass
class Reply:
    stop_reason: str
    content: list


# ------------------------------------------------------- Anthropic -> OpenAI
def to_openai_tools(tools):
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["input_schema"]}} for t in tools]


def _assistant_message(blocks):
    text = "".join(b["text"] for b in blocks if b["type"] == "text")
    calls = [{"id": b["id"], "type": "function",
              "function": {"name": b["name"], "arguments": json.dumps(b["input"])}}
             for b in blocks if b["type"] == "tool_use"]
    msg = {"role": "assistant", "content": text or None}
    if calls:
        msg["tool_calls"] = calls
    return msg


def to_openai_messages(system, messages):
    out = [{"role": "system", "content": system}]
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            out.append({"role": m["role"], "content": content})
        elif m["role"] == "assistant":
            out.append(_assistant_message(content))
        else:   # a user turn holding tool results
            out.extend({"role": "tool", "tool_call_id": b["tool_use_id"], "content": b["content"]}
                       for b in content if b["type"] == "tool_result")
    return out


# ------------------------------------------------------- OpenAI -> Anthropic
def _parse_arguments(raw):
    try:
        args = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return args if isinstance(args, dict) else {}


def to_reply(data):
    msg = data["choices"][0]["message"]
    # gpt-oss models cite as 【tool】; the app's grounding check expects [tool].
    text = (msg.get("content") or "").replace("\u3010", "[").replace("\u3011", "]")
    blocks = [Block(type="text", text=text)] if text else []
    for call in msg.get("tool_calls") or []:
        blocks.append(Block(type="tool_use", id=call["id"], name=call["function"]["name"],
                            input=_parse_arguments(call["function"].get("arguments"))))
    has_tools = any(b.type == "tool_use" for b in blocks)
    return Reply(stop_reason="tool_use" if has_tools else "end_turn", content=blocks)


# ------------------------------------------------------------------ client
class _Messages:
    def __init__(self, client):
        self._client = client

    def create(self, model, max_tokens, system, tools, messages):
        body = {"model": model, "max_tokens": max_tokens, "temperature": 0,
                "messages": to_openai_messages(system, messages), "tools": to_openai_tools(tools)}
        return to_reply(self._client.post(body))


class GroqClient:
    def __init__(self, api_key=None, timeout=30.0):
        self._key = api_key or os.getenv("GROQ_API_KEY", "")
        if not self._key:
            raise ValueError("GROQ_API_KEY is not set")
        self.timeout = timeout
        self.messages = _Messages(self)

    def post(self, body, retry=True):
        req = urllib.request.Request(
            GROQ_URL, data=json.dumps(body).encode(), method="POST",
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json",
                     "User-Agent": "pq-demo/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            wait = _retry_after(e)
            if retry and e.code == 429 and wait is not None and wait <= 10:
                time.sleep(wait)               # rate limit: wait once, then retry
                return self.post(body, retry=False)
            raise RuntimeError(f"Groq API returned HTTP {e.code}: {_error_message(e)}") from None


def _retry_after(err):
    try:
        return float(err.headers.get("retry-after"))
    except (TypeError, ValueError):
        return None


def _error_message(err):
    """Groq's own error text, shortened, without the organization id."""
    raw = err.read().decode(errors="replace")
    try:
        msg = json.loads(raw)["error"]["message"]
    except (ValueError, KeyError, TypeError):
        msg = raw
    return re.sub(r" in organization `[^`]*`", "", msg)[:200]
