"""Groq provider: message translation, the agent loop over Groq, provider choice and .env loading."""
import json

import pytest

from pq import agent
from pq.env import load_dotenv
from pq.groq_client import GroqClient, to_openai_messages, to_reply
from pq.signals import make_signal
from pq.tools import ToolBox


def _tool_call_response(call_id, name, args="{}"):
    return {"choices": [{"finish_reason": "tool_calls", "message": {
        "content": None, "tool_calls": [{"id": call_id, "type": "function",
                                         "function": {"name": name, "arguments": args}}]}}]}


def _text_response(text):
    return {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}


class FakeGroq(GroqClient):
    """A GroqClient whose HTTP post returns scripted OpenAI-style responses."""

    def __init__(self, responses):
        super().__init__(api_key="test-key")
        self.responses, self.bodies = list(responses), []

    def post(self, body):
        self.bodies.append(json.loads(json.dumps(body)))
        return self.responses.pop(0)


def test_translation_round_trip():
    messages = [
        {"role": "user", "content": "What happened?"},
        {"role": "assistant", "content": [
            {"type": "text", "text": "Checking."},
            {"type": "tool_use", "id": "c1", "name": "measure_signal", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "{\"a\": 1}"}]},
    ]
    out = to_openai_messages("SYS", messages)
    assert [m["role"] for m in out] == ["system", "user", "assistant", "tool"]
    assert out[2]["tool_calls"][0]["function"]["name"] == "measure_signal"
    assert out[3] == {"role": "tool", "tool_call_id": "c1", "content": "{\"a\": 1}"}


def test_reply_parsing_handles_bad_arguments():
    reply = to_reply(_tool_call_response("c9", "search_notes", args="not json"))
    assert reply.stop_reason == "tool_use"
    assert reply.content[0].input == {}
    assert to_reply(_text_response("done")).stop_reason == "end_turn"


def test_agent_loop_runs_over_groq(bundle):
    box = ToolBox(make_signal("Sag", severity=0.5), bundle)
    fake = FakeGroq([_tool_call_response("c1", "measure_signal"),
                     _tool_call_response("c2", "classify_disturbance"),
                     _text_response("Done [measure_signal].")])
    out = agent.run_agent("What happened?", box, fake, llm_model="m")
    assert out["finished"] and out["steps"] == 3
    assert [t["tool"] for t in box.trace] == ["measure_signal", "classify_disturbance"]
    last = fake.bodies[-1]
    assert last["model"] == "m" and last["tools"][0]["type"] == "function"
    assert [m["role"] for m in last["messages"]][-2:] == ["assistant", "tool"]


def test_provider_choice(monkeypatch):
    assert agent.provider() is None
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a")
    assert agent.provider() == "anthropic"
    monkeypatch.setenv("GROQ_API_KEY", "g")
    assert agent.provider() == "groq"
    assert agent.model_name() == "openai/gpt-oss-120b"
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    assert agent.provider() == "anthropic"
    assert agent.model_name() == agent.DEFAULT_MODEL


def test_groq_failure_falls_back_offline(bundle, monkeypatch):
    class Broken(GroqClient):
        def post(self, body):
            raise RuntimeError("Groq API returned HTTP 401: invalid key")

    monkeypatch.setenv("GROQ_API_KEY", "bad")
    monkeypatch.setattr(agent, "make_client", lambda which: Broken())
    out = agent.answer_question("What happened?", ToolBox(make_signal("Sag"), bundle))
    assert out["mode"] == "offline" and "401" in out["notice"]


def test_groq_client_needs_a_key():
    with pytest.raises(ValueError):
        GroqClient()


def test_dotenv_loading(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("# comment\nGROQ_API_KEY=\"abc\"\nLLM_MODEL=\nLLM_PROVIDER=groq\n")
    load_dotenv(f)                       # skipped: conftest sets PQ_SKIP_DOTENV
    assert "GROQ_API_KEY" not in __import__("os").environ
    monkeypatch.delenv("PQ_SKIP_DOTENV")
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")   # already set -> not overridden
    load_dotenv(f)
    import os
    assert os.environ["GROQ_API_KEY"] == "abc"
    assert os.environ["LLM_PROVIDER"] == "anthropic"
    assert "LLM_MODEL" not in os.environ   # empty values are ignored
    monkeypatch.delenv("GROQ_API_KEY")




def test_rate_limit_retries_once_and_hides_org(monkeypatch):
    import io
    import urllib.error

    from pq import groq_client

    calls = []

    def fake_urlopen(req, timeout):
        calls.append(1)
        body = b'{"error": {"message": "Rate limit reached in organization `org_123` on tokens"}}'
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many", {"retry-after": "0"}, io.BytesIO(body))

    monkeypatch.setattr(groq_client.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError) as err:
        GroqClient(api_key="k").post({})
    assert len(calls) == 2                      # one retry, then give up
    assert "org_123" not in str(err.value) and "429" in str(err.value)


def test_gpt_oss_citation_brackets_are_normalised():
    reply = to_reply(_text_response("RMS 0.52 pu 【measure_signal】."))
    assert reply.content[0].text == "RMS 0.52 pu [measure_signal]."
