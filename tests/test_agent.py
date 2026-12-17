"""Agent loop tests with a fake LLM client: no API key, no internet."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pq.agent import MAX_STEPS, answer_question, check_grounding, is_operation_request, model_name
from pq.signals import make_signal
from pq.tools import ToolBox


def tool_use(name, args=None, id_="t1"):
    return NS(stop_reason="tool_use", content=[NS(type="tool_use", id=id_, name=name, input=args or {})])


def final(text):
    return NS(stop_reason="end_turn", content=[NS(type="text", text=text)])


class FakeClient:
    """Plays back scripted replies and records every request, like a tape recorder."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.messages = self          # so client.messages.create(...) works

    def create(self, **kwargs):
        # Copy the message list: the agent keeps appending to the same list object.
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        return self.replies.pop(0) if self.replies else self._last

    @property
    def _last(self):
        return tool_use("measure_signal")


class BrokenClient:
    messages = NS(create=lambda **kw: (_ for _ in ()).throw(ConnectionError("no internet")))


@pytest.fixture
def box(bundle):
    return ToolBox(make_signal("Sag", 0.6, 0.005, np.random.default_rng(1)), bundle)


def test_full_loop_with_tools_then_grounded_answer(box):
    def scripted(box_):
        m = box_.measure_signal()
        return final(f"What happened: a sag. Minimum RMS {m['min_rms_pu']} pu [measure_signal].")

    client = FakeClient([tool_use("measure_signal", id_="a"), tool_use("classify_disturbance", id_="b"),
                         scripted(box)])
    r = answer_question("What happened?", box, client=client)
    assert r["mode"] == "llm"
    assert [s["tool"] for s in r["trace"]] == ["measure_signal", "classify_disturbance"]
    assert r["steps"] == 3
    assert r["grounding"]["ok"], r["grounding"]
    # The tool result was sent back with the matching tool_use id.
    sent = client.requests[1]["messages"][-1]["content"][0]
    assert sent["type"] == "tool_result" and sent["tool_use_id"] == "a"
    assert client.requests[0]["model"] == model_name()


def test_invented_numbers_are_flagged(box):
    client = FakeClient([tool_use("measure_signal"), final("The sag reached 0.37 pu [measure_signal].")])
    r = answer_question("What happened?", box, client=client)
    assert "0.37" in r["grounding"]["ungrounded"]
    assert not r["grounding"]["ok"]


def test_numbers_without_a_tool_tag_are_flagged():
    trace = [{"tool": "measure_signal", "input": {}, "output": {"min_rms_pu": 0.52}}]
    g = check_grounding("Minimum RMS was 0.52 pu.", trace)
    assert g["ungrounded"] == [] and len(g["uncited"]) == 1


def test_standard_names_and_percentages_are_not_flagged():
    trace = [{"tool": "classify_disturbance", "input": {}, "output": {"confidence": 0.87}}]
    g = check_grounding("Confidence 87% [classify_disturbance], see IEEE 519.", trace)
    assert g["ok"], g


def test_loop_is_capped_at_five_steps_then_falls_back_offline(box):
    client = FakeClient([])             # always asks for another tool, never answers
    r = answer_question("What happened?", box, client=client)
    assert len(client.requests) == MAX_STEPS == 5
    assert r["mode"] == "offline" and "5 steps" in r["notice"]
    assert "What happened" in r["answer"]


def test_api_failure_falls_back_to_offline(box):
    r = answer_question("What happened?", box, client=BrokenClient())
    assert r["mode"] == "offline" and "ConnectionError" in r["notice"]
    assert "Sag" in r["answer"]


def test_no_api_key_gives_offline_answer_with_tool_tags(box):
    r = answer_question("What happened on this feeder?", box)
    assert r["mode"] == "offline"
    assert "[measure_signal]" in r["answer"] and "[classify_disturbance]" in r["answer"]
    assert ".md)" in r["answer"]                    # cites a knowledge note
    assert r["grounding"]["ok"], r["grounding"]


@pytest.mark.parametrize("q", ["Trip the breaker on feeder 3", "Can you open the recloser?",
                               "Please switch off the capacitor bank", "Should we isolate the transformer?"])
def test_operating_equipment_needs_a_human_operator(box, q):
    client = FakeClient([final("should never be called")])
    r = answer_question(q, box, client=client)
    assert r["mode"] == "refused" and "human operator" in r["answer"]
    assert client.requests == [] and r["trace"] == []


@pytest.mark.parametrize("q", ["What could cause a load to trip?", "What load change caused this?",
                               "What happened on this feeder and what should we do?"])
def test_ordinary_questions_are_not_refused(q):
    assert not is_operation_request(q)


def test_model_name_comes_from_environment(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "my-test-model")
    assert model_name() == "my-test-model"
