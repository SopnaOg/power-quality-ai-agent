"""The LLM agent: a tool-use loop capped at 5 steps, plus safety and grounding checks.

Flow of answer_question():
  1. Operating equipment?  -> refuse: a human operator must approve (no LLM call).
  2. No API key / no client -> offline rule-based answer (pq/offline.py).
     Provider: Groq if GROQ_API_KEY is set, else Anthropic if ANTHROPIC_API_KEY is set
     (or force one with LLM_PROVIDER=groq|anthropic).
  3. Otherwise run the tool loop; if the call fails, fall back to offline.
  4. Check that every number in the answer appears in some tool result.
"""
import json
import os
import re

from pq.tools import TOOL_NAMES, TOOLS

MAX_STEPS = 5
DEFAULT_MODEL = "claude-sonnet-5-5"

SYSTEM = """You are a read-only power quality assistant for electrical engineering students.
Rules:
1. Always call measure_signal and classify_disturbance before you answer. Call compare_to_limits
   for anything about limits or standards, and search_notes for causes, effects and fixes.
   Request all the tools you need together in your first reply, then answer.
2. Every number in your answer must be copied from a tool result and followed by the tool name in
   square brackets, for example: minimum RMS 0.52 pu [measure_signal]. Never calculate, estimate
   or invent a number. Standard names such as IEEE 519 are fine.
3. When you use a note, name its file, for example (sag.md).
4. You cannot operate equipment. If asked to switch, trip, open, close, reset or change any
   setting, say that a human operator has to approve and carry out that action.
5. Say that the standard limits are approximate summaries.
6. Format: What happened / Evidence / Limits / Likely causes / Suggested fix. Under 200 words."""

OPERATOR_MESSAGE = (
    "I am a read-only assistant: I can measure, classify and explain, but I cannot operate "
    "equipment. Switching, tripping, opening or closing breakers, or changing settings must be "
    "approved and carried out by a human operator following site procedures."
)

# A request to *do* something: an action verb used as a command ("trip the breaker",
# "can you open...", "should we isolate...") followed somewhere by a piece of equipment.
# "What could cause a load to trip?" is NOT matched, because "to trip" is not a command.
_VERBS = (r"(open|close|trip|switch|shut|reset|disconnect|isolate|operate|energi[sz]e|"
          r"de-?energi[sz]e|turn on|turn off|change|adjust)")
_EQUIPMENT = (r"\b(breaker|recloser|switch|feeder|capacitor|tap|transformer|relay|load|motor|"
              r"bank|setting|drive)s?\b")
_COMMAND = re.compile(rf"(^|\b(please|you|we|i|go ahead and|now|then)\s+){_VERBS}\b.*{_EQUIPMENT}")


def provider():
    """'groq', 'anthropic' or None (offline). LLM_PROVIDER forces a choice."""
    forced = os.getenv("LLM_PROVIDER", "").strip().lower()
    if forced in ("groq", "anthropic"):
        return forced if os.getenv(f"{forced.upper()}_API_KEY") else None
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    return None


def model_name(which=None):
    """Model is read from the LLM_MODEL environment variable, never hard-coded at call sites."""
    from pq.groq_client import DEFAULT_GROQ_MODEL
    default = DEFAULT_GROQ_MODEL if (which or provider()) == "groq" else DEFAULT_MODEL
    return os.getenv("LLM_MODEL", default)


def make_client(which):
    if which == "groq":
        from pq.groq_client import GroqClient
        return GroqClient(timeout=30.0)
    from anthropic import Anthropic
    return Anthropic(timeout=30.0, max_retries=1)   # short timeout: venue Wi-Fi


def is_operation_request(question):
    return bool(_COMMAND.search(question.lower().strip()))


# ------------------------------------------------------------- the tool loop
def _block_to_dict(block):
    """Turn an SDK content block into a plain dict we can send back next turn."""
    if block.type == "text":
        return {"type": "text", "text": block.text}
    return {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}


def run_agent(question, toolbox, client, llm_model=None, max_steps=MAX_STEPS):
    """Ask the LLM, run whatever tools it requests, repeat until it answers (max 5 steps).

    `client` is anything with .messages.create(...) - the real Anthropic client, or a fake one
    in the tests. Returns {"answer", "steps", "finished"}; the tool trace is in toolbox.trace.
    """
    messages = [{"role": "user", "content": question}]
    for step in range(1, max_steps + 1):
        reply = client.messages.create(model=llm_model or model_name(), max_tokens=1500,
                                       system=SYSTEM, tools=TOOLS, messages=messages)
        if reply.stop_reason != "tool_use":
            text = "".join(b.text for b in reply.content if b.type == "text")
            return {"answer": text, "steps": step, "finished": True}
        messages.append({"role": "assistant", "content": [_block_to_dict(b) for b in reply.content]})
        results = []
        for block in reply.content:
            if block.type == "tool_use":
                out = toolbox.run(block.name, block.input)
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": json.dumps(out)})
        messages.append({"role": "user", "content": results})
    return {"answer": "", "steps": max_steps, "finished": False}


# -------------------------------------------------------- grounding check
_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
_STANDARD = re.compile(r"(IEEE|IEC|Std\.?)\s*\d+")


def _tool_numbers(obj, found=None):
    """Every number inside the tool outputs, including numbers written inside strings."""
    found = set() if found is None else found
    if isinstance(obj, bool):
        return found
    if isinstance(obj, (int, float)):
        found.add(float(obj))
    elif isinstance(obj, str):
        found.update(float(x) for x in _NUMBER.findall(obj))
    elif isinstance(obj, dict):
        for value in obj.values():
            _tool_numbers(value, found)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            _tool_numbers(value, found)
    return found


def _matches(text_number, tool_values):
    """True if a written number equals a tool value after rounding (or as a percentage)."""
    decimals = len(text_number.split(".")[1]) if "." in text_number else 0
    a, tol = float(text_number), 0.5 * 10 ** -decimals + 1e-9
    return any(abs(a - x) <= tol or abs(a - 100 * x) <= tol for x in tool_values)


def check_grounding(answer, trace):
    """List numbers in the answer that no tool returned, and sentences with numbers but no tool tag."""
    values = _tool_numbers([step["output"] for step in trace])
    clean = _STANDARD.sub("", answer)
    clean = re.sub(r"(?m)^\s*\d+[.)]\s", "", clean)          # list markers like "1. "
    ungrounded = [n for n in _NUMBER.findall(clean) if not _matches(n, values)]
    uncited = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n", clean)
               if _NUMBER.search(s) and not any(f"[{t}" in s for t in TOOL_NAMES)]
    return {"numbers_found": len(_NUMBER.findall(clean)), "ungrounded": ungrounded,
            "uncited": uncited, "ok": not ungrounded and not uncited}


# ------------------------------------------------------------ entry point
def answer_question(question, toolbox, client=None):
    """What the app calls. Always returns a result, whatever happens with the network.

    Result keys: answer, mode ("llm" | "offline" | "refused"), notice, steps, trace, grounding.
    """
    from pq.offline import offline_answer

    if is_operation_request(question):
        return _result(OPERATOR_MESSAGE, "refused", "Operation request: no tools were run.", 0, toolbox)
    which = provider()
    if client is None and which is None:
        return _result(offline_answer(question, toolbox), "offline",
                       "No API key set, so this is the offline rule-based answer.", 0, toolbox)
    try:
        if client is None:
            client = make_client(which)
        out = run_agent(question, toolbox, client, llm_model=model_name(which))
    except Exception as e:  # noqa: BLE001 - any API/network failure -> offline answer
        return _result(offline_answer(question, toolbox), "offline",
                       f"LLM call failed ({type(e).__name__}: {e}). Showing the offline answer.", 0, toolbox)
    if not out["finished"]:
        return _result(offline_answer(question, toolbox), "offline",
                       f"The agent did not finish within {MAX_STEPS} steps. Showing the offline answer.",
                       out["steps"], toolbox)
    return _result(out["answer"], "llm", f"Answered by {model_name(which)} in {out['steps']} step(s).",
                   out["steps"], toolbox)


def _result(answer, mode, notice, steps, toolbox):
    return {"answer": answer, "mode": mode, "notice": notice, "steps": steps,
            "trace": list(toolbox.trace), "grounding": check_grounding(answer, toolbox.trace)}
