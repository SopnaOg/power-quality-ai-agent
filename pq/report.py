"""Markdown incident report: what the agent said, plus the raw evidence behind it."""
import json
from datetime import datetime


def _measurements_table(measure_output):
    rows = "\n".join(f"| {k} | {v} |" for k, v in measure_output.items())
    return "| Feature | Value |\n|---|---|\n" + rows


def _limits_table(compare_output):
    rows = "\n".join(f"| {c['check']} | {c['measured']} | {c['limit']} | {c['status']} |"
                     for c in compare_output["checks"])
    return "| Check | Measured | Limit | Status |\n|---|---|---|---|\n" + rows


def _first_output(trace, tool):
    return next((step["output"] for step in trace if step["tool"] == tool), None)


def build_report(result, question, source_description):
    """Return the incident report as a markdown string.

    result is the dict from agent.answer_question(); source_description says where the signal came from.
    """
    trace = result["trace"]
    parts = [
        "# Power quality incident report",
        f"- Generated: {datetime.now():%Y-%m-%d %H:%M}",
        f"- Signal: {source_description}",
        f"- Answer mode: {result['mode']} ({result['notice']})",
        f"- Question: {question}",
        "",
        "## Answer",
        result["answer"],
    ]
    measured = _first_output(trace, "measure_signal")
    if measured:
        parts += ["", "## Measurements [measure_signal]", _measurements_table(measured)]
    compared = _first_output(trace, "compare_to_limits")
    if compared:
        parts += ["", "## Limit checks [compare_to_limits] (approximate)", _limits_table(compared)]
    g = result["grounding"]
    parts += ["", "## Grounding check",
              f"- Numbers in answer: {g['numbers_found']}",
              f"- Not found in any tool result: {g['ungrounded'] or 'none'}",
              f"- Sentences with a number but no tool tag: {len(g['uncited'])}"]
    parts += ["", "## Tool trace"]
    for i, step in enumerate(trace, 1):
        parts.append(f"{i}. `{step['tool']}({json.dumps(step['input'])})`")
    parts += ["", "---",
              "_Synthetic teaching data. Limits are approximate summaries, not the standards' text. "
              "Any switching action needs approval by a human operator._"]
    return "\n".join(parts)
