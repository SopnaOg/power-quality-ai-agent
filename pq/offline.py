"""Offline, rule-based answer: no internet and no API key needed.

It calls the same tools as the LLM agent (so the tool trace still appears in the UI)
and fills a fixed template. Every number is tagged with the tool it came from,
exactly the rule the LLM has to follow.
"""


def _evidence(m, c):
    return (
        f"- Classifier says **{c['label']}** with confidence {c['confidence']:.2f} [classify_disturbance]; "
        f"runner-up {c['top3'][1]['label']} at {c['top3'][1]['probability']:.2f} [classify_disturbance]\n"
        f"- Cycle RMS from {m['min_rms_pu']:.3f} to {m['max_rms_pu']:.3f} pu [measure_signal]\n"
        f"- THD {m['thd_percent']:.3f} % and dominant harmonic order "
        f"{m['dominant_harmonic_order']:.0f} [measure_signal]\n"
        f"- Largest sample jump {m['max_sample_jump_pu']:.3f} pu, crest factor {m['crest_factor']:.3f}, "
        f"high-frequency energy ratio {m['hf_energy_ratio']:.3f} [measure_signal]"
    )


def _limits(cmp):
    outside = [ch for ch in cmp["checks"] if ch["status"] == "outside"]
    if not outside:
        return "- All checks are within the approximate limits [compare_to_limits]"
    return "\n".join(f"- {ch['check']}: measured {ch['measured']}, limit {ch['limit']} "
                     f"(outside) [compare_to_limits]" for ch in outside)


def _notes(hits, field):
    """Pick the first snippet that talks about `field` (Causes / Fixes)."""
    for hit in hits:
        if hit["snippet"].startswith(f"**{field}:**"):
            return hit["snippet"].split(":**", 1)[1].strip() + f" ({hit['file']})"
    return "No matching note found."


def offline_answer(question, toolbox):
    """Build a markdown answer from tool results only."""
    m = toolbox.run("measure_signal")
    c = toolbox.run("classify_disturbance")
    cmp = toolbox.run("compare_to_limits")
    label = c["label"]
    if label == "Normal":
        causes, fixes = "No disturbance detected in this window.", "None needed; keep monitoring."
    else:
        causes_hits = toolbox.run("search_notes", {"query": f"{label} causes"})["results"]
        fixes_hits = toolbox.run("search_notes", {"query": f"{label} fixes"})["results"]
        causes, fixes = _notes(causes_hits, "Causes"), _notes(fixes_hits, "Fixes")
    return (
        f"**What happened:** most likely **{label}**.\n\n"
        f"**Evidence:**\n{_evidence(m, c)}\n\n"
        f"**Limits (approximate summaries of IEEE 1159 / IEEE 519):**\n{_limits(cmp)}\n\n"
        f"**Likely causes:** {causes}\n\n"
        f"**Suggested fix:** {fixes}\n\n"
        f"_Offline rule-based answer. It follows a fixed template and ignores the wording of the question._"
    )
