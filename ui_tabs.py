"""One function per tab. app.py decides what goes in the sidebar and calls these."""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from pq.agent import answer_question
from pq.evaluate import most_confused
from pq.features import FEATURE_HELP, FEATURE_NAMES, extract_features, harmonic_spectrum
from pq.limits import compare_to_limits
from pq.model import CHART_FILES, MODEL_DIR, classify
from pq.report import build_report
from pq.signals import FS
from pq.tools import ToolBox
from pq.upload import estimate_frequency, prepare_upload

SAMPLE_CSV = Path(__file__).resolve().parent / "samples" / "sample_sag_harmonics.csv"


# ----------------------------------------------------------- shared pieces
def show_waveform(v):
    time_ms = np.arange(len(v)) / FS * 1000
    st.line_chart(pd.DataFrame({"time (ms)": time_ms, "voltage (pu)": v}),
                  x="time (ms)", y="voltage (pu)", height=250)


def show_analysis(v, bundle, bus_kv):
    """Measure -> classify -> limits. Used by both the Simulate and the Upload tab."""
    st.markdown("**Measure (signal processing)**")
    f = extract_features(v)
    cols = st.columns(4)
    for i, name in enumerate(FEATURE_NAMES):            # driven by the single feature list
        cols[i % 4].metric(name, f"{f[name]:.3f}", help=FEATURE_HELP[name])
    with st.expander("Harmonic spectrum (orders 2-25, % of fundamental)"):
        h = harmonic_spectrum(v)[1:25] * 100
        st.bar_chart(pd.DataFrame({"order": range(2, 26), "% of fundamental": h}),
                     x="order", y="% of fundamental", height=200)

    st.markdown("**Classify (machine learning)**")
    r = classify(bundle, v)
    st.success(f"{r['label']} - confidence {r['confidence']:.0%}")
    st.caption("Runners-up: " + ", ".join(f"{c['label']} {c['probability']:.0%}" for c in r["top3"][1:]))

    st.markdown(f"**Compare to approximate limits** (bus {bus_kv} kV)")
    cmp = compare_to_limits(v, bus_kv)
    st.dataframe(pd.DataFrame(cmp["checks"]).drop(columns="source"), hide_index=True)
    st.caption(cmp["note"])


# ---------------------------------------------------------------- tabs
def render_simulate(v, description, bundle, bus_kv):
    st.subheader(description)
    show_waveform(v)
    show_analysis(v, bundle, bus_kv)


def render_upload(bundle, bus_kv):
    st.write("Upload a CSV with one column of voltage samples. The app resamples it to "
             f"{FS} Hz and cuts it into 10-cycle windows, the same length the model was trained on.")
    st.download_button("Download a sample CSV (sag + harmonics, 10 kHz)", SAMPLE_CSV.read_bytes(),
                       file_name=SAMPLE_CSV.name, mime="text/csv", key="sample_csv")
    file = st.file_uploader("Voltage CSV", type="csv", key="upload_csv")
    c1, c2 = st.columns(2)
    fs_in = c1.number_input("Sampling rate (Hz)", 500, 1_000_000, 10_000, key="upload_fs")
    units = c2.radio("Values are in", ["per-unit", "volts"], horizontal=True, key="upload_units")
    nominal = c2.number_input("Nominal RMS voltage (V)", 1.0, 1e6, 230.0, key="upload_nominal") \
        if units == "volts" else None
    if file is None:
        st.info("No file yet. Try the sample CSV above.")
        return
    try:
        wins = prepare_upload(file, fs_in, nominal)
    except Exception as e:  # noqa: BLE001 - show any parsing problem to the user
        st.error(f"Could not use this file: {e}")
        return
    idx = st.slider("Window", 1, len(wins), 1, key="upload_window") - 1 if len(wins) > 1 else 0
    v = wins[idx]
    f_est = estimate_frequency(v)
    if abs(f_est - 50) > 2:
        st.warning(f"The strongest frequency is {f_est:.1f} Hz, not 50 Hz. "
                   "Check the sampling rate you entered.")
    st.session_state["uploaded"] = (v, f"Uploaded {file.name}, window {idx + 1} of {len(wins)}")
    show_waveform(v)
    show_analysis(v, bundle, bus_kv)


def render_model_quality(results):
    st.write(f"Held-out test set: {results['n_test']} synthetic signals, "
             f"{len(results['classes'])} classes.")
    cols = st.columns(len(results["models"]))
    for col, (name, r) in zip(cols, results["models"].items(), strict=True):
        col.metric(f"{name} accuracy", f"{r['accuracy']:.1%}")
    st.caption("Near-perfect accuracy on clean synthetic data is a warning sign, not a success: "
               "real feeders are messier. The noise chart shows where the models break.")

    st.markdown("**Accuracy versus noise level**")
    st.image(str(MODEL_DIR / CHART_FILES["noise"]))
    with st.expander("Table view"):
        st.dataframe(results["noise_sweep"].pivot(index="noise_pu", columns="model",
                                                  values="accuracy").round(3))

    name = st.radio("Model", list(results["models"]), horizontal=True, key="mq_model")
    r = results["models"][name]
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Confusion matrix** (rows = true, columns = predicted)")
        st.image(str(MODEL_DIR / CHART_FILES[name]))
    with right:
        st.markdown("**Most confused pairs**")
        pairs = most_confused(r["confusion"], results["classes"])
        lines = [f"- {true} taken for {pred}: {n}" for n, true, pred in pairs]
        st.write("\n".join(lines) or "No mistakes on this test set.")
        st.markdown("**Feature importances** (random forest)")
        st.image(str(MODEL_DIR / CHART_FILES["importances"]))
    st.markdown("**Classification report**")
    st.dataframe(r["report"])


def _signal_choice(sim):
    """Pick the simulated signal, or the uploaded one if there is one."""
    options = {"Simulated signal (sidebar)": sim}
    if "uploaded" in st.session_state:
        options["Uploaded signal"] = st.session_state["uploaded"]
    choice = st.radio("Signal to analyse", list(options), horizontal=True, key="agent_source")
    return options[choice]


def _show_trace(result):
    st.markdown(f"**Tool-call trace** ({len(result['trace'])} calls, {result['steps']} LLM step(s))")
    if not result["trace"]:
        st.caption("No tools were called.")
    for i, step in enumerate(result["trace"], 1):
        with st.expander(f"{i}. {step['tool']}({step['input'] or ''})"):
            st.json(step["output"])


def _show_grounding(g):
    if g["ok"]:
        st.success(f"Grounding check passed: all {g['numbers_found']} numbers came from tool results "
                   "and are tagged with a tool name.")
        return
    if g["ungrounded"]:
        st.warning(f"Numbers not found in any tool result: {', '.join(g['ungrounded'])}")
    if g["uncited"]:
        st.warning(f"{len(g['uncited'])} sentence(s) contain a number without a [tool] tag.")


def render_agent(sim, bundle, bus_kv):
    v, description = _signal_choice(sim)
    st.caption(f"Analysing: {description}")
    question = st.text_input("Ask the agent", "What happened on this feeder and what should we do?",
                             key="agent_question")
    if st.button("Run agent", key="run_agent", type="primary"):
        with st.spinner("Agent is working..."):
            result = answer_question(question, ToolBox(v, bundle, bus_kv))
        st.session_state["agent_result"] = (result, question, description)
    if "agent_result" not in st.session_state:
        st.info("Press Run agent. Without an API key you get the offline rule-based answer.")
        return
    result, asked, desc = st.session_state["agent_result"]
    (st.info if result["mode"] == "llm" else st.warning)(result["notice"])
    left, right = st.columns([3, 2])
    with left:
        st.markdown(result["answer"])
        _show_grounding(result["grounding"])
    with right:
        _show_trace(result)
    st.download_button("Download incident report (.md)", build_report(result, asked, desc),
                       file_name="incident_report.md", mime="text/markdown", key="report_md")
