"""Smart Grid Power Quality Assistant - run with:  streamlit run app.py

The sidebar builds a simulated signal. Four tabs:
  Simulate       -> waveform, measurements, classification, limit checks
  Upload         -> the same pipeline for your own CSV
  Model quality  -> how good (and how fragile) the classifier really is
  Ask the agent  -> LLM agent with tools, or the offline answer without a key
"""
import numpy as np
import streamlit as st

from pq.env import load_dotenv
from pq.model import load_or_train
from pq.signals import CLASSES, make_signal
from ui_tabs import render_agent, render_model_quality, render_simulate, render_upload

st.set_page_config(page_title="Grid PQ Assistant", layout="wide")
load_dotenv()   # GROQ_API_KEY / ANTHROPIC_API_KEY from .env, if present
st.title("Smart Grid Power Quality Assistant")


@st.cache_resource(show_spinner="Loading models (first run trains them, about 10 s)...")
def get_models():
    """Loads models/*.joblib; trains and saves them only if they are missing or out of date."""
    return load_or_train()


bundle, results = get_models()

with st.sidebar:
    st.header("Inject a disturbance")
    kind = st.selectbox("Type", CLASSES, index=1, key="kind")
    severity = st.slider("Severity", 0.0, 1.0, 0.5, key="severity")
    noise = st.slider("Noise (pu)", 0.0, 0.2, 0.005, 0.005, format="%.3f", key="noise",
                      help="The model was trained with noise between 0.002 and 0.02 pu.")
    seed = st.number_input("Event number (random seed)", 0, 999, 1, key="seed")
    bus_kv = st.number_input("Bus voltage (kV)", 0.1, 500.0, 0.4, key="bus_kv",
                             help="Chooses the approximate IEEE 519 harmonic limit row.")
    st.caption("Synthetic data for teaching. Limits are approximate summaries.")

v = make_signal(kind, severity, noise, np.random.default_rng(int(seed)))
description = f"Simulated {kind}, severity {severity:.2f}, noise {noise:.3f} pu, event {seed}"

tab_sim, tab_up, tab_mq, tab_agent = st.tabs(["Simulate", "Upload", "Model quality", "Ask the agent"])
with tab_sim:
    render_simulate(v, description, bundle, bus_kv)
with tab_up:
    render_upload(bundle, bus_kv)
with tab_mq:
    render_model_quality(results)
with tab_agent:
    render_agent((v, description), bundle, bus_kv)
