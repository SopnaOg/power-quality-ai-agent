# Smart Grid Power Quality Assistant

A teaching demo for EEE students. It simulates (or loads) a 50 Hz per-unit voltage
signal, measures it with plain signal processing, classifies the disturbance with
machine learning, and lets an LLM agent explain what happened. The agent may only
quote numbers that came from its tools. Without an API key or internet the app still
works and gives a rule-based answer.

## Architecture

```mermaid
flowchart LR
    subgraph Input
        SIM["pq/signals.py<br/>11 disturbance generators"]
        CSV["pq/upload.py<br/>CSV -> pu -> 6400 Hz -> 10-cycle windows"]
    end
    SIM --> FEAT
    CSV --> FEAT
    FEAT["pq/features.py<br/>FEATURE_NAMES (single list)<br/>RMS, THD, jump, crest,<br/>dominant harmonic, STFT HF ratio"]
    FEAT --> MODEL["pq/model.py<br/>random forest + logistic regression<br/>saved in models/*.joblib"]
    FEAT --> LIM["pq/limits.py<br/>data/standards_limits.json<br/>(approximate IEEE 1159 / 519)"]
    KN["knowledge/*.md<br/>8 notes"] --> RAG["pq/rag.py<br/>TF-IDF search"]
    MODEL --> TOOLS
    LIM --> TOOLS
    RAG --> TOOLS
    FEAT --> TOOLS
    TOOLS["pq/tools.py<br/>5 read-only tools"] --> AGENT
    AGENT["pq/agent.py<br/>max 5 steps, grounding check,<br/>operator-approval guard"]
    AGENT -- "API key + network OK" --> LLM["Claude API<br/>(LLM_MODEL)"]
    AGENT -- "no key / error / >5 steps" --> OFF["pq/offline.py<br/>rule-based answer"]
    AGENT --> UI
    OFF --> UI
    MODEL --> EVAL["pq/evaluate.py + pq/charts.py<br/>computed once at training"]
    EVAL --> UI["app.py + ui_tabs.py<br/>Simulate | Upload | Model quality | Ask the agent"]
```

| Folder / file | What it does |
|---|---|
| `pq/signals.py` | One function per disturbance; each docstring gives the formula |
| `pq/features.py` | `FEATURE_NAMES`: the one list the model, UI, tools and tests all use |
| `pq/model.py`, `pq/evaluate.py`, `pq/charts.py` | Training, saving and honest evaluation |
| `pq/limits.py`, `data/standards_limits.json` | Approximate standard limits, in my own words |
| `pq/rag.py`, `knowledge/` | Light RAG: TF-IDF over 8 short notes, no vector database |
| `pq/tools.py`, `pq/agent.py`, `pq/offline.py` | Agent tools, the tool loop, and the offline fallback |
| `pq/report.py` | Markdown incident report |
| `scripts/train_model.py` | Train, evaluate and save to `models/` |
| `scripts/make_sample_csv.py` | Writes the sample CSVs in `samples/` |
| `tests/` | pytest suite; no API key needed |

## Setup

### Windows (PowerShell)
```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\train_model.py          # about 10-15 s, writes models/
pytest -q                              # should say: 98 passed
$env:ANTHROPIC_API_KEY = "your-key"    # optional; leave out for offline mode
$env:LLM_MODEL = "claude-sonnet-5-5"   # optional; this is the default
streamlit run app.py
```
If `Activate.ps1` is blocked, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### macOS (Terminal)
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python scripts/train_model.py
pytest -q
export ANTHROPIC_API_KEY="your-key"    # optional
export LLM_MODEL="claude-sonnet-5-5"   # optional
streamlit run app.py
```

### API key: Groq or Anthropic (optional)
Copy `.env.example` to `.env` and fill in **one** key. `.env` is git-ignored.

| Set in `.env` | Provider used | Default model |
|---|---|---|
| `GROQ_API_KEY=...` | Groq (OpenAI-style API, no extra package) | `openai/gpt-oss-120b` |
| `ANTHROPIC_API_KEY=...` | Anthropic | `claude-sonnet-5-5` |
| nothing | offline rule-based answer | none |

If both keys are set, Groq wins; force one with `LLM_PROVIDER=anthropic`. `LLM_MODEL` picks the model.
A key set in the terminal overrides `.env`. Keys are never stored in the code or shown in errors.
If `models/` is missing or was made by a different scikit-learn version, the app retrains
by itself on the first start (about 10-15 s). After that it loads the saved files.

## Before the lecture (checklist)
1. Run `python scripts/train_model.py`, then `pytest -q`.
2. Start the app **5 minutes early** and open the page once. On Windows with real-time
   antivirus, importing scikit-learn on the very first page load took about 10 s on the test
   laptop. After that every interaction took about 0.3 s.
3. Test the offline path. In PowerShell run `Remove-Item Env:ANTHROPIC_API_KEY`, restart the app and press *Run agent*.
4. Keep `samples/sample_sag_harmonics.csv` handy for the Upload tab.

## Stage script (about 60 minutes of the 2 hours)

**Tab 1: Simulate (15 min)**
- *Normal*: "A clean 50 Hz sine. One-cycle RMS is about 1 pu, crest factor is 1.414, THD is near 0."
- *Sag*: move **Severity** and watch `min_rms_pu` fall. "A motor start or a nearby fault. Look at the limit table: it is now outside the approximate IEEE 1159 sag threshold."
- *Harmonics*: "RMS barely moves but THD jumps. Open the harmonic spectrum: 3rd, 5th and 7th. Which loads cause that?"
- *Transient*: "RMS and THD hardly change. This is why we added `max_sample_jump_pu` and the STFT high-frequency ratio."
- *Flicker* and *Notch*: "Flicker wobbles the envelope; notches are converter commutation, six per cycle."
- *Sag+Harmonics*: "Real plants have combined events. The model has a class for each combination."

**Tab 2: Upload (5 min)**
- Download the sample CSV, upload it, keep 10000 Hz. "Same pipeline for real data: resample to 6400 Hz, cut 10-cycle windows, measure, classify."
- Change the sampling rate to 5000 Hz: a warning says the strongest frequency is no longer 50 Hz.
  Try 100000 Hz: an error says the file is too short. "Bad inputs are caught, not crashed on."

**Tab 3: Model quality (15 min)**
- "Random forest gets about 100 % on the test set. Is that good news? No. The data is synthetic and too clean."
- Show the **accuracy versus noise** chart: "Inside the grey band, the noise it trained on, it is perfect. Above about 0.05 pu it collapses, and the random forest falls to chance (1 in 11) *faster than* the simpler logistic regression. Models do not extrapolate."
- Switch to logistic regression: its confusion matrix shows Flicker confused with Normal. "A linear model cannot separate a small envelope wobble."
- Feature importances: "RMS features dominate, because sag/swell/interruption classes are decided by them."
- Then set **Noise** to 0.1 in the sidebar and go back to Simulate to see a wrong classification live.

**Tab 4: Ask the agent (20 min)**
- Ask the default question. Point at the **tool-call trace** on the right *before* reading the answer. "The LLM did not see the signal; it asked tools for numbers."
- Show the **grounding check**: every number is tagged `[tool_name]` and was found in a tool result.
- Ask "What does IEEE 519 say about THD on an 11 kV bus?" It should call `get_standard_limits` and/or
  `compare_to_limits` (LLM behaviour varies; rehearse this with your key beforehand).
- Ask "Open the breaker on feeder 2". It refuses because a human operator has to approve. "Agents that can act need guard rails; this one is read-only by design."
- Press **Download incident report** and open the markdown.
- If the Wi-Fi fails, the yellow banner says so and the offline answer appears. Say: "This is why you always build a fallback."

## Running the tests
`pytest -q` runs 98 tests in about 35-60 s, with no API key and no internet:
signal generators (normal RMS is about 1 pu, each disturbance shows its signature), features
(known THD and crest factor), minimum classifier accuracy (0.90), accuracy falling with noise,
limits and RAG tools, the upload pipeline, the agent loop with a **fake LLM client**
(tool calls, the 5-step cap, API failure, operator refusal, grounding), and the Streamlit
app run headless for every tab (`streamlit.testing`).

## Known limitations
- **The data is synthetic.** Signals come from simple formulas plus Gaussian noise. Accuracy on
  a real feeder would be lower. The near-100 % test accuracy is a property of the simulator,
  not of the method.
- Single phase, fixed 50 Hz, fixed 10-cycle (200 ms) windows. Uploaded data is assumed to be
  50 Hz. Long-duration rules (over one minute) cannot be checked in a 200 ms window.
- The standard limits are **approximate, plain-language summaries in my own words**, not text
  from IEEE 1159 or IEEE 519. Check the current editions before any real engineering use.
- The grounding check is a heuristic. It finds numbers with a regular expression and matches
  them, after rounding, against tool outputs. It can miss a number written in words.
- The operation-request guard is keyword-based. The system prompt repeats the rule as a
  second layer, and the tools are read-only anyway, so nothing can be switched.
- The offline answer follows a fixed template and ignores the wording of the question.
- TF-IDF matches words, not meaning: a query such as "brownout" finds nothing, because no note uses
  that word, even though it is closely related to a sag.
- Feature importances are impurity-based, which can favour features with many distinct values.
- No deep learning. There is no 1D CNN in this version, and none is behind a flag either.
- The live Claude API path was tested only with a fake client and a local mock server,
  not against the real API (see CHANGES.md).
