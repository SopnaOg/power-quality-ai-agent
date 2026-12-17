# CHANGES

From the toy version (`pq_core.py`, `agent.py`, `app.py`) to a medium-detail project.
The original is kept as `pq-demo-original.zip` next to this folder.

## Structure
| Was | Now | Why |
|---|---|---|
| `pq_core.py` | `pq/signals.py`, `pq/features.py`, `pq/model.py`, `pq/evaluate.py`, `pq/charts.py` | Each file has one job and stays under 300 lines (the longest is 165) |
| `agent.py` | `pq/tools.py`, `pq/agent.py`, `pq/offline.py`, `pq/report.py` | Tools, loop, fallback and report can be explained (and tested) separately |
| `app.py` (one page) | `app.py` (sidebar + 4 tabs) and `ui_tabs.py` | `app.py` reads like a table of contents for students |
| none | `pq/limits.py`, `pq/rag.py`, `pq/upload.py`, `data/`, `knowledge/`, `samples/`, `scripts/`, `tests/` | New features below |

## 1. Signals
- Added **Flicker** (amplitude modulation at 5-20 Hz), **Notch** (six commutation notches per cycle),
  and three combined classes: **Sag+Harmonics**, **Swell+Harmonics** and **Harmonics+Transient**. 11 classes in total.
- One function per disturbance. Each docstring states its formula (a test checks this).
- Kept the severity and noise controls. `make_signal()` now defaults to a **fixed seed** instead of
  a random one, and rejects unknown names.
- The transient ringing frequency is now random between 800 and 2000 Hz (it was a fixed 900 Hz),
  so the STFT feature has something to find.

## 2. Features
- `FEATURE_NAMES` in `pq/features.py` is the **single list**. The model, the metric tiles, the agent
  tool description and the tests all read it. A saved model whose list differs is rejected and retrained.
- Kept: min/max cycle RMS, THD (now harmonics 2-50, was 2-15) and max sample jump.
- Added: crest factor, dominant harmonic order (1 if every harmonic is under 1 %) and an
  **STFT high-frequency energy ratio** (max share above 700 Hz in any one-cycle frame).
- I chose **STFT over wavelets** on purpose. A feature that changes depending on whether PyWavelets
  is installed would make a model saved on one laptop wrong on another.
- I tried an extra "RMS standard deviation" feature for flicker, but it made no difference to held-out
  accuracy, so I left it out to match the brief.

## 3. Model quality
- Random forest is now compared with logistic regression (scaled, in a pipeline). Same features, same split, same seed.
- New Model quality tab: accuracy of both models, **confusion matrix** (per model), most-confused pairs,
  **classification report**, **feature importances**, and **accuracy versus noise** (0 to 0.5 pu) with the
  training range shaded.
- Measured results (seed 0): RF 100 % and LR 98.7 % held-out accuracy. In the noise sweep, RF falls to 52 %
  at 0.05 pu and to chance (9 %) at 0.2 pu, faster than LR (84 % and 19 %). The stage script uses this as a
  teaching point: near-perfect synthetic accuracy is not success.
- Models are saved with joblib (`models/pq_model.joblib`), together with all evaluation results and the
  four charts as PNGs. The app only loads these files; it does not train or redraw on start.
- A saved model is retrained automatically if its feature list, class list or **scikit-learn version**
  differs, or if the file cannot be loaded. Without this, a laptop with a different scikit-learn version
  could crash on stage.

## 4. Upload
- Upload tab: a CSV with one voltage column, a sampling-rate input, and per-unit or volts (with nominal RMS).
  The signal is resampled to 6400 Hz and cut into 10-cycle windows, then runs through the same
  measure, classify and limit pipeline. The agent tab can analyse the uploaded window.
- A wrong sampling rate is detected: if the strongest frequency is not about 50 Hz, a warning appears.
  A file that is too short gives a clear error.
- `scripts/make_sample_csv.py` writes three sample CSVs at 10 kHz (sag + harmonics, transient, normal).

## 5. Agent tools
- New tools: `get_standard_limits(topic)`, `compare_to_limits(bus_kv)` and `search_notes(query)`. The original
  `measure_signal` and `classify_disturbance` now return all features, plus the top 3 classes.
- `data/standards_limits.json`: plain-language summaries of the common IEEE 1159 and IEEE 519 limits.
  Every topic has a `source` field marked **approximate**, plus a disclaimer. **No standard text is quoted.**
- Grounding: the system prompt requires every number to carry a `[tool_name]` tag. After each answer,
  `check_grounding()` lists any number not found in a tool result and any sentence with a number but no tag.
  The UI and the report show the result.
- The loop is capped at 5 LLM steps. If the cap is hit, the app shows the offline answer and says why.
- Read-only: there are no actuation tools. A request to operate equipment ("trip the breaker",
  "can you open the recloser?") is refused **before** any LLM call, saying a human operator must approve.
  The system prompt repeats the rule. Questions like "what could cause a load to trip?" are not refused.
- `answer_question()` accepts an injected `client`, so tests use a fake LLM.

## 6. Light RAG
- `knowledge/` holds 8 short notes (sag, swell, interruption, harmonics, transient, flicker, notch,
  combined events), each covering what it looks like, causes, effects and fixes.
- **These are drafts I wrote for you. Please read and reword them before the lecture**, since they
  will be presented as your notes.
- `pq/rag.py`: paragraphs are indexed with scikit-learn TF-IDF (1-2 word n-grams); `search_notes` returns
  the top 3 snippets with file names. No vector database.

## 7. UI
- Four tabs: Simulate, Upload, Model quality, Ask the agent.
- The agent tab shows the tool-call trace (each call expandable to its JSON output), the grounding check,
  and a **Download incident report (.md)** button.
- Sidebar: noise range raised to 0.2 pu (so you can break the model live), plus a bus voltage input
  that selects the IEEE 519 row.

## 8. Reliability
- The offline answer is kept and improved. It calls the same tools (so the trace still shows), tags
  every number with its tool and cites a note file. It is used when there is no key, when the API call
  fails (30 s timeout, 1 retry) or when the 5-step cap is hit.
- Fixed seeds: training seed 0, noise-sweep seed 1, simulated events seeded by "Event number".
- No key in the code; the model name comes from `LLM_MODEL` (default `claude-sonnet-5-5`).

## 9. Tests (`pytest -q`: 98 passed, about 38 s, with no API key)
- `test_signals.py`: normal RMS is about 1 pu, every class has its signature, formulas are documented, seeds are reproducible.
- `test_features.py`: known THD and dominant order, crest factor of 1.414, STFT ratio, single feature list.
- `test_model.py`: minimum accuracy of 0.90 (held-out and fresh seed), accuracy falls with noise, first-run training, stale or corrupt model rejected.
- `test_tools.py`: limits topics and sources, the IEEE 519 row per bus voltage, compare checks, RAG retrieval, ToolBox errors, the upload pipeline.
- `test_agent.py`: **fake LLM client**: the full tool loop, the 5-step cap, API failure, no key, operator refusal, grounding flags, model name from env.
- `test_app.py`: the Streamlit app run headless (`streamlit.testing`) on every tab, including a real CSV upload and the agent on the uploaded signal.

## 10. Docs
- README: Mermaid architecture diagram, Windows and macOS setup, pre-lecture checklist, a stage script per tab, and Known limitations (synthetic data first).
- requirements.txt now lists all allowed packages, with the tested versions.

## Measured performance (this laptop: Windows 11, Python 3.11.6, Defender real-time protection on)
| What | Time |
|---|---|
| `streamlit run` until the server answers | 3.8 s |
| First page load in a fresh process (imports + model load + first render) | about 12 s |
| Every later interaction (slider move, tab click, refresh) | about 0.27 s (was 1.9 s before charts were pre-rendered) |
| Loading the saved model | 0.11 s |
| Training on first run (when `models/` is missing) | about 12 s |

**The "starts in under 5 seconds" target is not met for the very first page load on this laptop.**
About 8 s of the 12 s is importing streamlit + scikit-learn, which the original app paid as well
(6.2 s of imports + 1.6 s of training). It is caused by per-file antivirus scanning
(scipy.linalg alone takes 1.1 s to import). Model loading is not the problem (0.11 s), and training no
longer happens at start-up. Practical workaround: start the app a few minutes early and open the page
once; after that everything takes about 0.3 s. Adding the `venv` folder to Defender's exclusions would
probably bring the import time down, but that is a security setting for you to decide, so I did not touch it.

## Not tested
- **The live Claude API call.** No API key is configured on this machine. Tested instead: the loop with a
  fake client (pytest), and the **real `anthropic` SDK against a local mock server**. That checked request
  serialisation, parallel tool calls, `tool_use_id` matching and response parsing. Not tested: whether the
  real model follows the `[tool_name]` tagging rule reliably. Rehearse with your key; the grounding check
  will show it if it does not.
- macOS setup instructions were written but not run (no Mac available).
- No browser screenshot of the app was taken. The tabs were exercised headless with `streamlit.testing`, and the charts were checked as PNGs.
- No 1D CNN was added, either by default or behind a flag.
