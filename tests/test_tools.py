import numpy as np
import pytest

from pq.limits import compare_to_limits, get_standard_limits, harmonic_limits_for, load_limits
from pq.rag import search_notes
from pq.signals import make_signal
from pq.tools import TOOL_NAMES, TOOLS, ToolBox
from pq.upload import prepare_upload


def sig(kind, severity=0.6, seed=1):
    return make_signal(kind, severity, 0.005, np.random.default_rng(seed))


# ------------------------------------------------------------ limits
def test_every_limit_topic_has_a_source_and_is_marked_approximate():
    for name, topic in load_limits()["topics"].items():
        assert "approximate" in topic["source"].lower(), name
        assert topic["standard"].startswith("IEEE"), name


def test_get_standard_limits_lists_topics_and_rejects_unknown():
    assert "harmonics" in get_standard_limits()["available_topics"]
    assert get_standard_limits("harmonics")["standard"] == "IEEE 519"
    assert "error" in get_standard_limits("nonsense")


@pytest.mark.parametrize("kv, thd", [(0.4, 8.0), (11, 5.0), (132, 2.5), (400, 1.5)])
def test_harmonic_limit_row_depends_on_bus_voltage(kv, thd):
    assert harmonic_limits_for(kv)["thd_percent"] == thd


def test_compare_flags_a_sag_and_passes_a_normal_signal():
    sag = {c["check"]: c["status"] for c in compare_to_limits(sig("Sag"))["checks"]}
    assert sag["min_rms_pu vs sag threshold"] == "outside"
    assert compare_to_limits(sig("Normal"))["outside_count"] == 0


def test_compare_flags_harmonics_against_thd_limit():
    out = compare_to_limits(sig("Harmonics"))
    assert any(c["check"].startswith("thd_percent") and c["status"] == "outside" for c in out["checks"])


# --------------------------------------------------------------- RAG
def test_search_notes_returns_top3_with_file_names():
    hits = search_notes("what causes a voltage sag")
    assert 1 <= len(hits) <= 3
    assert hits[0]["file"] == "sag.md"
    assert all(h["file"].endswith(".md") and h["snippet"] for h in hits)


@pytest.mark.parametrize("query, file", [("lamp flicker arc furnace", "flicker.md"),
                                         ("converter commutation notches", "notch.md"),
                                         ("lightning impulsive spike ringing", "transient.md")])
def test_search_notes_finds_the_right_note(query, file):
    assert search_notes(query)[0]["file"] == file


# ----------------------------------------------------------- ToolBox
def test_tool_schemas_and_methods_match():
    assert len(TOOLS) == 5
    assert all(hasattr(ToolBox, name) for name in TOOL_NAMES)


def test_toolbox_runs_every_tool_and_records_a_trace(bundle):
    box = ToolBox(sig("Sag"), bundle)
    assert box.run("measure_signal")["min_rms_pu"] < 0.9
    assert box.run("classify_disturbance")["label"] == "Sag"
    assert box.run("get_standard_limits", {"topic": "voltage_variation"})["standard"] == "IEEE 1159"
    assert box.run("compare_to_limits", {"bus_kv": 11})["bus_kv"] == 11
    assert box.run("search_notes", {"query": "sag fixes"})["results"]
    assert [s["tool"] for s in box.trace] == TOOL_NAMES


def test_toolbox_handles_unknown_tool_and_bad_arguments(bundle):
    box = ToolBox(sig("Normal"), bundle)
    assert "error" in box.run("open_breaker")
    assert "error" in box.run("measure_signal", {"unexpected": 1})


# ------------------------------------------------------------ upload
def test_sample_csv_goes_through_the_same_pipeline(bundle):
    from pathlib import Path

    from pq.model import classify
    csv = Path(__file__).resolve().parent.parent / "samples" / "sample_sag_harmonics.csv"
    windows = prepare_upload(csv, 10_000)
    assert len(windows[0]) == 1280
    assert classify(bundle, windows[0])["label"] == "Sag+Harmonics"


def test_upload_in_volts_is_converted_to_per_unit(tmp_path):
    v = 230 * np.sqrt(2) * np.sin(2 * np.pi * 50 * np.arange(1280) / 6400)
    path = tmp_path / "volts.csv"
    np.savetxt(path, v, header="voltage", comments="", delimiter=",")
    w = prepare_upload(path, 6400, nominal_rms_volts=230)[0]
    assert np.max(np.abs(w)) == pytest.approx(1.0, abs=1e-3)


def test_too_short_upload_is_rejected(tmp_path):
    path = tmp_path / "short.csv"
    np.savetxt(path, np.zeros(100), header="voltage", comments="")
    with pytest.raises(ValueError):
        prepare_upload(path, 6400)


def test_wrong_sampling_rate_is_detectable():
    from pathlib import Path

    from pq.upload import estimate_frequency
    csv = Path(__file__).resolve().parent.parent / "samples" / "sample_sag_harmonics.csv"
    assert abs(estimate_frequency(prepare_upload(csv, 10_000)[0]) - 50) < 1
    assert abs(estimate_frequency(prepare_upload(csv, 5_000)[0]) - 50) > 2
