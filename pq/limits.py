"""Agent tools for standard limits: look them up and compare a signal against them.

The limits live in data/standards_limits.json. They are plain-language,
approximate summaries; nothing is quoted from the standards.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from pq.features import cycle_rms, extract_features, harmonic_spectrum

LIMITS_PATH = Path(__file__).resolve().parent.parent / "data" / "standards_limits.json"
DEFAULT_BUS_KV = 0.4        # a typical low-voltage feeder


@lru_cache(maxsize=1)
def load_limits(path=LIMITS_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_standard_limits(topic=None):
    """Return one topic (e.g. 'harmonics') or, if topic is None, the list of topics.

    Topics: voltage_variation, harmonics, flicker, transients, notching.
    """
    data = load_limits()
    topics = data["topics"]
    if topic is None:
        return {"available_topics": list(topics), "disclaimer": data["disclaimer"]}
    if topic not in topics:
        return {"error": f"Unknown topic {topic!r}", "available_topics": list(topics)}
    return {"topic": topic, **topics[topic], "disclaimer": data["disclaimer"]}


def harmonic_limits_for(bus_kv):
    """Pick the IEEE 519 row (approximate) for a given bus voltage in kV."""
    rows = load_limits()["topics"]["harmonics"]["limits_by_bus_voltage"]
    return next(r for r in rows if bus_kv <= r["max_kv"])


def _check(name, value, limit, ok, source, note=""):
    """One row of the comparison table."""
    return {"check": name, "measured": round(float(value), 3), "limit": limit,
            "status": "within" if ok else "outside", "source": source, "note": note}


def compare_to_limits(v, bus_kv=DEFAULT_BUS_KV):
    """Compare a signal against the approximate IEEE 1159 / IEEE 519 limits.

    Returns a list of checks (each with measured value, limit, status and source)
    and a count of how many are outside the limits.
    """
    f = extract_features(v)
    rms = cycle_rms(v)
    vv = load_limits()["topics"]["voltage_variation"]
    lim = vv["limits"]
    h = harmonic_limits_for(bus_kv)
    spectrum = harmonic_spectrum(v)
    worst_order = int(np.argmax(spectrum[1:])) + 2
    worst_pct = 100 * float(spectrum[worst_order - 1])
    src_1159 = "get_standard_limits('voltage_variation') - IEEE 1159, approximate"
    src_519 = "get_standard_limits('harmonics') - IEEE 519, approximate"
    below = int(np.sum(rms < lim["sag_upper_pu"]))
    above = int(np.sum(rms > lim["swell_lower_pu"]))
    checks = [
        _check("min_rms_pu vs sag threshold", f["min_rms_pu"], lim["sag_upper_pu"],
               f["min_rms_pu"] >= lim["sag_upper_pu"], src_1159,
               f"{below} of {len(rms)} cycles below {lim['sag_upper_pu']} pu"),
        _check("min_rms_pu vs interruption threshold", f["min_rms_pu"], lim["interruption_upper_pu"],
               f["min_rms_pu"] >= lim["interruption_upper_pu"], src_1159),
        _check("max_rms_pu vs swell threshold", f["max_rms_pu"], lim["swell_lower_pu"],
               f["max_rms_pu"] <= lim["swell_lower_pu"], src_1159,
               f"{above} of {len(rms)} cycles above {lim['swell_lower_pu']} pu"),
        _check(f"thd_percent vs THD limit ({h['bus']})", f["thd_percent"], h["thd_percent"],
               f["thd_percent"] <= h["thd_percent"], src_519),
        _check(f"largest single harmonic (order {worst_order}) percent", worst_pct,
               h["individual_percent"], worst_pct <= h["individual_percent"], src_519),
    ]
    return {
        "bus_kv": bus_kv,
        "checks": checks,
        "outside_count": sum(c["status"] == "outside" for c in checks),
        "note": "Limits are approximate teaching summaries. The window is only 10 cycles, "
                "so long-duration rules cannot be checked here.",
    }
