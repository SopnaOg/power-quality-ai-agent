"""Write sample CSV files for the Upload tab.

Each CSV has one column, "voltage", in per-unit. They are sampled at 10 kHz on
purpose, so students see that the app resamples to its own 6400 Hz.

    python scripts/make_sample_csv.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pq.signals import make_signal  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent.parent / "samples"
SAMPLE_RATE = 10_000
SAMPLES = {"sample_sag_harmonics.csv": "Sag+Harmonics",
           "sample_transient.csv": "Transient",
           "sample_normal.csv": "Normal"}


def write_sample(path, kind, seed=7):
    v = make_signal(kind, severity=0.6, noise=0.005, rng=np.random.default_rng(seed))
    v_10k = resample_poly(v, 25, 16)          # 6400 Hz * 25/16 = 10 000 Hz
    np.savetxt(path, v_10k, delimiter=",", header="voltage", comments="", fmt="%.5f")
    return len(v_10k)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    for name, kind in SAMPLES.items():
        n = write_sample(OUT_DIR / name, kind)
        print(f"Wrote samples/{name}: {kind}, {n} samples at {SAMPLE_RATE} Hz")


if __name__ == "__main__":
    main()
