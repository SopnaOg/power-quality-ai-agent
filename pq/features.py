"""Feature extraction: the numbers an engineer would check, plus a few for the ML model.

FEATURE_NAMES is the single source of truth. The model, the UI, the agent tools
and the tests all read this list, so they cannot drift apart.
"""
import numpy as np
from scipy.signal import stft

from pq.signals import FS, N_CYCLE

FEATURE_NAMES = [
    "min_rms_pu",               # lowest one-cycle RMS (sags, interruptions)
    "max_rms_pu",               # highest one-cycle RMS (swells)
    "thd_percent",              # total harmonic distortion, harmonics 2-50
    "max_sample_jump_pu",       # largest step between two samples (transients, notches)
    "crest_factor",             # peak / RMS; a clean sine is 1.414
    "dominant_harmonic_order",  # largest harmonic 2-50, or 1 if all are tiny
    "hf_energy_ratio",          # STFT: max share of energy above 700 Hz in any cycle
]

# Short descriptions for the UI and the agent tool description.
FEATURE_HELP = {
    "min_rms_pu": "Lowest one-cycle RMS, per unit",
    "max_rms_pu": "Highest one-cycle RMS, per unit",
    "thd_percent": "Total harmonic distortion (harmonics 2-50), percent",
    "max_sample_jump_pu": "Largest change between two consecutive samples, per unit",
    "crest_factor": "Peak divided by RMS (pure sine = 1.414)",
    "dominant_harmonic_order": "Order of the largest harmonic (1 = no significant harmonic)",
    "hf_energy_ratio": "Largest share of signal energy above 700 Hz in any one cycle (STFT)",
}

HF_CUTOFF_HZ = 700          # above the 13th harmonic, so ordinary harmonics stay out
MAX_HARMONIC = 50
DOMINANT_THRESHOLD = 0.01   # a harmonic under 1 % of the fundamental is "tiny"


def cycle_rms(v):
    """RMS of each full cycle, scaled so a 1 pu-peak sine reads 1.0 pu.

    rms_k = sqrt(2) * sqrt(mean(v^2 over cycle k))
    """
    n = len(v) // N_CYCLE
    return np.sqrt(2 * np.mean(v[: n * N_CYCLE].reshape(n, N_CYCLE) ** 2, axis=1))


def harmonic_spectrum(v):
    """Magnitude of each harmonic h = 1..50 relative to the fundamental (so h=1 is 1.0).

    The window is a whole number of cycles, so harmonic h sits exactly in FFT bin h*cycles.
    """
    n_cycles = len(v) // N_CYCLE
    spec = np.abs(np.fft.rfft(v[: n_cycles * N_CYCLE]))
    bins = [n_cycles * h for h in range(1, MAX_HARMONIC + 1)]
    mags = spec[bins]
    return mags / max(mags[0], 1e-12)


def hf_energy_ratio(v):
    """Short-time Fourier transform with one-cycle frames.

    For each frame: energy above 700 Hz / total energy. Return the largest value,
    so a short burst (a transient) is not averaged away over the whole window.
    """
    f, _, z = stft(v, fs=FS, nperseg=N_CYCLE, noverlap=N_CYCLE // 2, boundary=None)
    power = np.abs(z) ** 2
    ratio = power[f > HF_CUTOFF_HZ].sum(axis=0) / np.maximum(power.sum(axis=0), 1e-12)
    return float(ratio.max())


def extract_features(v):
    """Return a dict {feature name: value} in the order of FEATURE_NAMES.

    Works for any signal that is a whole number of 50 Hz cycles at FS = 6400 Hz.
    """
    v = np.asarray(v, dtype=float)
    if len(v) < N_CYCLE:
        raise ValueError(f"Need at least one cycle ({N_CYCLE} samples), got {len(v)}")
    rms = cycle_rms(v)
    h = harmonic_spectrum(v)
    harm = h[1:]                                  # orders 2..50
    biggest = int(np.argmax(harm))
    dominant = biggest + 2 if harm[biggest] >= DOMINANT_THRESHOLD else 1
    true_rms = np.sqrt(np.mean(v ** 2))
    values = {
        "min_rms_pu": rms.min(),
        "max_rms_pu": rms.max(),
        "thd_percent": 100 * np.sqrt(np.sum(harm ** 2)),
        "max_sample_jump_pu": np.max(np.abs(np.diff(v))),
        "crest_factor": np.max(np.abs(v)) / max(true_rms, 1e-12),
        "dominant_harmonic_order": dominant,
        "hf_energy_ratio": hf_energy_ratio(v),
    }
    return {name: float(values[name]) for name in FEATURE_NAMES}


def feature_vector(v):
    """Same as extract_features() but as a plain list, ready for scikit-learn."""
    return list(extract_features(v).values())
