"""Turn an uploaded CSV into signals the pipeline understands.

Steps: read one voltage column -> convert to per-unit -> resample to 6400 Hz ->
cut into 10-cycle windows (the same length the model was trained on).
"""
from fractions import Fraction

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from pq.signals import CYCLES, FS, N_CYCLE

WINDOW = CYCLES * N_CYCLE


def read_voltage_csv(file):
    """Read a CSV and return the first numeric column as a float array."""
    df = pd.read_csv(file)
    numeric = df.select_dtypes("number")
    if numeric.shape[1] == 0:
        raise ValueError("The CSV has no numeric column. Expected one column of voltage samples.")
    return numeric.iloc[:, 0].dropna().to_numpy(dtype=float)


def to_per_unit(v, nominal_rms_volts=None):
    """Volts -> per-unit (1 pu = nominal peak). Leave as is if the data is already per-unit."""
    if nominal_rms_volts:
        return v / (nominal_rms_volts * np.sqrt(2))
    return v


def resample_to_fs(v, fs_in):
    """Resample from the user's sampling rate to FS (6400 Hz) with a polyphase filter."""
    if fs_in <= 0:
        raise ValueError("Sampling rate must be positive.")
    ratio = Fraction(FS, int(round(fs_in))).limit_denominator(1000)
    if ratio == 1:
        return v
    return resample_poly(v, ratio.numerator, ratio.denominator)


def windows(v):
    """Split into whole 10-cycle windows. Raises if the signal is shorter than one window."""
    n = len(v) // WINDOW
    if n == 0:
        raise ValueError(f"Need at least {CYCLES} cycles of 50 Hz "
                         f"({WINDOW} samples after resampling to {FS} Hz); got {len(v)}.")
    return [v[i * WINDOW:(i + 1) * WINDOW] for i in range(n)]


def estimate_frequency(v):
    """Frequency of the strongest spectral peak (Hz), assuming v is sampled at FS.

    If the user typed the wrong sampling rate, this will be far from 50 Hz.
    """
    spec = np.abs(np.fft.rfft(v - np.mean(v)))
    freqs = np.fft.rfftfreq(len(v), 1 / FS)
    return float(freqs[np.argmax(spec)])


def prepare_upload(file, fs_in, nominal_rms_volts=None):
    """Full pipeline: returns the list of 10-cycle per-unit windows at FS."""
    v = read_voltage_csv(file)
    return windows(resample_to_fs(to_per_unit(v, nominal_rms_volts), fs_in))
