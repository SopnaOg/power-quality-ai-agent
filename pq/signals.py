"""Synthetic 50 Hz per-unit voltage signals with power quality disturbances.

Every disturbance has its own small function, and each docstring states the
formula it uses. All functions return a clean (noise-free) signal; noise is
added once, in make_signal().

Notation used in the docstrings:
    t      time in seconds          f0   50 Hz
    w(t)   1 inside the event window, 0 outside
    s      severity, 0 (mild) to 1 (severe)
"""
import numpy as np

F0 = 50                     # fundamental frequency (Hz)
FS = 6400                   # sampling rate (Hz) -> 128 samples per cycle
CYCLES = 10                 # every signal is a 10-cycle (200 ms) window
N_CYCLE = FS // F0          # samples per cycle
t = np.arange(N_CYCLE * CYCLES) / FS


# ---------------------------------------------------------------- helpers
def _fundamental():
    return np.sin(2 * np.pi * F0 * t)


def _event_window(rng):
    """Random window: starts at cycle 1-3 and lasts 2-5 cycles."""
    w = np.zeros_like(t)
    start = int(rng.integers(1, 4)) * N_CYCLE
    stop = start + int(rng.integers(2, 6)) * N_CYCLE
    w[start:stop] = 1.0
    return w, start


def _harmonic_component(s):
    """sum over h in (3, 5, 7) of a * k_h * sin(2*pi*h*f0*t), a = 0.06 + 0.20*s."""
    a = 0.06 + 0.20 * s
    return sum(a * k * np.sin(2 * np.pi * h * F0 * t) for h, k in ((3, 1.0), (5, 0.6), (7, 0.3)))


def _transient_component(s, rng, start=None):
    """A * exp(-(t - t1)/tau) * sin(2*pi*f_r*(t - t1)) for t >= t1.

    A = 0.4 + 0.8*s, tau = 2 ms, ringing frequency f_r between 800 and 2000 Hz.
    """
    if start is None:
        start = int(rng.integers(1, 4)) * N_CYCLE
    i = start + int(rng.integers(0, N_CYCLE))
    f_r = rng.uniform(800, 2000)
    tau = t[: len(t) - i]
    out = np.zeros_like(t)
    out[i:] = (0.4 + 0.8 * s) * np.exp(-tau / 0.002) * np.sin(2 * np.pi * f_r * tau)
    return out


# ------------------------------------------------------- single disturbances
def normal(s, rng):
    """v(t) = sin(2*pi*f0*t). Severity is ignored."""
    return _fundamental()


def sag(s, rng):
    """v(t) = [1 - w(t)*(1 - A)] * sin(2*pi*f0*t), with A = 0.85 - 0.65*s (0.85 to 0.20 pu)."""
    w, _ = _event_window(rng)
    return (1 - w * (1 - (0.85 - 0.65 * s))) * _fundamental()


def swell(s, rng):
    """v(t) = [1 + w(t)*(A - 1)] * sin(2*pi*f0*t), with A = 1.15 + 0.55*s (1.15 to 1.70 pu)."""
    w, _ = _event_window(rng)
    return (1 + w * ((1.15 + 0.55 * s) - 1)) * _fundamental()


def interruption(s, rng):
    """v(t) = [1 - w(t)*(1 - A)] * sin(2*pi*f0*t), with A = 0.08*(1 - s) (below 0.1 pu)."""
    w, _ = _event_window(rng)
    return (1 - w * (1 - 0.08 * (1 - s))) * _fundamental()


def harmonics(s, rng):
    """v(t) = sin(2*pi*f0*t) + sum_h a*k_h*sin(2*pi*h*f0*t), h = 3, 5, 7; a = 0.06 + 0.20*s."""
    return _fundamental() + _harmonic_component(s)


def transient(s, rng):
    """v(t) = sin(2*pi*f0*t) + A*exp(-(t-t1)/tau)*sin(2*pi*f_r*(t-t1)) for t >= t1.

    An oscillatory transient (e.g. capacitor switching): A = 0.4 + 0.8*s, tau = 2 ms.
    """
    return _fundamental() + _transient_component(s, rng)


def flicker(s, rng):
    """v(t) = [1 + m*sin(2*pi*f_m*t)] * sin(2*pi*f0*t).

    Amplitude modulation: depth m = 0.02 + 0.08*s, modulation frequency f_m = 5-20 Hz
    (the range where lamp flicker is most visible to people).
    """
    m = 0.02 + 0.08 * s
    f_m = rng.uniform(5, 20)
    return (1 + m * np.sin(2 * np.pi * f_m * t)) * _fundamental()


def notch(s, rng):
    """v(t) = sin(2*pi*f0*t) * (1 - d*n(t)).

    n(t) is 1 for a short notch (3 samples, about 0.5 ms) six times per cycle,
    as produced by a six-pulse converter during commutation; notch depth d = 0.2 + 0.6*s.
    """
    d = 0.2 + 0.6 * s
    n = np.zeros_like(t)
    offset = int(rng.integers(0, N_CYCLE // 6))
    for k in range(CYCLES * 6):
        i = offset + int(round(k * N_CYCLE / 6))
        n[i:i + 3] = 1.0
    return _fundamental() * (1 - d * n)


# ------------------------------------------------------ combined disturbances
def sag_harmonics(s, rng):
    """v(t) = sag(t) + harmonic component (same formulas as sag() and harmonics())."""
    return sag(s, rng) + _harmonic_component(s)


def swell_harmonics(s, rng):
    """v(t) = swell(t) + harmonic component (same formulas as swell() and harmonics())."""
    return swell(s, rng) + _harmonic_component(s)


def harmonics_transient(s, rng):
    """v(t) = harmonics(t) + transient component (same formulas as harmonics() and transient())."""
    return harmonics(s, rng) + _transient_component(s, rng)


# --------------------------------------------------------------- dispatcher
# The order here is the order of classes everywhere in the app.
GENERATORS = {
    "Normal": normal,
    "Sag": sag,
    "Swell": swell,
    "Interruption": interruption,
    "Harmonics": harmonics,
    "Transient": transient,
    "Flicker": flicker,
    "Notch": notch,
    "Sag+Harmonics": sag_harmonics,
    "Swell+Harmonics": swell_harmonics,
    "Harmonics+Transient": harmonics_transient,
}
CLASSES = list(GENERATORS)


def make_signal(kind, severity=0.5, noise=0.005, rng=None):
    """Build one 10-cycle signal: clean disturbance plus Gaussian noise (std = noise, in pu).

    Pass an rng (np.random.default_rng(seed)) for repeatable results.
    """
    if kind not in GENERATORS:
        raise ValueError(f"Unknown disturbance {kind!r}. Choose from {CLASSES}")
    rng = rng if rng is not None else np.random.default_rng(0)
    v = GENERATORS[kind](float(severity), rng)
    return v + rng.normal(0, noise, len(t))
