import numpy as np
import pytest

from pq.features import cycle_rms, extract_features
from pq.signals import CLASSES, CYCLES, GENERATORS, N_CYCLE, make_signal


def rng(seed=0):
    return np.random.default_rng(seed)


def test_normal_signal_has_rms_close_to_1_pu():
    rms = cycle_rms(make_signal("Normal", noise=0.005, rng=rng()))
    assert np.all(np.abs(rms - 1.0) < 0.02)


@pytest.mark.parametrize("kind", CLASSES)
def test_every_signal_has_the_right_length_and_is_finite(kind):
    v = make_signal(kind, 0.5, 0.005, rng())
    assert len(v) == N_CYCLE * CYCLES
    assert np.all(np.isfinite(v))


@pytest.mark.parametrize("kind", CLASSES)
def test_every_generator_documents_its_formula(kind):
    doc = GENERATORS[kind].__doc__
    assert doc and "v(t)" in doc


def test_same_seed_gives_same_signal():
    assert np.array_equal(make_signal("Sag", 0.5, 0.01, rng(5)), make_signal("Sag", 0.5, 0.01, rng(5)))


def test_unknown_disturbance_is_rejected():
    with pytest.raises(ValueError):
        make_signal("Brownout")


@pytest.mark.parametrize("kind, check", [
    ("Sag", lambda f: f["min_rms_pu"] < 0.9),
    ("Swell", lambda f: f["max_rms_pu"] > 1.1),
    ("Interruption", lambda f: f["min_rms_pu"] < 0.1),
    ("Harmonics", lambda f: f["thd_percent"] > 5),
    ("Transient", lambda f: f["max_sample_jump_pu"] > 0.3),
    ("Flicker", lambda f: f["max_rms_pu"] - f["min_rms_pu"] > 0.02),
    ("Notch", lambda f: f["max_sample_jump_pu"] > 0.15),
    ("Sag+Harmonics", lambda f: f["min_rms_pu"] < 0.9 and f["thd_percent"] > 5),
    ("Swell+Harmonics", lambda f: f["max_rms_pu"] > 1.1 and f["thd_percent"] > 5),
    ("Harmonics+Transient", lambda f: f["thd_percent"] > 5 and f["max_sample_jump_pu"] > 0.3),
])
def test_disturbances_show_their_signature(kind, check):
    for seed in range(5):
        assert check(extract_features(make_signal(kind, 0.3, 0.005, rng(seed)))), (kind, seed)


def test_severity_makes_a_sag_deeper():
    mild = extract_features(make_signal("Sag", 0.0, 0.0, rng(1)))["min_rms_pu"]
    severe = extract_features(make_signal("Sag", 1.0, 0.0, rng(1)))["min_rms_pu"]
    assert severe < mild
