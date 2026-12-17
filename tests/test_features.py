import numpy as np
import pytest

from pq.features import FEATURE_NAMES, extract_features, feature_vector, harmonic_spectrum
from pq.signals import N_CYCLE, make_signal, t


def clean_sine():
    return np.sin(2 * np.pi * 50 * t)


def test_feature_dict_follows_the_single_feature_list():
    assert list(extract_features(clean_sine())) == FEATURE_NAMES
    assert len(feature_vector(clean_sine())) == len(FEATURE_NAMES)


def test_pure_sine_values():
    f = extract_features(clean_sine())
    assert f["min_rms_pu"] == pytest.approx(1.0, abs=1e-6)
    assert f["thd_percent"] == pytest.approx(0.0, abs=1e-6)
    assert f["crest_factor"] == pytest.approx(np.sqrt(2), abs=1e-3)
    assert f["dominant_harmonic_order"] == 1
    assert f["hf_energy_ratio"] < 1e-6


def test_known_thd_and_dominant_order():
    v = clean_sine() + 0.10 * np.sin(2 * np.pi * 250 * t)   # 10 % fifth harmonic
    f = extract_features(v)
    assert f["thd_percent"] == pytest.approx(10.0, abs=0.01)
    assert f["dominant_harmonic_order"] == 5
    assert harmonic_spectrum(v)[4] == pytest.approx(0.10, abs=1e-6)


def test_transient_raises_high_frequency_energy():
    rng = np.random.default_rng(0)
    normal = extract_features(make_signal("Normal", 0.5, 0.005, rng))["hf_energy_ratio"]
    transient = extract_features(make_signal("Transient", 0.5, 0.005, rng))["hf_energy_ratio"]
    assert transient > 10 * max(normal, 1e-4)


def test_works_on_longer_windows():
    v = np.sin(2 * np.pi * 50 * np.arange(N_CYCLE * 20) / 6400)
    assert extract_features(v)["min_rms_pu"] == pytest.approx(1.0, abs=1e-6)


def test_too_short_signal_is_rejected():
    with pytest.raises(ValueError):
        extract_features(np.zeros(10))


def test_saved_model_uses_the_same_feature_list(bundle):
    assert bundle["feature_names"] == FEATURE_NAMES
