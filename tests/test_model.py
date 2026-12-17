import numpy as np
from sklearn.metrics import accuracy_score

from pq.model import build_dataset, classify
from pq.signals import CLASSES, make_signal

MIN_ACCURACY = 0.90


def test_held_out_accuracy_is_above_minimum(models):
    _, results = models
    assert results["models"]["Random forest"]["accuracy"] >= MIN_ACCURACY
    assert results["models"]["Logistic regression"]["accuracy"] >= 0.80


def test_accuracy_on_fresh_signals(bundle):
    X, y = build_dataset(samples_per_class=20, seed=123)       # seed never used in training
    assert accuracy_score(y, bundle["rf"].predict(X)) >= MIN_ACCURACY


def test_accuracy_drops_as_noise_increases(models):
    sweep = models[1]["noise_sweep"]
    rf = sweep[sweep["model"] == "Random forest"].set_index("noise_pu")["accuracy"]
    assert rf[0.01] >= MIN_ACCURACY
    assert rf[0.5] < rf[0.01] - 0.3


def test_confusion_matrix_shape(models):
    cm = models[1]["models"]["Random forest"]["confusion"]
    assert np.asarray(cm).shape == (len(CLASSES), len(CLASSES))


def test_classify_returns_label_confidence_and_top3(bundle):
    r = classify(bundle, make_signal("Sag", 0.8, 0.005, np.random.default_rng(2)))
    assert r["label"] == "Sag"
    assert 0 <= r["confidence"] <= 1
    assert [c["label"] for c in r["top3"]][0] == r["label"]
    assert len(r["top3"]) == 3


def test_first_run_trains_and_saves_everything(tmp_path):
    """Simulates the app's very first start: no models/ folder yet."""
    from pq.model import CHART_FILES, load, load_or_train
    model_path, eval_path = tmp_path / "m.joblib", tmp_path / "e.joblib"
    assert load(model_path, eval_path) == (None, None)
    bundle, results = load_or_train(model_path, eval_path)
    assert model_path.exists() and eval_path.exists()
    assert all((tmp_path / f).exists() for f in CHART_FILES.values())
    assert load(model_path, eval_path)[0] is not None          # second start: fast path


def test_stale_model_is_not_used(bundle):
    from pq.model import bundle_is_current
    assert bundle_is_current(bundle)
    assert not bundle_is_current({**bundle, "feature_names": ["min_rms_pu"]})


def test_model_from_other_sklearn_version_or_corrupt_file_is_not_used(bundle, tmp_path):
    from pq.model import bundle_is_current, load
    assert not bundle_is_current({**bundle, "sklearn_version": "0.0.1"})
    (tmp_path / "m.joblib").write_bytes(b"not a pickle")
    (tmp_path / "e.joblib").write_bytes(b"not a pickle")
    assert load(tmp_path / "m.joblib", tmp_path / "e.joblib") == (None, None)
