"""Train, save, load and use the classifiers.

Two models are trained on exactly the same features:
  * random forest      - the main model used by the app and the agent
  * logistic regression - a simple linear baseline to compare against
Both are saved with joblib in models/ so the app starts fast.
"""
import logging
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pq.features import FEATURE_NAMES, feature_vector
from pq.signals import CLASSES, make_signal

log = logging.getLogger(__name__)

SEED = 0                                # one seed for the whole training pipeline
TRAIN_NOISE = (0.002, 0.02)             # noise range (pu) seen during training
# Model quality charts, drawn once at training time by pq/charts.py (file names inside models/).
CHART_FILES = {
    "noise": "chart_noise.png",
    "importances": "chart_importances.png",
    "Random forest": "chart_confusion_rf.png",
    "Logistic regression": "chart_confusion_logreg.png",
}
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODEL_DIR / "pq_model.joblib"
EVAL_PATH = MODEL_DIR / "eval_results.joblib"


def build_dataset(samples_per_class=300, noise_range=TRAIN_NOISE, seed=SEED):
    """Random severity (0-1) and random noise for every signal. Returns X (array), y (list)."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for label in CLASSES:
        for _ in range(samples_per_class):
            noise = rng.uniform(*noise_range)
            X.append(feature_vector(make_signal(label, rng.random(), noise, rng)))
            y.append(label)
    return np.array(X), y


def train_models(samples_per_class=300, seed=SEED):
    """Train both models on 75 % of the data. Returns (bundle, X_test, y_test)."""
    X, y = build_dataset(samples_per_class, seed=seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    rf = RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=1).fit(Xtr, ytr)
    # Logistic regression needs scaled inputs; the pipeline does that for us.
    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=seed))
    logreg.fit(Xtr, ytr)
    bundle = {
        "rf": rf,
        "logreg": logreg,
        "feature_names": list(FEATURE_NAMES),
        "classes": list(CLASSES),
        "train_noise": TRAIN_NOISE,
        "seed": seed,
        "sklearn_version": sklearn.__version__,
    }
    return bundle, Xte, yte


def save(bundle, results, model_path=MODEL_PATH, eval_path=EVAL_PATH):
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path, compress=3)
    joblib.dump(results, eval_path)
    from pq.charts import save_charts  # matplotlib is only needed at training time
    save_charts(results, Path(model_path).parent)


def charts_exist(folder):
    """True if all four Model quality PNGs are present (see pq/charts.py)."""
    return all((Path(folder) / name).exists() for name in CHART_FILES.values())


def bundle_is_current(bundle):
    """A saved model is only usable if it matches today's feature list, classes and scikit-learn.

    A model pickled by another scikit-learn version may load with warnings or give wrong
    answers, so we simply retrain (about 10 s) instead.
    """
    return (bundle.get("feature_names") == FEATURE_NAMES and bundle.get("classes") == CLASSES
            and bundle.get("sklearn_version") == sklearn.__version__)


def load(model_path=MODEL_PATH, eval_path=EVAL_PATH):
    """Return (bundle, results), or (None, None) if the files are missing or out of date."""
    if not (Path(model_path).exists() and Path(eval_path).exists()):
        return None, None
    try:
        bundle, results = joblib.load(model_path), joblib.load(eval_path)
    except Exception:  # noqa: BLE001 - a cache file we can always rebuild; retrain instead
        log.warning("Saved model could not be loaded; retraining.", exc_info=True)
        return None, None
    if not bundle_is_current(bundle):
        return None, None
    if not charts_exist(Path(model_path).parent):  # e.g. someone deleted the PNGs
        from pq.charts import save_charts
        save_charts(results, Path(model_path).parent)
    return bundle, results


def load_or_train(model_path=MODEL_PATH, eval_path=EVAL_PATH):
    """Fast path: load from disk. Slow path (first run only): train, evaluate, save."""
    bundle, results = load(model_path, eval_path)
    if bundle is None:
        from pq.evaluate import evaluate_all  # imported here to avoid a circular import
        bundle, Xte, yte = train_models()
        results = evaluate_all(bundle, Xte, yte)
        save(bundle, results, model_path, eval_path)
    return bundle, results


def classify(bundle, v, which="rf"):
    """Classify one signal. Returns label, confidence and the top 3 candidates."""
    model = bundle[which]
    probs = model.predict_proba([feature_vector(v)])[0]
    order = np.argsort(probs)[::-1]
    return {
        "label": str(model.classes_[order[0]]),
        "confidence": round(float(probs[order[0]]), 3),
        "top3": [{"label": str(model.classes_[i]), "probability": round(float(probs[i]), 3)}
                 for i in order[:3]],
        "model": "random forest" if which == "rf" else "logistic regression",
    }
