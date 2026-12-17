"""Honest model evaluation: confusion matrix, per-class report, feature importances
and accuracy versus noise level. Everything here is computed once (in
scripts/train_model.py or on the app's first run) and saved, so the app stays fast.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from pq.features import FEATURE_NAMES
from pq.model import SEED, build_dataset

MODEL_NAMES = {"rf": "Random forest", "logreg": "Logistic regression"}
# Noise std (pu) for the sweep. Training only saw 0.002-0.02, so the right-hand
# side of the chart is deliberately outside what the model has learned.
NOISE_LEVELS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]


def evaluate_model(model, X_test, y_test, classes):
    """Accuracy, confusion matrix (rows = true, columns = predicted) and report table."""
    pred = model.predict(X_test)
    report = classification_report(y_test, pred, labels=classes, output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "confusion": confusion_matrix(y_test, pred, labels=classes),
        "report": pd.DataFrame(report).T.round(3),
    }


def feature_importances(rf):
    """Mean decrease in impurity from the random forest, largest first."""
    s = pd.Series(rf.feature_importances_, index=FEATURE_NAMES, name="importance")
    return s.sort_values(ascending=False)


def noise_sweep(bundle, levels=NOISE_LEVELS, samples_per_class=40, seed=SEED + 1):
    """Accuracy of each model on fresh test signals generated at each fixed noise level."""
    rows = []
    for noise in levels:
        X, y = build_dataset(samples_per_class, noise_range=(noise, noise), seed=seed)
        for key, name in MODEL_NAMES.items():
            rows.append({"noise_pu": noise, "model": name,
                         "accuracy": float(accuracy_score(y, bundle[key].predict(X)))})
    return pd.DataFrame(rows)


def evaluate_all(bundle, X_test, y_test):
    """Everything the Model quality tab shows, in one dictionary."""
    classes = bundle["classes"]
    return {
        "classes": classes,
        "models": {name: evaluate_model(bundle[key], X_test, y_test, classes)
                   for key, name in MODEL_NAMES.items()},
        "importances": feature_importances(bundle["rf"]),
        "noise_sweep": noise_sweep(bundle),
        "train_noise": bundle["train_noise"],
        "n_test": len(y_test),
    }


def most_confused(confusion, classes, top=3):
    """The largest off-diagonal cells: which true class is mistaken for which."""
    cm = np.array(confusion, dtype=int)
    np.fill_diagonal(cm, 0)
    pairs = [(cm[i, j], classes[i], classes[j]) for i in range(len(classes))
             for j in range(len(classes)) if cm[i, j] > 0]
    return sorted(pairs, reverse=True)[:top]
