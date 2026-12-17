"""Train both models, evaluate them and save everything to models/.

Run once before the lecture (the app also does this automatically on its first run):
    python scripts/train_model.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so "import pq" works

from pq.evaluate import evaluate_all  # noqa: E402
from pq.model import EVAL_PATH, MODEL_PATH, save, train_models  # noqa: E402


def main():
    start = time.time()
    bundle, X_test, y_test = train_models()
    results = evaluate_all(bundle, X_test, y_test)
    save(bundle, results)
    for name, r in results["models"].items():
        print(f"{name:20s} held-out accuracy: {r['accuracy']:.3f}")
    print("\nAccuracy versus noise level:")
    print(results["noise_sweep"].pivot(index="noise_pu", columns="model", values="accuracy").round(3))
    print(f"\nSaved {MODEL_PATH.name} and {EVAL_PATH.name} in {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
