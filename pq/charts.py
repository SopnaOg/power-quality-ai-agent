"""Matplotlib charts for the Model quality tab.

They are drawn ONCE, when the model is trained, and saved as PNG files in models/.
The app just shows the images, so moving a slider does not redraw them (that took ~1 s).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")           # no window: Streamlit draws the figure itself
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from pq.model import CHART_FILES  # noqa: E402

# One fixed colour per model, used on every chart (colour follows the model, not its rank).
MODEL_COLORS = {"Random forest": "#257de0", "Logistic regression": "#f47230"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def noise_chart(sweep, train_noise):
    """Accuracy versus noise level, one line per model, with the training range shaded."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.axvspan(*train_noise, color="#f0f0f0", zorder=0)
    mid = (train_noise[0] * train_noise[1]) ** 0.5          # middle of the band on a log axis
    ax.text(mid, 0.6, "noise range\nseen in training", color=MUTED, fontsize=8, ha="center")
    for name, group in sweep.groupby("model"):
        x = group["noise_pu"].replace(0, 0.002)          # log axis cannot show 0
        ax.plot(x, group["accuracy"], marker="o", markersize=6, linewidth=2,
                color=MODEL_COLORS[name], label=name)
        nudge = 7 if group["accuracy"].iloc[-1] > 0.12 else -7    # keep the two end labels apart
        ax.annotate(name, (x.iloc[-1], group["accuracy"].iloc[-1]), xytext=(6, nudge),
                    textcoords="offset points", color=INK, fontsize=8, va="center")
    chance = 1 / 11
    ax.axhline(chance, color=MUTED, linestyle=":", linewidth=1)
    ax.text(0.0022, chance + 0.02, "chance (1 in 11)", color=MUTED, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("noise standard deviation (pu, log scale; 0 plotted at 0.002)", color=INK, fontsize=9)
    ax.set_ylabel("accuracy", color=INK, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0.0018, 1.2)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 0.12))
    _style(ax)
    fig.tight_layout()
    return fig


def confusion_chart(cm, classes):
    """Confusion matrix as a single-hue heat map. Rows = true class, columns = predicted."""
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(7, 5.6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    ax.set_xlabel("predicted", color=INK, fontsize=9)
    ax.set_ylabel("true", color=INK, fontsize=9)
    threshold = cm.max() / 2
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > threshold else INK)
    fig.tight_layout()
    return fig


def importance_chart(importances):
    """Horizontal bars, largest feature at the top."""
    s = importances.sort_values()
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(s.index, s.values, color=MODEL_COLORS["Random forest"], height=0.6)
    for y, val in enumerate(s.values):
        ax.text(val + 0.005, y, f"{val:.2f}", va="center", fontsize=8, color=INK)
    ax.set_xlabel("importance (mean decrease in impurity)", color=INK, fontsize=9)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    return fig


def save_charts(results, folder):
    """Draw every Model quality chart and save it as a PNG in `folder`."""
    figures = {
        "noise": noise_chart(results["noise_sweep"], results["train_noise"]),
        "importances": importance_chart(results["importances"]),
    }
    for name, r in results["models"].items():
        figures[name] = confusion_chart(r["confusion"], results["classes"])
    for key, fig in figures.items():
        fig.savefig(Path(folder) / CHART_FILES[key], dpi=110)
        plt.close(fig)
