"""Matplotlib visualizations for regime analysis."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

REGIME_COLORS = {0: "#cce5ff", 1: "#ffd5d5"}
REGIME_LABELS = {0: "Low-vol (regime 0)", 1: "High-vol (regime 1)"}


def _shade_regimes(ax: plt.Axes, regime_labels: pd.Series) -> None:
    """Fill axis background with regime color bands."""
    index = regime_labels.index
    changes = np.where(np.diff(regime_labels.values) != 0)[0] + 1
    boundaries = [0] + list(changes) + [len(regime_labels)]

    for start, end in zip(boundaries[:-1], boundaries[1:]):
        regime = int(regime_labels.iloc[start])
        ax.axvspan(
            index[start],
            index[end - 1],
            color=REGIME_COLORS[regime],
            alpha=0.6,
            linewidth=0,
        )


def plot_regime_equity_curve(
    prices: pd.Series,
    regime_labels: pd.Series,
    save_path: str,
) -> None:
    """Plot price series with background shading by regime.

    Light blue = low-vol regime (0), light red = high-vol regime (1).

    Parameters
    ----------
    prices:
        Daily closing price series.
    regime_labels:
        Integer regime label per day (from fit_regime_hmm["labels"]).
    save_path:
        Full path (including filename) where the PNG is written.
    """
    common = prices.index.intersection(regime_labels.index)
    prices = prices.reindex(common)
    regime_labels = regime_labels.reindex(common)

    fig, ax = plt.subplots(figsize=(12, 4))

    _shade_regimes(ax, regime_labels)
    ax.plot(prices.index, prices.values, color="#1a1a2e", linewidth=0.9, zorder=3)

    patches = [
        mpatches.Patch(color=REGIME_COLORS[r], alpha=0.7, label=REGIME_LABELS[r])
        for r in sorted(REGIME_COLORS)
    ]
    ax.legend(handles=patches, loc="upper left", fontsize=8, framealpha=0.8)

    ax.set_title("Simulated Price with HMM Regime Shading", fontsize=11)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.tick_params(axis="x", labelrotation=30)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_regime_performance_bars(
    conditional_perf: pd.DataFrame,
    save_path: str,
) -> None:
    """Bar chart of annualized Sharpe ratio per regime.

    Parameters
    ----------
    conditional_perf:
        DataFrame returned by conditional_performance, indexed by regime label.
    save_path:
        Full path (including filename) where the PNG is written.
    """
    regimes = conditional_perf.index.tolist()
    sharpes = conditional_perf["sharpe"].tolist()
    colors = [REGIME_COLORS.get(int(r), "#cccccc") for r in regimes]
    labels = [REGIME_LABELS.get(int(r), f"Regime {r}") for r in regimes]

    fig, ax = plt.subplots(figsize=(6, 4))

    bars = ax.bar(labels, sharpes, color=colors, edgecolor="#333333", linewidth=0.8)

    for bar, val in zip(bars, sharpes):
        if not np.isnan(val):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.02 * max(abs(v) for v in sharpes if not np.isnan(v)),
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.axhline(0, color="#333333", linewidth=0.7, linestyle="--")
    ax.set_title("Annualized Sharpe by HMM Regime", fontsize=11)
    ax.set_ylabel("Sharpe Ratio (annualized)")
    ax.tick_params(axis="x", labelrotation=10)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
