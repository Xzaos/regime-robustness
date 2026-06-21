"""
End-to-end regime robustness study.

Runs the full pipeline on synthetic data with known ground truth, prints
results at each stage, saves two figures, and closes with an honest verdict
distinguishing what this study found from what would be needed to trade on it.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from regimes.attribution import (
    conditional_performance,
    regime_dependent_signal,
    transition_analysis,
)
from regimes.features import compute_regime_features, generate_regime_data
from regimes.hmm import fit_regime_hmm, regime_accuracy
from regimes.plots import plot_regime_equity_curve, plot_regime_performance_bars

FIGURES = pathlib.Path(__file__).resolve().parents[1] / "figures"
FIGURES.mkdir(exist_ok=True)

DIVIDER = "-" * 60


def main() -> None:
    print(DIVIDER)
    print("STEP 1 -- Generate synthetic data")
    print(DIVIDER)
    data = generate_regime_data(n_days=1260, seed=42)
    prices = data["prices"]
    true_regime = data["true_regime"]
    returns = data["returns"]

    regime_counts = true_regime.value_counts().sort_index()
    print(f"Total days   : {len(prices)}")
    print(f"Low-vol days : {regime_counts.get(0, 0)}")
    print(f"High-vol days: {regime_counts.get(1, 0)}")

    print()
    print(DIVIDER)
    print("STEP 2 -- Compute rolling features")
    print(DIVIDER)
    features = compute_regime_features(prices, vol_window=21, return_window=21)
    print(f"Feature rows after warmup: {len(features)}")
    print(features.describe().round(4).to_string())

    print()
    print(DIVIDER)
    print("STEP 3 -- Fit Hidden Markov Model")
    print(DIVIDER)
    hmm_result = fit_regime_hmm(features, n_states=2, n_restarts=5, seed=42)
    labels = hmm_result["labels"]
    stability = hmm_result["label_stability"]
    acc = regime_accuracy(labels, true_regime)

    print(f"Label stability (fraction of restarts agreeing): {stability:.3f}")
    print(f"Regime accuracy vs ground truth               : {acc:.3f}")
    print()
    predicted_counts = labels.value_counts().sort_index()
    print("Predicted regime distribution:")
    for r, n in predicted_counts.items():
        print(f"  Regime {r}: {n} days")

    print()
    print(DIVIDER)
    print("STEP 4 -- Build regime-dependent signal and measure performance")
    print(DIVIDER)
    signal = regime_dependent_signal(prices, true_regime)
    perf = conditional_performance(returns, signal, labels)

    print("Per-regime signal performance (conditioned on HMM-predicted labels):")
    print()
    print(perf.round(4).to_string())

    print()
    print(DIVIDER)
    print("STEP 5 -- Transition analysis")
    print(DIVIDER)
    trans = transition_analysis(returns, signal, labels, window=5)
    print(f"Regime transitions detected : {trans['n_transitions']}")
    print(f"Pre-transition Sharpe       : {trans['pre_transition_sharpe']:.3f}")
    print(f"Post-transition Sharpe      : {trans['post_transition_sharpe']:.3f}")
    print()
    print("NOTE: Performance near transitions reflects regime ambiguity --")
    print("the HMM's smoothed features lag the true switch point, so the")
    print("signal may be positioned for the old regime while returns are")
    print("already driven by the new one.  This is expected and honest.")

    print()
    print(DIVIDER)
    print("STEP 6 -- Save figures")
    print(DIVIDER)
    equity_path = str(FIGURES / "equity_curve.png")
    bars_path = str(FIGURES / "sharpe_bars.png")
    plot_regime_equity_curve(prices, labels, equity_path)
    plot_regime_performance_bars(perf, bars_path)
    print(f"Saved: {equity_path}")
    print(f"Saved: {bars_path}")

    print()
    print(DIVIDER)
    print("VERDICT")
    print(DIVIDER)
    print()
    print("WHAT THIS STUDY FOUND (descriptive)")
    print("  The HMM recovered the two synthetic regimes with accuracy")
    print(f"  {acc:.1%} against known ground truth (label stability {stability:.2f}).")
    print()
    sharpe_low = perf.loc[0, "sharpe"]
    sharpe_high = perf.loc[1, "sharpe"]
    print("  Conditioned on HMM-predicted labels, the signal delivered")
    print(f"  annualized Sharpe {sharpe_low:.2f} in the low-vol regime and")
    print(f"  {sharpe_high:.2f} in the high-vol regime -- consistent with its")
    print("  by-construction concentration in high-vol periods.")
    print()
    print("WHAT THIS DOES NOT MEAN (causal / tradable)")
    print("  The HMM was fitted on the full sample before any label was")
    print("  assigned.  Every regime label therefore uses information from")
    print("  dates AFTER the day being labeled.  This is look-ahead bias.")
    print()
    print("  Conditioning on these labels is valid for DESCRIPTIVE analysis --")
    print("  understanding where edge concentrated in hindsight -- but it is")
    print("  NOT a tradable strategy.  A live implementation would require")
    print("  an online (causal) regime filter that uses only past data at")
    print("  each point in time, e.g. a rolling-window HMM or a real-time")
    print("  volatility threshold rule.")
    print()
    print("  That step is explicitly out of scope here.  This study is a")
    print("  diagnostic, not a signal.")
    print(DIVIDER)


if __name__ == "__main__":
    main()
