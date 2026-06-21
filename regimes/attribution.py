"""
Signal attribution across market regimes.

IMPORTANT -- contemporaneous vs causal conditioning
----------------------------------------------------
All regime labels used here come from a full-sample HMM fit: the model saw
the entire return history before assigning any label.  That means on any given
day the label reflects information from FUTURE data that would not have been
available in real time.

This makes the analysis DESCRIPTIVE / RETROSPECTIVE only.  It answers:
  "Given the regimes that existed in hindsight, where did the signal's edge
   concentrate?"

It does NOT answer:
  "Could I have known the regime in real time and traded on it?"

A tradable version would require an ONLINE (causal) regime filter -- for
example, a rolling-window HMM retrained only on past data, or a real-time
vol-threshold rule.  That is explicitly out of scope here but must be flagged
whenever results are interpreted.

regime_dependent_signal construction
--------------------------------------
The momentum signal (5-day return sign) is given full weight in high-vol
periods (true_regime == 1) and ZEROED OUT in low-vol periods
(true_regime == 0).  This is intentional and documented:

  By construction, the signal has edge only in high-vol regimes.  The
  conditional_performance function should therefore recover a stark Sharpe
  difference between regimes when conditioned on HMM-predicted labels.  If
  it does not, either the HMM failed to separate regimes or the attribution
  arithmetic is wrong -- both are detectable via the test suite.

  Using true_regime (ground truth) rather than HMM labels to CONSTRUCT the
  signal keeps the signal generation independent of the HMM.  The HMM labels
  are only used later in conditional_performance to condition the analysis.
"""

import numpy as np
import pandas as pd


def regime_dependent_signal(
    prices: pd.Series,
    true_regime: pd.Series,
) -> pd.Series:
    """Momentum signal active only during ground-truth high-vol periods.

    Sign of the 5-day log return, zeroed out on days where true_regime == 0.
    The zero-weight in low-vol periods is deliberate: it creates a signal
    whose edge is concentrated in high-vol regimes BY CONSTRUCTION, giving
    the conditional performance analysis a known answer to recover.

    Parameters
    ----------
    prices:
        Daily closing price series.
    true_regime:
        Ground-truth regime labels (0=low-vol, 1=high-vol) from
        generate_regime_data -- NOT the HMM predicted labels.

    Returns
    -------
    pd.Series of signal values in {-1, 0, +1}, same index as prices.
    """
    log_prices = np.log(prices)
    momentum = np.sign(log_prices.diff(5))
    signal = momentum.where(true_regime == 1, other=0.0)
    return signal.rename("signal")


def conditional_performance(
    returns: pd.Series,
    signal: pd.Series,
    regime_labels: pd.Series,
) -> pd.DataFrame:
    """Per-regime signal performance statistics.

    Uses HMM-predicted regime_labels (not ground truth) to condition the
    analysis -- this is the realistic use case where ground truth is absent.

    Parameters
    ----------
    returns:
        Daily log return series.
    signal:
        Signal series (e.g. from regime_dependent_signal).
    regime_labels:
        Integer regime label per day (from fit_regime_hmm["labels"]).

    Returns
    -------
    pd.DataFrame with one row per unique regime label and columns:
        regime         : regime index
        sharpe         : annualized Sharpe ratio of signal * next-day return
        hit_rate       : fraction of non-zero signal days with correct direction
        avg_return     : mean daily P&L (signal * next_return)
        turnover       : mean absolute day-over-day signal change
    """
    common = returns.index.intersection(signal.index).intersection(
        regime_labels.index
    )
    ret = returns.reindex(common)
    sig = signal.reindex(common)
    lab = regime_labels.reindex(common)

    next_ret = ret.shift(-1)
    pnl = sig * next_ret

    rows = []
    for regime in sorted(lab.unique()):
        mask = lab == regime
        r_pnl = pnl[mask].dropna()
        r_sig = sig[mask]
        r_ret = next_ret[mask].dropna()

        if len(r_pnl) < 2:
            sharpe = np.nan
        else:
            mean_pnl = r_pnl.mean()
            std_pnl = r_pnl.std(ddof=1)
            sharpe = (mean_pnl / std_pnl * np.sqrt(252)) if std_pnl > 0 else np.nan

        nonzero_mask = r_sig != 0
        if nonzero_mask.sum() == 0:
            hit_rate = np.nan
        else:
            correct = ((r_sig[nonzero_mask] > 0) & (r_ret[nonzero_mask] > 0)) | (
                (r_sig[nonzero_mask] < 0) & (r_ret[nonzero_mask] < 0)
            )
            hit_rate = float(correct.mean())

        avg_return = float(r_pnl.mean()) if len(r_pnl) > 0 else np.nan

        sig_values = r_sig.values.astype(float)
        turnover = float(np.mean(np.abs(np.diff(sig_values)))) if len(sig_values) > 1 else 0.0

        rows.append(
            {
                "regime": int(regime),
                "sharpe": sharpe,
                "hit_rate": hit_rate,
                "avg_return": avg_return,
                "turnover": turnover,
            }
        )

    return pd.DataFrame(rows).set_index("regime")


def transition_analysis(
    returns: pd.Series,
    signal: pd.Series,
    regime_labels: pd.Series,
    window: int = 5,
) -> dict:
    """Signal performance in the days surrounding regime transitions.

    Examines the `window` days immediately before and after each point
    where regime_labels changes value.  Performance typically degrades
    near transitions because:
      1. The HMM's smoothed features lag the true regime change.
      2. The signal may be positioned for the old regime while returns
         are already driven by the new one.
    Reporting this degradation honestly is part of a credible study.

    Parameters
    ----------
    returns:
        Daily log return series.
    signal:
        Signal series.
    regime_labels:
        Integer regime label per day.
    window:
        Number of days before and after each transition to examine.

    Returns
    -------
    dict with keys:
        "pre_transition_sharpe"  : annualized Sharpe in the pre-window
        "post_transition_sharpe" : annualized Sharpe in the post-window
        "n_transitions"          : total number of regime switches found
    """
    common = returns.index.intersection(signal.index).intersection(
        regime_labels.index
    )
    ret = returns.reindex(common)
    sig = signal.reindex(common)
    lab = regime_labels.reindex(common)

    next_ret = ret.shift(-1)
    pnl = (sig * next_ret).dropna()

    label_arr = lab.values
    transition_positions = np.where(np.diff(label_arr) != 0)[0] + 1

    n_transitions = int(len(transition_positions))

    pre_pnl: list[float] = []
    post_pnl: list[float] = []

    for pos in transition_positions:
        pre_start = max(0, pos - window)
        post_end = min(len(pnl), pos + window)

        pre_idx = pnl.index[pre_start:pos]
        post_idx = pnl.index[pos:post_end]

        pre_pnl.extend(pnl.reindex(pre_idx).dropna().tolist())
        post_pnl.extend(pnl.reindex(post_idx).dropna().tolist())

    def _sharpe(vals: list[float]) -> float:
        if len(vals) < 2:
            return np.nan
        arr = np.array(vals)
        std = arr.std(ddof=1)
        return float(arr.mean() / std * np.sqrt(252)) if std > 0 else np.nan

    return {
        "pre_transition_sharpe": _sharpe(pre_pnl),
        "post_transition_sharpe": _sharpe(post_pnl),
        "n_transitions": n_transitions,
    }
