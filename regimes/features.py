"""
Synthetic price generation and feature engineering for regime analysis.

generate_regime_data constructs two interleaved regime blocks with known
ground-truth labels, making the HMM recovery step verifiable: we know
exactly which days are low-vol vs high-vol, so we can score the model's
regime assignments against a reference rather than relying on subjective
visual inspection.

The two regimes are deliberately extreme relative to each other:
  - Low-vol  : annualized vol ~12%, near-zero drift -> quiet, mean-reverting feel
  - High-vol : annualized vol ~35%, positive autocorrelation injected via a
               trending GBM construction -> regime the momentum signal will love

Because the signal in attribution.py is ZEROED OUT in low-vol periods and
active in high-vol periods, any conditional-performance analysis that correctly
separates the regimes should show a stark Sharpe difference between states.
"""

import numpy as np
import pandas as pd


def generate_regime_data(n_days: int = 1260, seed: int = 42) -> dict:
    """Generate synthetic OHLC-style price data with two distinct, known regimes.

    Regime blocks alternate between low-vol (annualized ~12%) and high-vol
    (annualized ~35%) periods.  Block lengths are drawn uniformly from
    [60, 120] days so the HMM cannot exploit a fixed periodicity.

    High-vol blocks use a trending GBM: each daily return has a positive
    fraction of the previous day's return added back, creating the momentum
    autocorrelation that the demo signal is designed to capture.

    Parameters
    ----------
    n_days:
        Total number of trading days to simulate.
    seed:
        NumPy random seed for full reproducibility.

    Returns
    -------
    dict with keys:
        "prices"      : pd.Series, simulated closing prices indexed by date
        "true_regime" : pd.Series, integer labels (0=low-vol, 1=high-vol)
        "returns"     : pd.Series, daily log returns
    """
    rng = np.random.default_rng(seed)

    LOW_VOL_ANNUAL = 0.12
    HIGH_VOL_ANNUAL = 0.35
    TRADING_DAYS = 252

    low_vol_daily = LOW_VOL_ANNUAL / np.sqrt(TRADING_DAYS)
    high_vol_daily = HIGH_VOL_ANNUAL / np.sqrt(TRADING_DAYS)

    MOMENTUM_CARRY = 0.25

    returns = np.zeros(n_days)
    true_regime = np.zeros(n_days, dtype=int)

    day = 0
    regime = 0
    prev_shock = 0.0

    while day < n_days:
        block_len = int(rng.integers(60, 121))
        block_len = min(block_len, n_days - day)

        if regime == 0:
            shocks = rng.normal(0.0, low_vol_daily, size=block_len)
            returns[day : day + block_len] = shocks
            true_regime[day : day + block_len] = 0
            prev_shock = shocks[-1]
        else:
            shocks = np.zeros(block_len)
            for i in range(block_len):
                raw = rng.normal(0.0, high_vol_daily)
                shocks[i] = raw + MOMENTUM_CARRY * prev_shock
                prev_shock = shocks[i]
            returns[day : day + block_len] = shocks
            true_regime[day : day + block_len] = 1

        day += block_len
        regime = 1 - regime

    log_returns = returns
    prices = 100.0 * np.exp(np.cumsum(log_returns))

    index = pd.bdate_range(start="2015-01-02", periods=n_days)

    return {
        "prices": pd.Series(prices, index=index, name="price"),
        "true_regime": pd.Series(true_regime, index=index, name="true_regime"),
        "returns": pd.Series(log_returns, index=index, name="returns"),
    }


def compute_regime_features(
    prices: pd.Series,
    vol_window: int = 21,
    return_window: int = 21,
) -> pd.DataFrame:
    """Compute rolling features used as HMM observations.

    Parameters
    ----------
    prices:
        Daily closing price series.
    vol_window:
        Look-back window (trading days) for volatility and range estimates.
    return_window:
        Look-back window for cumulative return.

    Returns
    -------
    pd.DataFrame with columns:
        rolling_vol    : annualized realized volatility (std of log returns)
        rolling_return : cumulative log return over the window
        rolling_range  : (rolling_max - rolling_min) / rolling_min, a
                         high-low range proxy that captures directional
                         extremes independently of vol
    """
    log_ret = np.log(prices).diff()

    rolling_vol = (
        log_ret.rolling(vol_window).std() * np.sqrt(252)
    ).rename("rolling_vol")

    rolling_return = (
        np.log(prices).diff(return_window)
    ).rename("rolling_return")

    rolling_max = prices.rolling(vol_window).max()
    rolling_min = prices.rolling(vol_window).min()
    rolling_range = ((rolling_max - rolling_min) / rolling_min).rename(
        "rolling_range"
    )

    features = pd.concat([rolling_vol, rolling_return, rolling_range], axis=1)
    return features.dropna()
