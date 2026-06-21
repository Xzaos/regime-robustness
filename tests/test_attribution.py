import pytest

from regimes.attribution import (
    conditional_performance,
    regime_dependent_signal,
    transition_analysis,
)
from regimes.features import compute_regime_features, generate_regime_data
from regimes.hmm import fit_regime_hmm


@pytest.fixture(scope="module")
def regime_data():
    return generate_regime_data(n_days=1260, seed=42)


@pytest.fixture(scope="module")
def hmm_labels(regime_data):
    features = compute_regime_features(regime_data["prices"])
    result = fit_regime_hmm(features, n_states=2, n_restarts=5, seed=42)
    return result["labels"]


@pytest.fixture(scope="module")
def signal(regime_data):
    return regime_dependent_signal(regime_data["prices"], regime_data["true_regime"])


@pytest.fixture(scope="module")
def perf(regime_data, signal, hmm_labels):
    return conditional_performance(
        regime_data["returns"], signal, hmm_labels
    )


@pytest.fixture(scope="module")
def trans(regime_data, signal, hmm_labels):
    return transition_analysis(
        regime_data["returns"], signal, hmm_labels, window=5
    )


def test_conditional_performance_one_row_per_regime(perf, hmm_labels):
    n_unique = hmm_labels.nunique()
    assert len(perf) == n_unique


def test_high_vol_sharpe_exceeds_low_vol_sharpe(perf):
    """Signal is constructed to be active only in high-vol periods.

    The HMM-conditioned Sharpe for regime 1 must exceed regime 0's Sharpe.
    If this fails, either the HMM mislabeled regimes or attribution is broken.
    """
    sharpe_low = perf.loc[0, "sharpe"]
    sharpe_high = perf.loc[1, "sharpe"]
    assert sharpe_high > sharpe_low, (
        f"Expected regime-1 Sharpe ({sharpe_high:.3f}) > "
        f"regime-0 Sharpe ({sharpe_low:.3f})"
    )


def test_turnover_non_negative(perf):
    assert (perf["turnover"] >= 0).all()


def test_hit_rate_in_range(perf):
    valid = perf["hit_rate"].dropna()
    assert (valid >= 0).all() and (valid <= 1).all()


def test_transition_analysis_non_negative_transitions(trans):
    assert trans["n_transitions"] >= 0


def test_transition_analysis_keys(trans):
    assert set(trans.keys()) == {
        "pre_transition_sharpe",
        "post_transition_sharpe",
        "n_transitions",
    }


def test_signal_zeroed_in_low_vol(regime_data, signal):
    """Signal must be identically zero on all true low-vol days."""
    low_vol_mask = regime_data["true_regime"] == 0
    common = signal.index.intersection(low_vol_mask.index)
    assert (signal.reindex(common)[low_vol_mask.reindex(common)] == 0).all()


def test_signal_values_in_valid_set(signal):
    unique = set(signal.dropna().unique())
    assert unique.issubset({-1.0, 0.0, 1.0})


def test_conditional_performance_returns_dataframe(perf):
    import pandas as pd
    assert isinstance(perf, pd.DataFrame)


def test_n_transitions_positive(trans):
    """Synthetic data has many regime switches -- at least one must be found."""
    assert trans["n_transitions"] > 0
