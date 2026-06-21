import pytest

from regimes.features import compute_regime_features, generate_regime_data


@pytest.fixture(scope="module")
def regime_data():
    return generate_regime_data(n_days=1260, seed=42)


def test_prices_length(regime_data):
    assert len(regime_data["prices"]) == 1260


def test_returns_length(regime_data):
    assert len(regime_data["returns"]) == 1260


def test_true_regime_length(regime_data):
    assert len(regime_data["true_regime"]) == 1260


def test_true_regime_labels(regime_data):
    unique = set(regime_data["true_regime"].unique())
    assert unique == {0, 1}


def test_high_vol_regime_has_higher_rolling_vol(regime_data):
    """Rolling vol computed on the raw returns must be higher in regime 1 blocks."""
    prices = regime_data["prices"]
    true_regime = regime_data["true_regime"]

    features = compute_regime_features(prices, vol_window=21, return_window=21)
    aligned_regime = true_regime.reindex(features.index)

    mean_vol_low = features.loc[aligned_regime == 0, "rolling_vol"].mean()
    mean_vol_high = features.loc[aligned_regime == 1, "rolling_vol"].mean()

    assert mean_vol_high > mean_vol_low, (
        f"Expected high-vol regime mean vol ({mean_vol_high:.4f}) > "
        f"low-vol regime mean vol ({mean_vol_low:.4f})"
    )


def test_compute_regime_features_no_nan(regime_data):
    features = compute_regime_features(
        regime_data["prices"], vol_window=21, return_window=21
    )
    assert not features.isnull().any().any(), "Features contain NaN after warmup drop"


def test_compute_regime_features_columns(regime_data):
    features = compute_regime_features(regime_data["prices"])
    assert set(features.columns) == {"rolling_vol", "rolling_return", "rolling_range"}


def test_compute_regime_features_length_after_warmup(regime_data):
    vol_window = 21
    return_window = 21
    features = compute_regime_features(
        regime_data["prices"],
        vol_window=vol_window,
        return_window=return_window,
    )
    warmup = max(vol_window, return_window)
    assert len(features) <= 1260 - warmup + 1


def test_rolling_vol_positive(regime_data):
    features = compute_regime_features(regime_data["prices"])
    assert (features["rolling_vol"] > 0).all()


def test_rolling_range_non_negative(regime_data):
    features = compute_regime_features(regime_data["prices"])
    assert (features["rolling_range"] >= 0).all()
