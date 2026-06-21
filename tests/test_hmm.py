import pytest

from regimes.features import compute_regime_features, generate_regime_data
from regimes.hmm import fit_regime_hmm, regime_accuracy


@pytest.fixture(scope="module")
def regime_data():
    return generate_regime_data(n_days=1260, seed=42)


@pytest.fixture(scope="module")
def features(regime_data):
    return compute_regime_features(regime_data["prices"])


@pytest.fixture(scope="module")
def hmm_result(features):
    return fit_regime_hmm(features, n_states=2, n_restarts=5, seed=42)


def test_regime_accuracy_above_threshold(hmm_result, regime_data, features):
    """HMM must recover ground-truth labels with accuracy > 0.80.

    Transition boundaries are fuzzy by design (the HMM sees smoothed
    rolling features, not the true day-of-switch), so 1.0 is not a
    realistic bar.  0.80 is a meaningful recovery threshold for a model
    that has no access to true_regime during fitting.
    """
    acc = regime_accuracy(hmm_result["labels"], regime_data["true_regime"])
    assert acc > 0.80, f"regime_accuracy {acc:.3f} is below 0.80"


def test_label_stability_in_range(hmm_result):
    stab = hmm_result["label_stability"]
    assert 0.0 <= stab <= 1.0, f"label_stability {stab} outside [0, 1]"


def test_labels_length_matches_features(hmm_result, features):
    assert len(hmm_result["labels"]) == len(features)


def test_labels_only_contain_valid_states(hmm_result):
    unique = set(hmm_result["labels"].unique())
    assert unique.issubset({0, 1})


def test_canonicalization_state1_higher_vol(features):
    """Canonicalization must hold across two fits with different seeds.

    If label-switching is correctly solved, both fits should independently
    assign higher mean rolling_vol to state 1.
    """
    for seed in (42, 99):
        result = fit_regime_hmm(features, n_states=2, n_restarts=3, seed=seed)
        labels = result["labels"]
        mean_vol_0 = features.loc[labels == 0, "rolling_vol"].mean()
        mean_vol_1 = features.loc[labels == 1, "rolling_vol"].mean()
        assert mean_vol_1 > mean_vol_0, (
            f"seed={seed}: state 1 mean vol ({mean_vol_1:.4f}) not greater "
            f"than state 0 mean vol ({mean_vol_0:.4f}) -- canonicalization failed"
        )


def test_regime_accuracy_is_float(hmm_result, regime_data):
    acc = regime_accuracy(hmm_result["labels"], regime_data["true_regime"])
    assert isinstance(acc, float)
    assert 0.0 <= acc <= 1.0


def test_result_keys(hmm_result):
    assert set(hmm_result.keys()) == {"model", "labels", "label_stability"}
