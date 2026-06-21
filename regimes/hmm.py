"""
Hidden Markov Model fitting for market regime detection.

Label-switching problem (plain English)
----------------------------------------
A Gaussian HMM with N states fits N Gaussian distributions to your data.
The math has no opinion about which distribution gets called "state 0" vs
"state 1" -- it only cares that the distributions are different.  Each time
you restart the EM algorithm from a new random initialization, the optimizer
may converge to a solution where the low-vol cluster ended up called state 1
and the high-vol cluster ended up called state 0, or vice versa.  Both are
mathematically equivalent solutions with the same likelihood.  If you then
compare labels across restarts -- or across two fits on slightly different
data -- you are comparing apples and oranges, because "state 0" does not
mean the same thing each time.

The fix (canonicalization)
---------------------------
After every fit, sort the states by a meaningful, monotone feature -- here,
the mean of rolling_vol in each state's Gaussian component.  Relabel so that
the state with the lowest mean rolling_vol is always called 0 and the highest
is always called 1.  Now "state 0" always means "low-vol" regardless of what
internal index hmmlearn chose, and comparisons across restarts are valid.

This is a routine step in any multi-restart HMM workflow and is why
fit_regime_hmm returns canonicalized labels rather than raw hmmlearn output.
"""

import warnings
from typing import Any

import numpy as np
import pandas as pd
from hmmlearn import hmm


def _canonicalize(
    model: hmm.GaussianHMM,
    raw_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (reordered_state_indices, relabeled_sequence).

    States are sorted ascending by their mean of feature index 0
    (rolling_vol), so state 0 == low-vol and state 1 == high-vol.

    Parameters
    ----------
    model:
        Fitted GaussianHMM whose means_ array has shape (n_states, n_features).
    raw_labels:
        Integer label sequence produced by model.predict().

    Returns
    -------
    order:
        Array mapping new label -> old internal state index.
    canonical_labels:
        Relabeled integer sequence aligned with `order`.
    """
    vol_means = model.means_[:, 0]
    order = np.argsort(vol_means)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    canonical_labels = remap[raw_labels]
    return order, canonical_labels


def fit_regime_hmm(
    features: pd.DataFrame,
    n_states: int = 2,
    n_restarts: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit a Gaussian HMM and return canonicalized regime labels.

    Runs EM from `n_restarts` different random initializations and keeps
    the highest-likelihood solution, mitigating local-optima convergence.
    States are then canonicalized so state 0 is always the lowest-vol regime.

    Parameters
    ----------
    features:
        DataFrame produced by compute_regime_features -- rows are trading
        days, columns are rolling_vol, rolling_return, rolling_range.
    n_states:
        Number of hidden states (regimes).
    n_restarts:
        Number of independent EM restarts.
    seed:
        Base random seed; each restart increments it by 1.

    Returns
    -------
    dict with keys:
        "model"            : best-fitting GaussianHMM (internal states, not
                             canonicalized -- use "labels" for analysis)
        "labels"           : pd.Series, canonicalized regime label per day
        "label_stability"  : float in [0, 1], fraction of restarts whose
                             canonicalized labels agreed with the best fit;
                             values close to 1 indicate a robust solution
    """
    X = features.values.astype(float)

    best_model: hmm.GaussianHMM | None = None
    best_score = -np.inf
    best_labels: np.ndarray | None = None

    for i in range(n_restarts):
        model = hmm.GaussianHMM(
            n_components=n_states,
            covariance_type="full",
            n_iter=200,
            tol=1e-4,
            random_state=seed + i,
            init_params="stmc",
            params="stmc",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X)

        try:
            score = model.score(X)
        except Exception:
            continue

        if score > best_score:
            best_score = score
            best_model = model
            raw = model.predict(X)
            _, best_labels = _canonicalize(model, raw)

    if best_model is None or best_labels is None:
        raise RuntimeError("All HMM restarts failed to converge.")

    agreement_count = 0
    for i in range(n_restarts):
        model = hmm.GaussianHMM(
            n_components=n_states,
            covariance_type="full",
            n_iter=200,
            tol=1e-4,
            random_state=seed + i,
            init_params="stmc",
            params="stmc",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X)

        try:
            raw = model.predict(X)
        except Exception:
            continue

        _, canon = _canonicalize(model, raw)
        if np.mean(canon == best_labels) > 0.5:
            agreement_count += 1

    label_stability = agreement_count / n_restarts

    labels_series = pd.Series(best_labels, index=features.index, name="regime")

    return {
        "model": best_model,
        "labels": labels_series,
        "label_stability": label_stability,
    }


def regime_accuracy(
    predicted_labels: pd.Series,
    true_labels: pd.Series,
) -> float:
    """Fraction of days where predicted regime matches ground truth.

    Only meaningful in synthetic studies where true_labels is known.
    Real applications have no ground truth -- use label_stability and
    qualitative feature inspection instead.

    Parameters
    ----------
    predicted_labels:
        Canonicalized HMM output from fit_regime_hmm.
    true_labels:
        Ground-truth integer labels (0=low-vol, 1=high-vol).

    Returns
    -------
    Accuracy in [0, 1].
    """
    aligned = true_labels.reindex(predicted_labels.index)
    return float((predicted_labels == aligned).mean())
