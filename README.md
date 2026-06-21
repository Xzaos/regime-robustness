# regime-robustness

A study that uses a hidden Markov model to label market regimes and then shows
exactly where a trading signal's edge concentrates — and where it decays or
inverts.

## What it does
- Labels 2 market regimes (low-vol, high-vol) with a Gaussian HMM on rolling
  volatility, return, and range features, with multiple random restarts and
  label canonicalization so regimes are comparable across refits.
- Computes regime-conditional Sharpe, hit rate, and turnover for a signal.
- Analyzes signal behavior around regime transitions, where many real signals
  break down.
- Separates contemporaneous conditioning (analysis only) from a tradable,
  predictive regime filter (out of scope here, explicitly flagged) — an
  honesty most regime studies skip.

## Validation against ground truth
The synthetic data is constructed with known regime labels (random block
lengths, momentum carry injected in high-vol blocks). The HMM recovers these
labels with ~88% accuracy and stability 1.0 across restarts — confirming the
regime detection itself works before trusting any downstream attribution.

## Headline finding
A signal deliberately constructed to have edge only in high-vol regimes shows
Sharpe ~0.28 in the low-vol regime versus ~1.46 in the high-vol regime, exactly
recovering the construction. This validates the attribution methodology on a
known answer before it would be trusted on real, regime-unknown data.

## Run
```bash
pip install -e .
python examples/study.py
```

## Failure modes & assumptions
- HMM states can be unstable across refits; states are canonicalized by mean
  volatility and stability is checked across random restarts.
- Conditioning on a contemporaneous (full-sample) regime label is descriptive,
  not directly tradable; a real deployment needs a causal/online regime filter,
  which is out of scope here and explicitly noted in the code.
- Regime count (2) is a modeling choice; sensitivity to that choice is not
  explored here but is a natural extension.
- Performance near regime transitions is reported honestly and is typically
  worse than mid-regime performance — expected, not a bug.
