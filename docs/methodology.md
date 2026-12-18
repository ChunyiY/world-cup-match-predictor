# Methodology notes

This note records the modelling choices implemented in `src/` so that the README formulae can be checked against the code.

## Scope

World Cup Match Predictor is a probabilistic forecasting system for international football, with a World Cup 2026 analysis interface. The scientific target is the pre-match distribution over win, draw, and loss, together with a compatible score distribution. Market comparison utilities that exist in the repository are optional diagnostics; they are not part of the core estimator.

## Point-in-time features

`src/features.py` builds a match vector from information dated strictly before kickoff. Training uses `TRAINING_FEATURE_COLUMNS`, which exclude static squad fields, club tactical proxies, and match-quality overlays. Those overlays may be inspected in the dashboard, and club signals are discounted by the context weights in `src/competition_weights.py` (`0.28` in the World Cup context).

The principal training covariates are:

- Elo difference and venue indicators
- tournament weight and knockout flag
- 5-match and 10-match win/draw/loss counts
- goals for / against averages, clean-sheet rate, failed-to-score rate, average goal difference
- opponent Elo average and rest-day difference
- international tactical differentials

## Component models

| Component | File | Output |
|-----------|------|--------|
| Elo | `src/elo.py` | Team ratings and a three-way baseline |
| Dixon–Coles | `src/dixon_coles.py` | \(\lambda_A, \lambda_B\), score matrix, 1X2 margins |
| Ordered logit | `src/ordered_logit.py` | Draw-aware 1X2 probabilities |
| Multinomial logit | `src/model.py` | Calibrated 1X2 probabilities |
| Ensemble | `src/ensemble.py` | Linear pool, component table, uncertainty |
| Advancement | `src/shootouts.py` | Knockout advance probabilities |

Dixon–Coles attack and defence rates are weighted historical averages, not a full joint MLE. The dependence parameter \(\rho\) is selected by grid search on weighted score log-likelihood.

## Validation protocol

`src/walk_forward.py` implements rolling-origin evaluation. Each fold trains on an expanding prefix of the chronological match list and scores the subsequent block. Ensemble weights are chosen on that block by multiclass log-loss. `src/model_validation.py` compares a single temporal holdout against Elo and majority-class baselines.

Primary metrics are log-loss and ranked probability score. Accuracy is secondary because a calibrated draw probability can be decision-theoretically important even when the modal class is a win.

## Dashboard

`app.py` is a Streamlit interface over the same inference stack used by the tests. The model laboratory reports walk-forward summaries when a calibrated retrain has been run. First launch trains from the local CSV tables; `scripts/download_data.py --all` refreshes those tables from the upstream public sources listed in the README.

## Reproducibility checklist

1. Create a virtual environment and install `requirements.txt`.
2. Confirm that `data/results.csv` and `data/fixtures.csv` are present.
3. Run `pytest tests/ -q`.
4. Launch `streamlit run app.py`.
5. After any data refresh, use **完整重训 + 校准** so that walk-forward weights and calibration are regenerated.
