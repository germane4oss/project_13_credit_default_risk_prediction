# Project 13 - Credit Default Risk Prediction for a Digital Lender

Predict **who defaults** (classification) and **how much a default costs**
(loss-given-default regression), with the decisions defended through
**repeated cross-validation, bootstrap confidence intervals, and
cutoff economics** instead of a single lucky split.

Finance project from the MIT Professional Education
"Applied AI and Data Science Program".

## What this project answers

1. Which model ranks default risk best, and is the ranking stable or a
   split artifact?
2. Where should the approval cutoff sit once each approved dollar earns an
   8% net margin and each default burns 15-97% of principal?
3. How uncertain are all of these numbers - measured, not asserted?

## Assumptions

- No real loan book was available, so `data/loan_applications.csv` is
  **synthetic demo data** (5,000 applications, 11.0% base default rate,
  seed 42).
- Classification target: `default`. Severity regression target:
  `loss_fraction`, observed only on the 550 defaults.
- Net margin assumption: 8 cents of profit per approved dollar; approved =
  predicted default probability below the cutoff.
- Repeated stratified 5-fold CV (3 repeats) for model ranking; bootstrap
  (1,000 resamples) for holdout-metric uncertainty; alpha 0.05.

## Folder structure

```
project_13_credit_default_risk_prediction/
├── README.md
├── requirements.txt
├── src/
│   ├── main.py               # runs the full analysis + saves charts
│   ├── generate_data.py      # recreates the synthetic datasource
│   └── risk_model.py         # classification, severity, CV, bootstrap, cutoffs
├── data/
│   ├── loan_applications.csv
│   └── DATA_DOCUMENTATION.md
├── notebook/
│   └── credit_default_risk_prediction.ipynb
└── outputs/                  # charts created by main.py
```

## Install prerequisites

From this folder:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the Python program

```bash
python src/main.py
```

Console output: base-rate reality check, CV table with fold-to-fold
spread, holdout metrics, bootstrap CIs, cutoff economics with fold-wise
cutoff stability, and the severity regression - each with an observation.
Five charts in `outputs/`: `roc_pr_curves.png`, `cv_scores.png`,
`bootstrap_auc.png`, `risk_lift_deciles.png`, `cutoff_curve.png`.

## Run the notebook

```bash
jupyter notebook notebook/credit_default_risk_prediction.ipynb
```

## Optional: recreate the data

```bash
python src/generate_data.py
```

## Key observations (what the output means)

- **Accuracy is a trap at 11% positives**: predicting "no default" for
  everyone scores 89%. Ranking (ROC-AUC 0.72 for the best CV model) and
  economics are what matter; PR-AUC (0.30 vs a 0.11 baseline) is the
  imbalance-aware score.
- **CV ranking is stable here - logistic wins (0.723 vs 0.689 / 0.648)**:
  the synthetic generating process is linear/structural, and the boosted
  trees offer nothing to exploit. The honest lesson: the simple model won
  because of how the data was made, and only CV's 15 measurements (fold
  std ~0.025) make the gap credible.
- **Holdout alone would have been fragile**: bootstrap CIs are
  logistic [0.673, 0.759] vs hist-GBM [0.599, 0.693] - they overlap. A
  single 1,250-row test slice cannot separate these models; CV and
  bootstrap together can.
- **The business cutoff is ~0.16, not 0.5**: approving all nets +$435k,
  cutoff 0.5 nets +$447k, the optimal cutoff nets **+$495k** by declining
  227 of 1,250 applications and capturing 57 of 137 defaults. The gain is
  real but modest - and the optimal cutoff moves 0.23 ± 0.08 across CV
  folds, so lenders monitor it like a dial, not a constant.
- **Loss-given-default is a separate, learnable problem**: on the 550
  defaults, severity CV R² is 0.725 (linear) - collateral/term/income
  explain most loss share - and the test RMSE 0.12 sits exactly at the
  data's noise floor, so no fancier model buys more.
- **The model earns its keep in dollars, not AUC**: risk lift by predicted
  decile shows the top decile running several times the 11% base rate -
  that concentration is what the cutoff monetizes.

## Improvements / next steps

- Vintage/cohort re-validation: test stability across economic periods, not
  one pool of applications.
- Calibrated probabilities (isotonic/Platt) before threshold economics -
  AUC ranking is not calibrated expected loss.
- Reject-inference: score declined applications to reduce survivorship bias
  in future training data.
- Fairness/regulated-feature audit on `region` and age before production.
- Monitoring plan: PSI on features and recall drift, with cutoff review
  cadence.
