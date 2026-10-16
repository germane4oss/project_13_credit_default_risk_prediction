"""Generate synthetic loan-application data for the digital-lender demo.

One CSV under data/:
  loan_applications.csv - 5,000 applications with underwriting features, a
                          binary `default` outcome (12-ish% base rate), and
                          `loss_fraction` (share of the loan lost once a
                          default occurs) that exists only for defaults.

Seed 42.
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
N = 5000
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def generate_dataset():
    DATA_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    income = np.round(rng.lognormal(mean=10.85, sigma=0.45, size=N), 0)
    income = np.clip(income, 15000, 220000)
    loan_amount = np.round(rng.lognormal(mean=9.2, sigma=0.55, size=N), 0)
    loan_amount = np.clip(loan_amount, 1000, 90000)
    term = rng.choice([12, 24, 36, 48, 60], size=N, p=[0.3, 0.25, 0.2, 0.15, 0.1])
    credit_score = np.clip(rng.normal(690, 58, size=N), 300, 850).round(0)
    employment_years = np.maximum(0, np.round(rng.normal(7, 5, size=N), 1))
    dti = np.clip(rng.normal(0.35, 0.18, size=N), 0.02, 0.85)
    num_open_loans = rng.poisson(1.8, size=N)
    has_collateral = rng.random(N) < 0.35
    region = rng.choice(["north", "south", "east", "west"], size=N,
                        p=[0.3, 0.3, 0.2, 0.2])
    age = np.clip(rng.normal(39, 12, size=N), 21, 72).round(0)

    z = (-3.60
         + 3.4 * dti
         + 2.1 * (loan_amount / income)
         - 0.0042 * (credit_score - 690)
         - 0.055 * employment_years
         - 0.45 * has_collateral.astype(float)
         + 0.15 * (num_open_loans - 2)
         + 0.0015 * (term - 33)
         + np.where(region == "east", 0.25, 0.0)
         + rng.normal(0, 0.35, size=N))
    default = (rng.random(N) < sigmoid(z)).astype(int)

    loss_fraction = np.zeros(N)
    defaults = default == 1
    sev_signal = (-0.18 * has_collateral.astype(float)
                  + 0.0035 * (term - 36)
                  - 0.010 * employment_years
                  + 0.000010 * (income - 62000))
    loss_fraction[defaults] = np.clip(
        0.66 + sev_signal[defaults] + rng.normal(0, 0.12, size=defaults.sum()),
        0.15, 0.97)

    df = pd.DataFrame({
        "application_id": np.arange(1, N + 1),
        "age": age.astype(int),
        "annual_income": income.astype(int),
        "loan_amount": loan_amount.astype(int),
        "term_months": term,
        "credit_score": credit_score.astype(int),
        "employment_years": employment_years,
        "dti": np.round(dti, 3),
        "num_open_loans": num_open_loans,
        "has_collateral": has_collateral.astype(int),
        "region": region,
        "default": default,
        "loss_fraction": np.round(loss_fraction, 3),
    })
    df.to_csv(DATA_DIR / "loan_applications.csv", index=False)
    return df


if __name__ == "__main__":
    df = generate_dataset()
    d = df["default"]
    print(f"wrote loan_applications.csv ({len(df)} applications, "
          f"base default rate {d.mean() * 100:.1f}%, "
          f"{d.sum()} defaults)")
    print(f"  mean loss fraction among defaults: "
          f"{df.loc[df['default'] == 1, 'loss_fraction'].mean():.3f}; "
          f"total realized loss: "
          f"${(df['loan_amount'] * df['loss_fraction']).sum():,.0f}")
