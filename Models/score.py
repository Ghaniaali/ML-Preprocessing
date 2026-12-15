"""Score a campaign list with the final term-deposit model.

Usage:
    python score.py clients.csv scored_clients.csv

clients.csv uses the column layout of the UCI file bank-full.csv (separator ";").
The columns `duration` and `y` are ignored if present. The script applies the same
row-level cleaning as Part 1 of the notebook, loads model/term_deposit_model.joblib
(saved in Part 5) and writes every client with a probability, a call flag and a
priority rank, highest priority first.
"""
import json
import sys

import numpy as np
import pandas as pd
import joblib
from sklearn.base import BaseEstimator, TransformerMixin


class PercentileClipper(BaseEstimator, TransformerMixin):
    """Same class as in the notebook. It must exist here so that the saved pipeline can be loaded."""

    def __init__(self, low=1, high=99):
        self.low = low
        self.high = high

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_, self.upper_ = np.nanpercentile(X, [self.low, self.high], axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Row-level cleaning from Part 1 (nothing here is learned from data)."""
    df = raw.replace("unknown", np.nan).drop(columns=["duration", "y"], errors="ignore")
    df["previously_contacted"] = (df["pdays"] != -1).astype(int)
    df["pdays"] = df["pdays"].replace(-1, 0)
    return df


def score_clients(clients: pd.DataFrame, model_dir: str = "model") -> pd.DataFrame:
    model = joblib.load(f"{model_dir}/term_deposit_model.joblib")
    meta = json.load(open(f"{model_dir}/metadata.json"))
    missing = set(meta["input_columns"]) - set(clients.columns)
    if missing:
        raise ValueError(f"Input is missing columns: {sorted(missing)}")
    out = clients[meta["input_columns"]].copy()
    out["probability"] = model.predict_proba(out)[:, 1]
    out["call"] = out["probability"] >= meta["threshold"]
    out["priority_rank"] = out["probability"].rank(ascending=False, method="first").astype(int)
    return out.sort_values("priority_rank")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    raw = pd.read_csv(sys.argv[1], sep=";")
    scored = score_clients(prepare(raw))
    scored.to_csv(sys.argv[2], index=False)
    print(f"Scored {len(scored)} clients; {int(scored['call'].sum())} flagged for a call "
          f"({scored['call'].mean():.1%}). Written to {sys.argv[2]}")
