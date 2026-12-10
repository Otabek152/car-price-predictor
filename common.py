"""Shared helpers: cleaning, features, and a from-scratch regression model."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

CURRENT_YEAR = 2026
NUM = ["age", "mileage_km"]
CAT = ["brand_model", "fuel", "transmission"]
FEATURES = NUM + CAT


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn the raw Google-Sheet export into a clean training table."""
    df = raw.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    keep = ["brand_model", "year", "mileage_km", "fuel", "transmission", "price_usd"]
    df = df[keep]
    for c in ["brand_model", "fuel", "transmission"]:
        df[c] = df[c].astype(str).str.strip()
    df["fuel"] = df["fuel"].str.lower()
    df["transmission"] = df["transmission"].str.lower()
    for c in ["year", "mileage_km", "price_usd"]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(r"[\s,$]", "", regex=True), errors="coerce")
    df = df.dropna()
    df = df[(df.brand_model != "") & (df.brand_model != "nan")]
    df = df.drop_duplicates()
    # impossible / clearly mistyped values
    df = df[(df.year >= 1990) & (df.year <= CURRENT_YEAR)]
    df = df[(df.price_usd >= 1000) & (df.price_usd <= 300000)]
    df = df[df.mileage_km <= 1_000_000]
    # seller typos: a car older than 2 years with <1000 km is almost surely a typo
    df = df[~((df.year <= CURRENT_YEAR - 2) & (df.mileage_km < 1000))]
    df["age"] = CURRENT_YEAR - df["year"]
    df["brand"] = df["brand_model"].str.split().str[0]
    return df.reset_index(drop=True)


class ScratchLinearRegression(BaseEstimator, RegressorMixin):
    """Linear regression written from scratch (numpy only): gradient descent
    on standardized features with L2 (ridge) regularisation."""

    def __init__(self, lr=0.05, epochs=3000, l2=1e-3):
        self.lr, self.epochs, self.l2 = lr, epochs, l2

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mu_, self.sd_ = X.mean(0), X.std(0)
        self.sd_[self.sd_ == 0] = 1.0
        Z = (X - self.mu_) / self.sd_
        n, d = Z.shape
        self.w_, self.b_ = np.zeros(d), float(y.mean())
        self.loss_ = []
        for _ in range(self.epochs):
            err = Z @ self.w_ + self.b_ - y
            self.w_ -= self.lr * (Z.T @ err / n + self.l2 * self.w_)
            self.b_ -= self.lr * err.mean()
            self.loss_.append(float((err ** 2).mean()))
        return self

    def predict(self, X):
        Z = (np.asarray(X, dtype=float) - self.mu_) / self.sd_
        return Z @ self.w_ + self.b_
