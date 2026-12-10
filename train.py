"""Clean the data, compare models, save the best one.
Usage:  py train.py cars_raw.csv
Outputs: clean.csv, model.pkl, results.csv"""
import sys
import joblib, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from common import clean, ScratchLinearRegression, FEATURES, NUM, CAT

path = sys.argv[1] if len(sys.argv) > 1 else "cars_raw.csv"
raw = pd.read_csv(path)
df = clean(raw)
print(f"Raw rows: {len(raw)}  ->  clean rows: {len(df)}")
df.to_csv("clean.csv", index=False)

X, y = df[FEATURES], df["price_usd"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)


def pipe(est):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
        ("num", "passthrough", NUM)])
    # predict log(price): errors become percentages and big prices don't dominate
    return TransformedTargetRegressor(Pipeline([("pre", pre), ("m", est)]),
                                      func=np.log, inverse_func=np.exp)


candidates = {
    "Baseline (mean price)": pipe(DummyRegressor()),
    "Linear regression (Ridge)": pipe(Ridge(alpha=1.0)),
    "Linear regression from scratch": pipe(ScratchLinearRegression()),
    "Decision tree (depth 8)": pipe(DecisionTreeRegressor(max_depth=8, random_state=42)),
    "Random forest (200 trees)": pipe(RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                                            random_state=42, n_jobs=-1)),
}
rows, fitted = [], {}
for name, m in candidates.items():
    m.fit(Xtr, ytr)
    p = m.predict(Xte)
    rows.append({"model": name,
                 "MAE_usd": round(mean_absolute_error(yte, p)),
                 "median_%_error": round(float(np.median(np.abs(p - yte) / yte)) * 100, 1),
                 "R2": round(r2_score(yte, p), 3)})
    fitted[name] = m
res = pd.DataFrame(rows).sort_values("MAE_usd").reset_index(drop=True)
print(res.to_string(index=False))
res.to_csv("results.csv", index=False)

# choose best real model (not the baseline) by MAE; refit on ALL data for the app
best = res[res.model != "Baseline (mean price)"].iloc[0]["model"]
print("Saved model:", best)
final = candidates[best].fit(X, y)
resid = np.log(final.predict(X)) - np.log(y)
test_resid = np.log(fitted[best].predict(Xte)) - np.log(yte)
joblib.dump({"model": final, "name": best, "features": FEATURES,
             "spread": float(np.std(test_resid)),   # used for the price range
             "results": res}, "model.pkl")
print("Done: clean.csv, results.csv, model.pkl")
