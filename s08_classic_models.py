"""Step 8: Classic models with time-based cross-validation.
Classifiers (did the ZIP flood this month?): Logistic Regression, Random Forest, Gradient Boosting
Regressors (how much $ damage, given a flood): Linear regression w/ polynomial basis (Ridge),
Random Forest, Gradient Boosting
Outputs in results/: metrics_*.csv, cv_*.csv, preds_*.parquet, models/*.joblib
"""
import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor)
from sklearn.model_selection import GridSearchCV
from config import RESULTS, MODELS, SEED, REG_TARGET
from common import load, train_sample, year_folds
from utils import best_threshold, cls_metrics, reg_metrics

df, FEATS = load()
print(f"Step 8: classic models on {len(FEATS)} features")

if os.environ.get("REG_ONLY") != "1":
    # ---------------- classification ----------------
    idx = train_sample(df)
    tr = df.loc[idx]
    Xtr, ytr = tr[FEATS].values, tr["flooded"].values
    folds = year_folds(tr["month"].values)
    ev = df[df["split"].isin(["val", "test"])]

    CLS = {
        "logreg": (make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 LogisticRegression(max_iter=3000)),
                   {"logisticregression__C": [0.001, 0.01, 0.1, 1, 10]}),
        "random_forest": (make_pipeline(SimpleImputer(strategy="median"),
                                        RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=SEED)),
                          {"randomforestclassifier__max_depth": [6, 12, None],
                           "randomforestclassifier__min_samples_leaf": [5, 20]}),
        "grad_boost": (HistGradientBoostingClassifier(random_state=SEED),
                       {"learning_rate": [0.03, 0.1], "max_depth": [4, 8], "max_iter": [300]}),
    }

    rows, preds = [], ev[["zcta", "month", "split", "helene", "state", "flooded"]].copy()
    for name, (model, grid) in CLS.items():
        t = time.time()
        gs = GridSearchCV(model, grid, cv=folds, scoring="average_precision", n_jobs=1, refit=True)
        gs.fit(Xtr, ytr)
        pd.DataFrame(gs.cv_results_).to_csv(RESULTS / f"cv_cls_{name}.csv", index=False)
        p = gs.best_estimator_.predict_proba(ev[FEATS].values)[:, 1]
        preds[name] = p
        val = (ev["split"] == "val").values
        thr = best_threshold(ev.loc[val, "flooded"], p[val])
        for subset, mask in {"val": val, "test": (ev["split"] == "test").values,
                             "helene": ev["helene"].values}.items():
            rows.append({"model": name, "subset": subset, "threshold": thr, "best_params": str(gs.best_params_),
                         **cls_metrics(ev.loc[mask, "flooded"], p[mask], thr)})
        joblib.dump(gs.best_estimator_, MODELS / f"cls_{name}.joblib")
        print(f"  {name}: best {gs.best_params_}  CV PR-AUC={gs.best_score_:.3f}  ({time.time() - t:.0f}s)")

    pd.DataFrame(rows).to_csv(RESULTS / "metrics_cls_classic.csv", index=False)
    preds.to_parquet(RESULTS / "preds_cls_classic.parquet", index=False)

# ---------------- regression (flooded rows only) ----------------
pos = df[df["paid"] > 0]   # regression: $ paid, months with a paid claim
trp = pos[pos["split"] == "train"]
folds_r = year_folds(trp["month"].values)
REG = {
    "poly_ridge": (make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                 PolynomialFeatures(include_bias=False), Ridge()),
                   {"polynomialfeatures__degree": [1, 2], "ridge__alpha": [0.1, 1, 10, 100]}),
    "random_forest": (make_pipeline(SimpleImputer(strategy="median"),
                                    RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=SEED)),
                      {"randomforestregressor__max_depth": [6, 12, None],
                       "randomforestregressor__min_samples_leaf": [5, 20]}),
    "grad_boost": (HistGradientBoostingRegressor(random_state=SEED),
                   {"learning_rate": [0.03, 0.1], "max_depth": [4, 8], "max_iter": [300]}),
}
rows, rpreds = [], pos[pos["split"] != "train"][["zcta", "month", "split", "helene", REG_TARGET]].copy()
for name, (model, grid) in REG.items():
    gs = GridSearchCV(model, grid, cv=folds_r, scoring="neg_root_mean_squared_error", n_jobs=1)
    gs.fit(trp[FEATS].values, trp[REG_TARGET].values)
    pd.DataFrame(gs.cv_results_).to_csv(RESULTS / f"cv_reg_{name}.csv", index=False)
    p = gs.best_estimator_.predict(pos.loc[rpreds.index, FEATS].values)
    rpreds[name] = p
    for subset in ["val", "test"]:
        m = (rpreds["split"] == subset).values
        rows.append({"model": name, "subset": subset, "best_params": str(gs.best_params_),
                     **reg_metrics(rpreds.loc[m, REG_TARGET], p[m])})
    joblib.dump(gs.best_estimator_, MODELS / f"reg_{name}.joblib")
    print(f"  {name} (regression): best {gs.best_params_}  CV RMSE={-gs.best_score_:.3f}")

pd.DataFrame(rows).to_csv(RESULTS / "metrics_reg_classic.csv", index=False)
rpreds.to_parquet(RESULTS / "preds_reg_classic.parquet", index=False)
print(pd.read_csv(RESULTS / "metrics_cls_classic.csv")[["model", "subset", "roc_auc", "pr_auc", "f1", "recall_at_top10pct"]].round(3).to_string(index=False))
print(pd.read_csv(RESULTS / "metrics_reg_classic.csv")[["model", "subset", "rmse_log", "r2_log"]].round(3).to_string(index=False))
