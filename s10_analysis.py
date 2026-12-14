"""Step 10: Results, map gap, Hurricane Helene test, SHAP explanations, figures.
Outputs: results/summary_*.csv, results/map_gap_zips.csv, results/figures/*.png
"""
import ast
import joblib
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
from config import RESULTS, FIGURES, MODELS, INTERIM, FEMA_LOW_RISK_SHARE, TOP_RISK_PCT, SEED
from common import load

df, FEATS = load()
print("Step 10: analysis")

# ---------- 1. results tables ----------
mc = pd.concat([pd.read_csv(RESULTS / f) for f in ["metrics_cls_classic.csv", "metrics_cls_dnn.csv"]
                if (RESULTS / f).exists()])
mr = pd.concat([pd.read_csv(RESULTS / f) for f in ["metrics_reg_classic.csv", "metrics_reg_dnn.csv"]
                if (RESULTS / f).exists()])
cols_c = ["model", "subset", "roc_auc", "pr_auc", "f1", "precision", "recall", "recall_at_top10pct", "best_params"]
cols_r = ["model", "subset", "rmse_log", "mae_log", "r2_log", "median_abs_err_usd", "best_params"]
mc[cols_c].round(3).to_csv(RESULTS / "summary_classification.csv", index=False)
mr[cols_r].round(3).to_csv(RESULTS / "summary_regression.csv", index=False)
print("\nClassification (test):\n", mc[mc.subset == "test"][cols_c[:-1]].round(3).to_string(index=False))
print("\nRegression (test):\n", mr[mr.subset == "test"][cols_r[:-1]].round(3).to_string(index=False))

pc = pd.read_parquet(RESULTS / "preds_cls_classic.parquet")
if (RESULTS / "preds_cls_dnn.parquet").exists():
    d = pd.read_parquet(RESULTS / "preds_cls_dnn.parquet")
    pc = pc.merge(d[["zcta", "month"] + [c for c in ["mlp", "lstm"] if c in d]], on=["zcta", "month"])
models = [m for m in mc["model"].unique() if m in pc.columns]
best = mc[mc.subset == "val"].set_index("model")["pr_auc"].idxmax()
print(f"\nBest model on validation PR-AUC: {best}")

# ---------- 2. figures: PR curves + model comparison ----------
test = pc[pc.split == "test"]
plt.figure(figsize=(6, 5))
for m in models:
    pr, rc, _ = precision_recall_curve(test["flooded"], test[m])
    plt.plot(rc, pr, label=f"{m} (AP={mc[(mc.model == m) & (mc.subset == 'test')].pr_auc.iloc[0]:.2f})")
plt.axhline(test["flooded"].mean(), ls="--", c="grey", label="random")
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Test set: precision vs recall"); plt.legend()
plt.tight_layout(); plt.savefig(FIGURES / "pr_curves_test.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
t = mc[mc.subset.isin(["test", "helene"])].pivot(index="model", columns="subset", values="pr_auc")
t.plot.bar(ax=ax[0], rot=30, title="Classification PR-AUC (higher is better)")
r = mr[mr.subset == "test"].set_index("model")["rmse_log"]
r.plot.bar(ax=ax[1], rot=30, color="tab:orange", title="Regression RMSE, log $ (lower is better)")
plt.tight_layout(); plt.savefig(FIGURES / "model_comparison.png", dpi=150); plt.close()

# ---------- 3. hyperparameter effects ----------
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
lr_cv = pd.read_csv(RESULTS / "cv_cls_logreg.csv")
axes[0].semilogx(lr_cv["param_logisticregression__C"], lr_cv["mean_test_score"], "o-")
axes[0].set(title="Logistic regression", xlabel="C (inverse regularization)", ylabel="CV PR-AUC")
rf_cv = pd.read_csv(RESULTS / "cv_cls_random_forest.csv")
rf_cv["depth"] = rf_cv["param_randomforestclassifier__max_depth"].fillna("None").astype(str)
for leaf, g in rf_cv.groupby("param_randomforestclassifier__min_samples_leaf"):
    axes[1].plot(g["depth"], g["mean_test_score"], "o-", label=f"min_samples_leaf={leaf}")
axes[1].set(title="Random forest", xlabel="max_depth", ylabel="CV PR-AUC"); axes[1].legend()
if (RESULTS / "tuning_dnn.csv").exists():
    tu = pd.read_csv(RESULTS / "tuning_dnn.csv"); tu = tu[tu.task == "cls"]
    for (m, h), g in tu.groupby(["model", "hidden"]):
        axes[2].semilogx(g["lr"], g["val_score"], "o-", label=f"{m} hidden={h}")
    axes[2].set(title="Neural nets", xlabel="learning rate", ylabel="Val PR-AUC"); axes[2].legend()
plt.tight_layout(); plt.savefig(FIGURES / "hyperparameters.png", dpi=150); plt.close()

if (RESULTS / "curves_dnn.csv").exists():
    cu = pd.read_csv(RESULTS / "curves_dnn.csv"); cu = cu[cu.task == "cls"]
    plt.figure(figsize=(6, 4))
    for (m, h, lr), g in cu.groupby(["model", "hidden", "lr"]):
        plt.plot(g["epoch"], g["val_score"], label=f"{m} h={h} lr={lr}")
    plt.xlabel("epoch"); plt.ylabel("Val PR-AUC"); plt.title("Neural net training curves"); plt.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(FIGURES / "dnn_training_curves.png", dpi=150); plt.close()

# ---------- 4. MAP GAP: ZIPs we rate high risk that FEMA rates low risk ----------
zone = pd.read_parquet(INTERIM / "policies_zip.parquet")[["zcta", "sfha_share"]]
zl = (test.groupby("zcta").agg(risk=(best, "mean"), flood_months_test=("flooded", "sum"))
      .reset_index().merge(zone, on="zcta", how="left"))
zl["state"] = zl["zcta"].map(df.drop_duplicates("zcta").set_index("zcta")["state"])
zl["fema_low"] = zl["sfha_share"].fillna(0) < FEMA_LOW_RISK_SHARE
zl["model_high"] = zl["risk"] >= zl["risk"].quantile(1 - TOP_RISK_PCT)
zl["map_gap"] = zl["fema_low"] & zl["model_high"]
gap = zl[zl.map_gap].sort_values("risk", ascending=False)
gap.to_csv(RESULTS / "map_gap_zips.csv", index=False)
summary = {
    "zips_total": len(zl), "fema_low_zips": int(zl.fema_low.sum()), "model_high_zips": int(zl.model_high.sum()),
    "map_gap_zips": len(gap),
    "pct_map_gap_zips_that_flooded_in_test": round(100 * (gap.flood_months_test > 0).mean(), 1),
    "pct_other_fema_low_zips_that_flooded": round(100 * (zl[zl.fema_low & ~zl.model_high].flood_months_test > 0).mean(), 1),
}
pd.Series(summary).to_csv(RESULTS / "map_gap_summary.csv")
print("\nMap gap:", summary)

geo = gpd.read_parquet(INTERIM / "zips_geo.parquet").merge(zl, on="zcta", how="left")
states = gpd.read_parquet(INTERIM / "states_geo.parquet")
cat = np.select([geo.map_gap.fillna(False), geo.model_high.fillna(False), ~geo.fema_low.fillna(True)],
                ["Model high, FEMA low (MAP GAP)", "Model high, FEMA high", "FEMA high only"], "Lower risk")
geo["category"] = cat
colors = {"Lower risk": "#e8e8e8", "FEMA high only": "#9ecae1",
          "Model high, FEMA high": "#3182bd", "Model high, FEMA low (MAP GAP)": "#e6550d"}
fig, ax = plt.subplots(figsize=(11, 7))
for k, c in colors.items():
    g = geo[geo.category == k]
    if len(g):
        g.plot(ax=ax, color=c, linewidth=0, label=k)
states.boundary.plot(ax=ax, color="black", linewidth=0.6)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=k) for k, c in colors.items()], loc="lower left")
ax.set_title(f"Where the map says safe: top {int(TOP_RISK_PCT * 100)}% model risk vs FEMA zones ({best})")
ax.axis("off"); plt.tight_layout(); plt.savefig(FIGURES / "map_gap.png", dpi=150); plt.close()

# ---------- 5. HURRICANE HELENE held-out test ----------
# The models never trained on 2024. Using each model's validation threshold, what share of the
# ZIPs that actually flooded did it warn about? And among flooded ZIPs that FEMA called low risk?
hel = pc[pc.helene].merge(zone, on="zcta", how="left")
hel["fema_low"] = hel["sfha_share"].fillna(0) < FEMA_LOW_RISK_SHARE
thr = mc[mc.subset == "val"].set_index("model")["threshold"]
rows = []
for m in models:
    for mon, g in hel.groupby("month"):
        warned = g[m] >= thr[m]
        fl, fl_low = g.flooded == 1, (g.flooded == 1) & g.fema_low
        rows.append({"model": m, "month": mon, "flooded_zips": int(fl.sum()),
                     "warned_pct": round(100 * (warned & fl).sum() / max(1, fl.sum()), 1),
                     "flooded_fema_low_zips": int(fl_low.sum()),
                     "warned_pct_fema_low": round(100 * (warned & fl_low).sum() / max(1, fl_low.sum()), 1),
                     "false_alarm_zips": int((warned & ~fl).sum())})
helene = pd.DataFrame(rows)
helene.to_csv(RESULTS / "helene_test.csv", index=False)
print("\nHurricane Helene (held out):\n", helene.to_string(index=False))

h = geo[["zcta", "geometry"]].merge(hel[hel.month == "2024-09"][["zcta", best, "flooded"]], on="zcta")
if len(h):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    h.plot(column=best, cmap="Reds", ax=ax[0], legend=True, linewidth=0)
    ax[0].set_title(f"Predicted flood risk, Sept 2024 ({best})")
    h.plot(column="flooded", cmap="Blues", ax=ax[1], linewidth=0, categorical=True, legend=True)
    ax[1].set_title("Actual: ZIPs with flood claims, Sept 2024")
    for a in ax:
        states[states.STUSPS.isin(hel.state.unique())].boundary.plot(ax=a, color="black", linewidth=0.5); a.axis("off")
    plt.tight_layout(); plt.savefig(FIGURES / "helene_map.png", dpi=150); plt.close()

# ---------- 6. SHAP explanations (random forest) ----------
try:
    import shap
    rf = joblib.load(MODELS / "cls_random_forest.joblib")
    imp, forest = rf[:-1], rf[-1]
    rng = np.random.default_rng(SEED)
    te = df[df.split == "test"]
    sample = pd.concat([te[te.flooded == 1].sample(min(300, int(te.flooded.sum())), random_state=SEED),
                        te[te.flooded == 0].sample(300, random_state=SEED)])
    Xs = pd.DataFrame(imp.transform(sample[FEATS].values), columns=FEATS)
    expl = shap.TreeExplainer(forest)
    sv = expl.shap_values(Xs, check_additivity=False)
    sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
    plt.figure(); shap.summary_plot(sv, Xs, show=False, max_display=15)
    plt.tight_layout(); plt.savefig(FIGURES / "shap_summary.png", dpi=150, bbox_inches="tight"); plt.close()

    # Top 3 reasons for each map-gap ZIP (its riskiest test month)
    gz = test[test.zcta.isin(gap.zcta.head(30))].sort_values(best).groupby("zcta").tail(1)
    if len(gz):
        rows_g = df.set_index(["zcta", "month"]).loc[list(zip(gz.zcta, gz.month))].reset_index()
        Xg = pd.DataFrame(imp.transform(rows_g[FEATS].values), columns=FEATS)
        svg = expl.shap_values(Xg, check_additivity=False)
        svg = svg[1] if isinstance(svg, list) else (svg[:, :, 1] if np.ndim(svg) == 3 else svg)
        why = []
        for i, r in rows_g.iterrows():
            top = np.argsort(-svg[i])[:3]
            why.append({"zcta": r.zcta, "state": r.state, "month": r.month,
                        "top_reasons": "; ".join(f"{FEATS[j]}={Xg.iloc[i, j]:.1f}" for j in top)})
        pd.DataFrame(why).to_csv(RESULTS / "map_gap_explanations.csv", index=False)
    print("\nSHAP plots saved")
except Exception as e:
    print(f"SHAP step skipped: {e}")

print(f"\nDone. Tables in {RESULTS}, figures in {FIGURES}")
