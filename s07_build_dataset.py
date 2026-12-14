"""Step 7: Build the modeling table: one row per ZIP per month.
Labels:  flooded = 1 if any flood claim that month (classification)
         log_paid = log(1 + total $ paid) for flooded rows (regression)
Output: data/processed/dataset.parquet, seq.npy (LSTM input, same row order), features.json
"""
import json
import numpy as np
import pandas as pd
from config import (START, END, TRAIN_END, VAL_END, HELENE_STATES, HELENE_MONTHS,
                    SEQ_DAYS, INTERIM, PROCESSED)

print("Step 7: build ZIP x month dataset")
zips = pd.read_parquet(INTERIM / "zips.parquet")
order = pd.read_csv(INTERIM / "rain_zcta.csv", dtype=str)["zcta"]
rain = np.load(INTERIM / "rain_zip.npy")                      # Z x D
dates = pd.DatetimeIndex(np.load(INTERIM / "rain_dates.npy"))
zips = zips.set_index("zcta").loc[order].reset_index()
Z, D = rain.shape
months = pd.period_range(START, END, freq="M")
M = len(months)

# ---- rainfall features per ZIP-month ----
cs = np.concatenate([np.zeros((Z, 1), np.float64), np.cumsum(rain, axis=1, dtype=np.float64)], axis=1)
roll3 = (cs[:, 3:] - cs[:, :-3]).astype(np.float32)            # 3-day totals ending day t (t>=2)
roll3 = np.concatenate([np.full((Z, 2), np.nan, np.float32), roll3], axis=1)
feat = {k: np.zeros((Z, M), np.float32) for k in
        ["rain_total", "rain_max1d", "rain_max3d", "rain_days25", "rain_days50", "rain_prev30"]}
seq = np.zeros((Z, M, SEQ_DAYS), np.float16)
for m, per in enumerate(months):
    s = dates.get_loc(per.start_time.normalize())
    e = dates.get_loc(per.end_time.normalize())
    block = rain[:, s:e + 1]
    feat["rain_total"][:, m] = block.sum(1)
    feat["rain_max1d"][:, m] = block.max(1)
    feat["rain_max3d"][:, m] = np.nanmax(roll3[:, s:e + 1], axis=1)
    feat["rain_days25"][:, m] = (block >= 25).sum(1)
    feat["rain_days50"][:, m] = (block >= 50).sum(1)
    feat["rain_prev30"][:, m] = rain[:, max(0, s - 30):s].sum(1)
    a = e + 1 - SEQ_DAYS
    if a >= 0:
        seq[:, m, :] = rain[:, a:e + 1]
    else:
        seq[:, m, -(e + 1):] = rain[:, :e + 1]

# ---- labels from claims ----
claims = pd.read_parquet(INTERIM / "claims.parquet")
claims["m"] = claims["date"].dt.to_period("M")
zpos = {z: i for i, z in enumerate(order)}
mpos = {p: i for i, p in enumerate(months)}
claims = claims[claims["zcta"].isin(zpos) & claims["m"].isin(mpos)]
agg = claims.groupby(["zcta", "m"]).agg(n=("paid", "size"), paid=("paid", "sum"),
                                        n_paid=("paid", lambda x: (x > 0).sum())).reset_index()
C = np.zeros((Z, M), np.float32); P = np.zeros((Z, M), np.float32)
C[agg["zcta"].map(zpos).values, agg["m"].map(mpos).values] = agg["n"].values
P[agg["zcta"].map(zpos).values, agg["m"].map(mpos).values] = agg["paid"].values
NP = np.zeros((Z, M), np.float32)
NP[agg["zcta"].map(zpos).values, agg["m"].map(mpos).values] = agg["n_paid"].values


# ---- flood history (only PAST months, so no leakage) ----
def past_sum(A, window=None):
    c = np.concatenate([np.zeros((Z, 1)), np.cumsum(A, axis=1)], axis=1)   # c[:, m] = sum of months < m
    if window is None:
        return c[:, :-1]
    lo = np.clip(np.arange(M) - window, 0, None)
    return c[:, np.arange(M)] - c[:, lo]


hist = {"past_claims_60m": np.log1p(past_sum(C, 60)),
        "past_flood_months_60m": past_sum((C > 0).astype(float), 60),
        "past_paid_60m_log": np.log1p(past_sum(P, 60)),
        "past_claims_all_log": np.log1p(past_sum(C))}

# ---- assemble long table ----
df = pd.DataFrame({"zcta": np.repeat(order.values, M),
                   "month": np.tile(months.astype(str), Z)})
for k, v in {**feat, **hist}.items():
    df[k] = v.reshape(-1).astype(np.float32)
df["n_claims"] = C.reshape(-1)
df["paid"] = P.reshape(-1)
df["flooded"] = (df["n_claims"] > 0).astype(np.int8)
df["log_paid"] = np.log1p(df["paid"]).astype(np.float32)
df["n_paid_claims"] = NP.reshape(-1)
df["log_paid_per_claim"] = np.log1p(df["paid"] / np.maximum(df["n_paid_claims"], 1)).astype(np.float32)
mnum = np.tile(months.month.values, Z)
df["month_sin"] = np.sin(2 * np.pi * mnum / 12).astype(np.float32)
df["month_cos"] = np.cos(2 * np.pi * mnum / 12).astype(np.float32)

static = zips[["zcta", "state", "area_km2"]].copy()
static["log_area"] = np.log1p(static["area_km2"])
for f in ["terrain.parquet", "landcover.parquet", "policies_zip.parquet"]:
    p = INTERIM / f
    if p.exists():
        static = static.merge(pd.read_parquet(p).drop(columns=["source"], errors="ignore"), on="zcta", how="left")
static["log_policies"] = np.log1p(static["n_policies"]) if "n_policies" in static else np.nan
df = df.merge(static, on="zcta", how="left")       # merge keeps left row order

df["split"] = np.where(df["month"] <= TRAIN_END, "train", np.where(df["month"] <= VAL_END, "val", "test"))
df["helene"] = df["state"].isin(HELENE_STATES) & df["month"].isin(HELENE_MONTHS)

FEATURES = (list(feat) + ["month_sin", "month_cos"] + list(hist) +
            ["elev_center", "elev_mean", "relief", "center_minus_min", "center_minus_ring",
             "impervious_pct", "sfha_share", "log_policies", "log_area"])
FEATURES = [f for f in FEATURES if f in df.columns and df[f].notna().any()]

df.to_parquet(PROCESSED / "dataset.parquet", index=False)
np.save(PROCESSED / "seq.npy", seq.reshape(Z * M, SEQ_DAYS))
json.dump({"features": FEATURES}, open(PROCESSED / "features.json", "w"), indent=2)

print(f"Rows: {len(df):,}  ZIPs: {Z:,}  months: {M}")
print(df.groupby("split")["flooded"].agg(["size", "sum", "mean"]).rename(
    columns={"size": "rows", "sum": "flood_rows", "mean": "flood_rate"}))
print(f"Helene rows: {df['helene'].sum():,} (flooded: {df.loc[df.helene, 'flooded'].sum():,})")
print(f"{len(FEATURES)} features:", FEATURES)
