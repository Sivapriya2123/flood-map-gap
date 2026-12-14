"""Step 4: Daily rainfall per ZIP from NOAA GHCN-Daily weather stations.
For each ZIP we average the 3 nearest long-record stations (within 40 km), weighted by distance.
Output: data/interim/rain_zip.npy (ZIPs x days, mm), rain_dates.npy, rain_zcta.csv
"""
import io
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree
from tqdm import tqdm
from config import START, END, RAW, INTERIM
from utils import get, download

GHCN = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/"
SERVICE = "https://www.ncei.noaa.gov/access/services/data/v1"
ACCESS = "https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access/"
K, MAX_KM, BATCH = 3, 40, 20
y0, y1 = int(START[:4]), int(END[:4])
out_dir = RAW / "noaa"

print("Step 4: rainfall")
zips = pd.read_parquet(INTERIM / "zips.parquet")
inv_file = download(GHCN + "ghcnd-inventory.txt", out_dir / "ghcnd-inventory.txt")
inv = pd.read_csv(inv_file, sep=r"\s+", header=None, names=["id", "lat", "lon", "element", "first", "last"])

# Long-record US rain gauges near our ZIP codes
st = inv[(inv["element"] == "PRCP") & inv["id"].str.startswith("US")
         & (inv["first"] <= y0 + 2) & (inv["last"] >= y1)]
pad = 0.5
st = st[st["lat"].between(zips.lat.min() - pad, zips.lat.max() + pad)
        & st["lon"].between(zips.lon.min() - pad, zips.lon.max() + pad)].reset_index(drop=True)
print(f"  candidate stations: {len(st):,}")

tree = BallTree(np.radians(st[["lat", "lon"]].values), metric="haversine")
dist, idx = tree.query(np.radians(zips[["lat", "lon"]].values), k=K)
dist_km = dist * 6371.0
need = sorted(set(st.loc[idx[dist_km <= MAX_KM], "id"]))
print(f"  stations needed: {len(need):,}")


def fetch_batch(ids, i):
    cache = out_dir / "batches" / f"batch_{i:04d}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    try:
        r = get(SERVICE, {"dataset": "daily-summaries", "stations": ",".join(ids), "startDate": START,
                          "endDate": END, "dataTypes": "PRCP", "format": "csv", "units": "metric"})
        df = pd.read_csv(io.StringIO(r.text), usecols=["STATION", "DATE", "PRCP"])
    except Exception as e:      # fallback: one full file per station (PRCP in tenths of mm)
        print(f"\n  service failed for batch {i} ({e}); using per-station files")
        parts = []
        for sid in ids:
            try:
                d = pd.read_csv(io.StringIO(get(ACCESS + sid + ".csv").text),
                                usecols=["STATION", "DATE", "PRCP"], low_memory=False)
                d["PRCP"] = pd.to_numeric(d["PRCP"], errors="coerce") / 10.0
                parts.append(d[(d["DATE"] >= START) & (d["DATE"] <= END)])
            except Exception as e2:
                print(f"  skip {sid}: {e2}")
        df = pd.concat(parts) if parts else pd.DataFrame(columns=["STATION", "DATE", "PRCP"])
    df["PRCP"] = pd.to_numeric(df["PRCP"], errors="coerce")
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


batches = [need[i:i + BATCH] for i in range(0, len(need), BATCH)]
data = pd.concat([fetch_batch(b, i) for i, b in enumerate(tqdm(batches, desc="  downloading"))])

# Station x day matrix
dates = pd.date_range(START, END, freq="D")
sid_pos = {s: i for i, s in enumerate(need)}
S = np.full((len(need), len(dates)), np.nan, dtype=np.float32)
data["d"] = (pd.to_datetime(data["DATE"]) - dates[0]).dt.days
data = data[data["STATION"].isin(sid_pos) & data["d"].between(0, len(dates) - 1)]
S[data["STATION"].map(sid_pos).values, data["d"].values] = data["PRCP"].values
S[(S < 0) | (S > 1000)] = np.nan       # drop impossible values

# ZIP x day: inverse-distance weighted mean of nearby stations (ignoring missing days)
Z = np.zeros((len(zips), len(dates)), dtype=np.float32)
W = np.zeros_like(Z)
for k in range(K):
    ok = dist_km[:, k] <= MAX_KM
    rows = np.where(ok)[0]
    srow = np.array([sid_pos.get(s, -1) for s in st.loc[idx[rows, k], "id"]])
    keep = srow >= 0
    rows, srow = rows[keep], srow[keep]
    w = (1.0 / np.maximum(dist_km[rows, k], 1.0))[:, None]
    vals = S[srow]
    has = ~np.isnan(vals)
    Z[rows] += np.where(has, vals, 0) * w
    W[rows] += has * w
rain = np.where(W > 0, Z / np.maximum(W, 1e-9), np.nan).astype(np.float32)
missing = np.isnan(rain).mean()
# Fill gaps with that day's average over all ZIPs, then 0
day_mean = np.nanmean(rain, axis=0)
rain = np.where(np.isnan(rain), np.nan_to_num(day_mean)[None, :], rain).astype(np.float32)

np.save(INTERIM / "rain_zip.npy", rain)
np.save(INTERIM / "rain_dates.npy", dates.values.astype("datetime64[D]"))
zips[["zcta"]].to_csv(INTERIM / "rain_zcta.csv", index=False)
print(f"Saved rainfall: {rain.shape[0]:,} ZIPs x {rain.shape[1]:,} days ({missing:.1%} filled)")
