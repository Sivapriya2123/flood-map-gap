"""Step 5: Terrain per ZIP (elevation, local relief, low-spot features).
Uses SRTM 1 arc-second (~30 m) elevation tiles from the free AWS "Terrain Tiles" open dataset
(no key, no rate limit). We sample 5 points per ZIP (center + 1.5 km N/S/E/W).
A ZIP whose center sits lower than its surroundings collects water.
Output: data/interim/terrain.parquet
"""
import gzip
import numpy as np
import pandas as pd
import requests
from tqdm import tqdm
from config import INTERIM, RAW

TILE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/skadi/{d}/{n}.hgt.gz"
OFF_KM = 1.5
tile_dir = RAW / "elevation" / "tiles"
tile_dir.mkdir(parents=True, exist_ok=True)

print("Step 5: terrain")
zips = pd.read_parquet(INTERIM / "zips.parquet")
pts = []
for z, la, lo in zips[["zcta", "lat", "lon"]].itertuples(index=False):
    dlat = OFF_KM / 111.0
    dlon = OFF_KM / (111.0 * np.cos(np.radians(la)))
    for name, (a, b) in {"c": (la, lo), "n": (la + dlat, lo), "s": (la - dlat, lo),
                         "e": (la, lo + dlon), "w": (la, lo - dlon)}.items():
        pts.append((z, name, a, b))
pts = pd.DataFrame(pts, columns=["zcta", "pt", "lat", "lon"])
pts["tlat"] = np.floor(pts["lat"]).astype(int)
pts["tlon"] = np.floor(pts["lon"]).astype(int)
pts["elev"] = np.nan


def tile_name(tlat, tlon):
    d = f"{'N' if tlat >= 0 else 'S'}{abs(tlat):02d}"
    return d, f"{d}{'E' if tlon >= 0 else 'W'}{abs(tlon):03d}"


def load_tile(tlat, tlon):
    d, n = tile_name(tlat, tlon)
    f = tile_dir / f"{n}.hgt.gz"
    if not f.exists():
        r = requests.get(TILE_URL.format(d=d, n=n), timeout=120)
        if r.status_code != 200:
            return None                       # ocean tile or missing
        f.write_bytes(r.content)
    a = np.frombuffer(gzip.decompress(f.read_bytes()), dtype=">i2")
    size = int(round(np.sqrt(a.size)))
    a = a.reshape(size, size).astype(np.float32)
    a[a < -1000] = np.nan                     # voids
    return a


groups = pts.groupby(["tlat", "tlon"]).groups
for (tlat, tlon), idx in tqdm(groups.items(), desc="  tiles"):
    a = load_tile(tlat, tlon)
    if a is None:
        continue
    n = a.shape[0] - 1                        # row 0 = north edge, col 0 = west edge
    la, lo = pts.loc[idx, "lat"].values, pts.loc[idx, "lon"].values
    r = np.clip(np.round((tlat + 1 - la) * n).astype(int), 0, n)
    c = np.clip(np.round((lo - tlon) * n).astype(int), 0, n)
    pts.loc[idx, "elev"] = a[r, c]

w = pts.pivot(index="zcta", columns="pt", values="elev")
allp, ring = w[["c", "n", "s", "e", "w"]], w[["n", "s", "e", "w"]]
out = pd.DataFrame({
    "elev_center": w["c"],
    "elev_mean": allp.mean(axis=1),
    "relief": allp.max(axis=1) - allp.min(axis=1),
    "center_minus_min": w["c"] - ring.min(axis=1),
    "center_minus_ring": w["c"] - ring.mean(axis=1),     # negative = center is in a low spot
}).reset_index()
out.to_parquet(INTERIM / "terrain.parquet", index=False)
print(f"Saved terrain for {len(out):,} ZIPs ({out['elev_center'].isna().mean():.1%} missing)")
print(out.describe().round(1).to_string())
