"""Smoke test: creates small FAKE data in data/interim so you can check that steps 7-10 run
on your machine before downloading the real data. Run:  python make_fake_data.py
Then: python s07_build_dataset.py && python s08_classic_models.py && QUICK=1 python s09_deep_models.py && python s10_analysis.py
Delete the data/ and results/ folders afterwards, then run the real pipeline from step 1.
"""
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box
from config import START, END, INTERIM

rng = np.random.default_rng(0)
n_per = 40
st_box = {"NC": (-82, 34.5, -76, 36.5), "IN": (-87.5, 38, -85, 41.5), "VA": (-82, 36.6, -76, 39)}
rows, geoms = [], []
for st, (x0, y0, x1, y1) in st_box.items():
    for i in range(n_per):
        lon, lat = rng.uniform(x0, x1 - 0.2), rng.uniform(y0, y1 - 0.2)
        z = f"{len(rows) + 10000:05d}"
        rows.append((z, st, lat + 0.1, lon + 0.1, rng.uniform(5, 300)))
        geoms.append(box(lon, lat, lon + 0.2, lat + 0.2))
zips = pd.DataFrame(rows, columns=["zcta", "state", "lat", "lon", "area_km2"])
zips.to_parquet(INTERIM / "zips.parquet", index=False)
gpd.GeoDataFrame(zips[["zcta", "state"]], geometry=geoms, crs=4326).to_parquet(INTERIM / "zips_geo.parquet")
gpd.GeoDataFrame({"STUSPS": list(st_box)}, geometry=[box(*b) for b in st_box.values()], crs=4326
                 ).to_parquet(INTERIM / "states_geo.parquet")

dates = pd.date_range(START, END, freq="D")
Z, D = len(zips), len(dates)
rain = rng.gamma(0.3, 8, size=(Z, D)).astype(np.float32) * (rng.random((Z, D)) < 0.35)
storms = rng.choice(D, 60, replace=False)
helene = dates.get_loc(pd.Timestamp("2024-09-26"))
storms = np.append(storms, helene)
for s in storms:
    hit = rng.random(Z) < 0.4
    if s == helene:
        hit = zips["state"].isin(["NC", "VA"]).values
    rain[hit, s:s + 3] += rng.uniform(40, 150, size=(hit.sum(), 1))
np.save(INTERIM / "rain_zip.npy", rain)
np.save(INTERIM / "rain_dates.npy", dates.values.astype("datetime64[D]"))
zips[["zcta"]].to_csv(INTERIM / "rain_zcta.csv", index=False)

terr = pd.DataFrame({"zcta": zips.zcta, "elev_center": rng.uniform(0, 500, Z)})
terr["elev_mean"] = terr.elev_center + rng.normal(0, 10, Z)
terr["relief"] = rng.uniform(1, 80, Z)
terr["center_minus_min"] = rng.uniform(0, 30, Z)
terr["center_minus_ring"] = rng.normal(0, 8, Z)
terr.to_parquet(INTERIM / "terrain.parquet", index=False)
pd.DataFrame({"zcta": zips.zcta, "impervious_pct": rng.uniform(0, 60, Z)}).to_parquet(INTERIM / "landcover.parquet", index=False)
sfha = rng.beta(1, 4, Z)
pd.DataFrame({"zcta": zips.zcta, "n_policies": rng.integers(5, 2000, Z), "sfha_share": sfha}
             ).to_parquet(INTERIM / "policies_zip.parquet", index=False)

# claims: more likely with heavy 3-day rain, low terrain, paved ground
claims = []
for zi in range(Z):
    r3 = np.convolve(rain[zi], np.ones(3), "same")
    logit = -9 + 0.045 * r3 - 0.004 * terr.elev_center[zi] - 0.08 * terr.center_minus_ring[zi] + 2 * sfha[zi]
    p = 1 / (1 + np.exp(-logit))
    days = np.where(rng.random(D) < p)[0]
    for d in days:
        claims.append((zips.zcta[zi], zips.state[zi], dates[d], float(rng.lognormal(9 + 0.01 * r3[d], 1)), "X"))
pd.DataFrame(claims, columns=["zcta", "state", "date", "paid", "zone"]).to_parquet(INTERIM / "claims.parquet", index=False)
print(f"Fake data written: {Z} ZIPs, {len(claims):,} claims")
