"""Step 6: Paved (impervious) surface % per ZIP from NLCD.
MANUAL DOWNLOAD (one file): go to https://www.mrlc.gov/data , filter Products to
"Fractional Impervious Surface", pick a CONUS year (e.g. 2021 or the latest Annual NLCD),
download it, unzip, and put the .tif file in data/raw/nlcd/
If no file is found, this step writes empty values and the models still run.
Output: data/interim/landcover.parquet
"""
import numpy as np
import pandas as pd
import geopandas as gpd
from config import INTERIM, RAW

print("Step 6: land cover (impervious surface)")
tifs = sorted((RAW / "nlcd").glob("**/*.tif")) if (RAW / "nlcd").exists() else []
geo = gpd.read_parquet(INTERIM / "zips_geo.parquet")

if not tifs:
    print("  No NLCD .tif found in data/raw/nlcd/ . Writing empty values (see instructions at top).")
    out = pd.DataFrame({"zcta": geo["zcta"], "impervious_pct": np.nan})
else:
    import rasterio
    from rasterstats import zonal_stats
    tif = tifs[0]
    print(f"  using {tif.name}")
    with rasterio.open(tif) as src:
        crs, nodata = src.crs, src.nodata
    g = geo.to_crs(crs)
    stats = zonal_stats(g.geometry, str(tif), stats=["mean"], nodata=nodata if nodata is not None else 255)
    vals = np.array([s["mean"] if s["mean"] is not None else np.nan for s in stats], dtype=float)
    vals[(vals < 0) | (vals > 100)] = np.nan
    out = pd.DataFrame({"zcta": geo["zcta"].values, "impervious_pct": vals})

out.to_parquet(INTERIM / "landcover.parquet", index=False)
print(f"Saved land cover for {out['impervious_pct'].notna().sum():,} ZIPs")
