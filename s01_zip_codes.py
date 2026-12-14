"""Step 1: ZIP code areas (Census ZCTAs) for the chosen states.
Output: data/interim/zips.parquet (one row per ZIP) and zips_geo.parquet (with shapes, for maps).
"""
import geopandas as gpd
from config import STATES, RAW, INTERIM
from utils import download

ZCTA_URL = "https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_zcta520_500k.zip"
STATE_URL = "https://www2.census.gov/geo/tiger/GENZ2020/shp/cb_2020_us_state_500k.zip"

print("Step 1: ZIP code boundaries")
zfile = download(ZCTA_URL, RAW / "census" / "cb_2020_us_zcta520_500k.zip")
sfile = download(STATE_URL, RAW / "census" / "cb_2020_us_state_500k.zip")

zcta = gpd.read_file(zfile).to_crs(4326)
states = gpd.read_file(sfile).to_crs(4326)
states = states[states["STUSPS"].isin(STATES)][["STUSPS", "geometry"]]

# Assign each ZIP to the state that contains a point inside it
pts = zcta[["ZCTA5CE20", "ALAND20", "geometry"]].copy()
pts["geometry"] = zcta.to_crs(5070).representative_point().to_crs(4326)
pts = gpd.sjoin(pts, states, how="inner", predicate="within")
pts = pts.drop_duplicates("ZCTA5CE20")

zips = pts.rename(columns={"ZCTA5CE20": "zcta", "STUSPS": "state"})
zips["lat"] = zips.geometry.y
zips["lon"] = zips.geometry.x
zips["area_km2"] = zips["ALAND20"] / 1e6
zips = zips[["zcta", "state", "lat", "lon", "area_km2"]].sort_values("zcta").reset_index(drop=True)
zips.to_parquet(INTERIM / "zips.parquet", index=False)

geo = zcta.rename(columns={"ZCTA5CE20": "zcta"})[["zcta", "geometry"]]
geo = geo[geo["zcta"].isin(zips["zcta"])].merge(zips[["zcta", "state"]], on="zcta")
geo.to_parquet(INTERIM / "zips_geo.parquet", index=False)
states.to_parquet(INTERIM / "states_geo.parquet", index=False)

print(zips.groupby("state").size().rename("zip_codes"))
print(f"Saved {len(zips)} ZIP codes")
