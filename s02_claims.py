"""Step 2: FEMA flood insurance claims (NFIP Redacted Claims v3, OpenFEMA API, no key needed).
Output: data/interim/claims.parquet with one row per claim: zcta, date, paid, zone.
"""
import pandas as pd
from config import STATES, START, END, RAW, INTERIM
from utils import get

URL = "https://www.fema.gov/api/open/v3/NfipClaims"
FIELDS = ["id", "state", "reportedZipCode", "dateOfLoss", "yearOfLoss",
          "netBuildingPaymentAmount", "netContentsPaymentAmount", "netIccPaymentAmount",
          "ratedFloodZone"]
PAGE = 10000
y0, y1 = int(START[:4]), int(END[:4])


def records(js):
    """The rows are under the dataset name key, e.g. js['NfipClaims']."""
    for k, v in js.items():
        if k != "metadata" and isinstance(v, list):
            return v
    return []


def fetch_state(st):
    cache = RAW / "fema" / f"claims_{st}.parquet"
    if cache.exists():
        print(f"  {st}: cached")
        return pd.read_parquet(cache)
    rows, skip, use_select = [], 0, True
    while True:
        params = {"$filter": f"state eq '{st}' and yearOfLoss ge {y0} and yearOfLoss le {y1}",
                  "$top": PAGE, "$skip": skip, "$orderby": "id", "$format": "json"}
        if use_select:
            params["$select"] = ",".join(FIELDS)
        try:
            page = records(get(URL, params).json())
        except Exception as e:
            if use_select:            # a field name changed: retry without $select
                print(f"  {st}: $select failed ({e}); retrying with all fields")
                use_select = False
                continue
            raise
        rows += page
        print(f"  {st}: {len(rows):,} claims", end="\r")
        if len(page) < PAGE:
            break
        skip += PAGE
    df = pd.DataFrame(rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    print(f"  {st}: {len(df):,} claims")
    return df


print("Step 2: FEMA flood claims")
df = pd.concat([fetch_state(s) for s in STATES], ignore_index=True)

# Paid amount = building + contents + ICC (handles old v2 names too, just in case)
pay_cols = [c for c in ["netBuildingPaymentAmount", "netContentsPaymentAmount", "netIccPaymentAmount",
                        "amountPaidOnBuildingClaim", "amountPaidOnContentsClaim",
                        "amountPaidOnIncreasedCostOfComplianceClaim"] if c in df.columns]
print("  payment columns used:", pay_cols)
df["paid"] = df[pay_cols].apply(pd.to_numeric, errors="coerce").fillna(0).clip(lower=0).sum(axis=1)
df["zcta"] = df["reportedZipCode"].astype(str).str.extract(r"(\d{5})")[0]
df["date"] = pd.to_datetime(df["dateOfLoss"], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
df["zone"] = df.get("ratedFloodZone", pd.Series(index=df.index, dtype=str)).astype(str).str.upper()
out = df.dropna(subset=["zcta", "date"])
out = out[(out["date"] >= START) & (out["date"] <= END)][["zcta", "state", "date", "paid", "zone"]]
out.to_parquet(INTERIM / "claims.parquet", index=False)
print(f"Saved {len(out):,} claims in {out['zcta'].nunique():,} ZIP codes")
print(out.groupby(out["date"].dt.year).size().rename("claims_per_year").to_string())
