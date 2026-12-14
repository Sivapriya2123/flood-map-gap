"""Step 3: FEMA flood zone mix per ZIP, from NFIP policies (one recent year).
sfha_share = share of policies in high-risk A/V zones. Low share = "FEMA says low risk".
If the policies API fails, falls back to claims from the TRAINING years only.
Output: data/interim/policies_zip.parquet: zcta, n_policies, sfha_share
"""
import numpy as np
import pandas as pd
from config import STATES, TRAIN_END, RAW, INTERIM
from utils import get

URL = "https://www.fema.gov/api/open/v3/NfipPolicies"
YEAR = 2023
PAGE = 10000


def records(js):
    for k, v in js.items():
        if k != "metadata" and isinstance(v, list):
            return v
    return []


def is_sfha(zone):
    z = str(zone).upper().strip()
    return z[:1] in ("A", "V")


def fetch_state(st):
    cache = RAW / "fema" / f"policies_{st}_{YEAR}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    rows, skip = [], 0
    while True:
        params = {"$filter": f"propertyState eq '{st}' and policyEffectiveDate ge '{YEAR}-01-01' "
                             f"and policyEffectiveDate lt '{YEAR + 1}-01-01'",
                  "$select": "id,propertyState,reportedZipCode,ratedFloodZone,policyEffectiveDate",
                  "$top": PAGE, "$skip": skip, "$orderby": "id", "$format": "json"}
        page = records(get(URL, params).json())
        rows += page
        print(f"  {st}: {len(rows):,} policies", end="\r")
        if len(page) < PAGE:
            break
        skip += PAGE
    df = pd.DataFrame(rows)
    df.to_parquet(cache, index=False)
    print(f"  {st}: {len(df):,} policies")
    return df


print(f"Step 3: FEMA flood zones per ZIP (policies in {YEAR})")
try:
    pol = pd.concat([fetch_state(s) for s in STATES], ignore_index=True)
    pol["zcta"] = pol["reportedZipCode"].astype(str).str.extract(r"(\d{5})")[0]
    pol["sfha"] = pol["ratedFloodZone"].map(is_sfha)
    out = pol.dropna(subset=["zcta"]).groupby("zcta").agg(n_policies=("sfha", "size"),
                                                          sfha_share=("sfha", "mean")).reset_index()
    out["source"] = "policies"
except Exception as e:
    print(f"\n  Policies API failed ({e}).\n  Falling back to claims from the training years.")
    c = pd.read_parquet(INTERIM / "claims.parquet")
    c = c[c["date"] <= pd.Period(TRAIN_END).end_time]
    c["sfha"] = c["zone"].map(is_sfha)
    out = c.groupby("zcta").agg(sfha_share=("sfha", "mean")).reset_index()
    out["n_policies"] = np.nan
    out["source"] = "claims_fallback"

out.to_parquet(INTERIM / "policies_zip.parquet", index=False)
print(f"Saved zone info for {len(out):,} ZIP codes. Median A/V share: {out['sfha_share'].median():.2f}")
