# Where the Map Says Safe: Predicting Hidden Flood Damage for Homebuyers

CS 6140 Machine Learning project, Sivapriya Sugumaran.

FEMA flood maps decide who must buy flood insurance, but many floods happen outside the mapped
high-risk zones. This project predicts, for every ZIP code and month, (1) whether homes will
file flood insurance claims (classification) and (2) how much damage will be paid (regression),
from daily rainfall, terrain, paved surface and flood history. It then finds the **map gap**
(ZIPs the model rates high risk that FEMA rates low risk), tests the models on **Hurricane Helene
(2024)**, which they never saw in training, and explains predictions with **SHAP**.

## Data (all free, no API keys)
| Data | Source | Used for |
|---|---|---|
| Flood insurance claims | FEMA OpenFEMA, NFIP Redacted Claims v3 | labels, flood history |
| Flood insurance policies | FEMA OpenFEMA, NFIP Redacted Policies v3 | FEMA zone mix per ZIP |
| Daily rainfall | NOAA GHCN-Daily (NCEI Access Data Service) | rain features, LSTM sequences |
| Elevation | USGS 3DEP (Elevation Point Query Service) | terrain features |
| Paved surface | NLCD Fractional Impervious Surface (manual download) | land cover feature |
| ZIP boundaries | US Census 2020 ZCTA + state shapefiles | ZIP list, maps |

## Setup
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Google Colab works too: upload the folder, then `!pip install -r requirements.txt` and run each
step with `!python s01_zip_codes.py` and so on. Use a GPU runtime for step 9.

## Optional: 2 minute smoke test (fake data, no internet)
```bash
python make_fake_data.py
python s07_build_dataset.py && python s08_classic_models.py
QUICK=1 python s09_deep_models.py && python s10_analysis.py
rm -rf data results        # clean up before the real run
```

## Run the real pipeline (in order)
| Step | Command | What it does | Output |
|---|---|---|---|
| 1 | `python s01_zip_codes.py` | ZIP areas for the chosen states | `data/interim/zips.parquet` |
| 2 | `python s02_claims.py` | FEMA flood claims 2010 to 2025 | `claims.parquet` |
| 3 | `python s03_policies.py` | share of policies in FEMA A/V zones per ZIP | `policies_zip.parquet` |
| 4 | `python s04_rainfall.py` | daily rain per ZIP from nearest 3 stations | `rain_zip.npy` |
| 5 | `python s05_terrain.py` | elevation and low-spot features | `terrain.parquet` |
| 6 | `python s06_landcover.py` | paved surface % (needs one manual NLCD download, see the file) | `landcover.parquet` |
| 7 | `python s07_build_dataset.py` | one row per ZIP per month + 61-day rain sequences | `data/processed/` |
| 8 | `python s08_classic_models.py` | Logistic Reg, Random Forest, Gradient Boosting; Poly Ridge, RF, GB regressors; time-based CV | `results/metrics_*` |
| 9 | `python s09_deep_models.py` | PyTorch MLP and LSTM (classification + regression), tuning grid | `results/*_dnn*` |
| 10 | `python s10_analysis.py` | tables, map gap, Helene test, SHAP, figures | `results/`, `results/figures/` |

Or run everything: `bash run_all.sh`. Downloads are cached, so a failed step can just be re-run.
Settings (states, years, splits) are in `config.py`. For a fast first run set `STATES = ["NC", "IN"]`.

## Method
* **Unit:** ZIP code x month. Label `flooded` = at least one NFIP claim; `log_paid` = log(1 + $ paid).
* **Features:** monthly rain total, max 1-day and 3-day rain, heavy-rain days, prior 30-day rain,
  season, past 5-year flood history (strictly past months only), elevation, local relief,
  "center lower than surroundings", paved %, FEMA A/V share, policy count, ZIP area.
* **Split by time:** train 2010 to 2020, validation 2021 to 2022, test 2023 to 2025.
  Hyperparameters chosen by time-based CV (train on years before Y, validate on Y, for Y = 2018, 2019, 2020).
* **Imbalance:** training keeps every flood month and 10x as many random non-flood months;
  evaluation uses all rows. Main metric: PR-AUC (better than accuracy for rare events).
* **Map gap:** FEMA low risk = under 20% of policies in A/V zones; model high risk = top 10% of
  ZIPs by average predicted risk over the test period.
* **Helene:** NC, SC, GA, TN, VA in Sept to Oct 2024 (test period, never trained on).

## Results
Fill in after running step 10: `results/summary_classification.csv`, `results/summary_regression.csv`,
`results/map_gap_summary.csv`, `results/helene_test.csv`, and figures in `results/figures/`.
