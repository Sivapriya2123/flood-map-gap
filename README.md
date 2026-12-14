
# Where the Map Says Safe: Predicting Hidden Flood Damage for Homebuyers

CS 6140 Machine Learning project, Sivapriya Sugumaran (Northeastern University, Fall 2026).

FEMA flood maps decide who must buy flood insurance, but many floods happen outside the mapped
high-risk zones. This project predicts, for every ZIP code and month, (1) whether homes will
file flood insurance claims (classification) and (2) how many dollars will be paid (regression),
from daily rainfall, terrain, paved surface and flood history. It then finds the **map gap**
(ZIPs the model rates high risk that FEMA rates low risk), tests the models on **Hurricane Helene
(2024)**, which they never saw in training, and explains predictions with **SHAP**.

## Key results
* **Map gap:** 56 ZIP codes that FEMA rates low risk are in the model's top 10% riskiest.
  **80.4% of them had flood claims in 2023 to 2025, vs 6.8% of other FEMA low-risk ZIPs (about 12x).**
* **Hurricane Helene (held out):** in September 2024 the LSTM warned about 76.8% of the 496 ZIPs
  that flooded, and 81.2% of the flooded ZIPs that FEMA called low risk.
* **Classification (test, 2023 to 2025):** ROC-AUC 0.92 to 0.93 and PR-AUC 0.30 to 0.32 for all
  models, vs 0.014 for random guessing. The LSTM is best on validation.
* **Regression:** predicting dollars paid is much harder (test R2 up to 0.16). Predicting average
  dollars per claim gives R2 near 0, so per-house damage needs house-level data.

| Classifier | ROC-AUC | PR-AUC | Recall at top 10% | Helene PR-AUC |
|---|---|---|---|---|
| LSTM (PyTorch) | 0.929 | 0.322 | 0.768 | 0.590 |
| MLP (PyTorch) | 0.927 | 0.316 | 0.768 | 0.576 |
| Random forest | 0.931 | 0.317 | 0.776 | 0.579 |
| Gradient boosting | 0.934 | 0.312 | 0.774 | 0.584 |
| Logistic regression | 0.923 | 0.303 | 0.758 | 0.585 |

| Regressor (log $ paid) | RMSE | R2 | Median abs error |
|---|---|---|---|
| Random forest | 1.748 | 0.164 | $22.1k |
| Linear (polynomial basis, Ridge) | 1.750 | 0.162 | $28.0k |
| MLP (PyTorch) | 1.756 | 0.156 | $24.8k |
| Gradient boosting | 1.772 | 0.141 | $21.7k |
| LSTM (PyTorch) | 1.797 | 0.116 | $24.3k |

Figures are in `results/figures/` (map gap map, Helene map, SHAP, PR curves, hyperparameters).

## Data (all free, no API keys)
| Data | Source | Used for |
|---|---|---|
| Flood insurance claims | FEMA OpenFEMA, NFIP Redacted Claims v3 | labels, flood history |
| Flood insurance policies | FEMA OpenFEMA, NFIP Redacted Policies v3 (2023) | FEMA zone mix per ZIP |
| Daily rainfall | NOAA GHCN-Daily (NCEI Access Data Service) | rain features, LSTM sequences |
| Elevation | SRTM 1 arc-second (30 m), AWS Terrain Tiles open dataset | terrain features |
| Paved surface | Annual NLCD 2023 Fractional Impervious Surface (MRLC) | land cover feature |
| ZIP boundaries | US Census 2020 ZCTA and state shapefiles | ZIP list, maps |

Study area: NC, SC, GA, TN, VA, IN, OH (5,609 ZIP codes), 2010 to 2025, 1,076,928 ZIP-month rows.

## Setup
```bash
git clone https://github.com/Sivapriya2123/flood-map-gap.git
cd flood-map-gap
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Google Colab works too (this is how the results were produced, on a T4 GPU): put the folder in
Google Drive, `%cd` into it, `!pip install -r requirements.txt`, then run each step with `!python ...`.

## Run the pipeline (in order)
| Step | Command | What it does | Time (Colab) |
|---|---|---|---|
| 1 | `python s01_zip_codes.py` | ZIP areas for the chosen states | 1 min |
| 2 | `python s02_claims.py` | FEMA flood claims | 2 min |
| 3 | `python s03_policies.py` | share of policies in FEMA A/V zones per ZIP | 5 min |
| 4 | `python s04_rainfall.py` | daily rain per ZIP from the 3 nearest stations | 8 min |
| 5 | `python s05_terrain.py` | elevation and low-spot features | 3 min |
| 6 | `python s06_landcover.py` | paved surface % (needs the NLCD file, see below) | 2 min |
| 7 | `python s07_build_dataset.py` | one row per ZIP per month + 61-day rain sequences | 1 min |
| 8 | `python s08_classic_models.py` | Logistic Reg, Random Forest, Gradient Boosting; Ridge with polynomial basis, RF, GB regressors | 20 min |
| 9 | `python s09_deep_models.py` | PyTorch MLP and LSTM (classification + regression) | 3 min (GPU) |
| 10 | `python s10_analysis.py` | tables, map gap, Helene test, SHAP, figures | 6 min |

Or run everything: `bash run_all.sh`. Downloads are cached, so a failed step can be re-run.

**NLCD file for step 6:** download "Annual_NLCD_FctImp_2023_CU_C1V2.zip" from
https://www.mrlc.gov/data (Fractional Impervious Surface, CONUS, 2023), unzip it, and put the
`.tif` in `data/raw/nlcd/`. Without it, step 6 leaves that feature empty and the rest still runs.

**Quick check without internet:** `python make_fake_data.py`, then steps 7 to 10
(`QUICK=1 python s09_deep_models.py` for a tiny grid). Delete `data/` and `results/` afterwards.

Settings (states, years, splits, regression target) are in `config.py`.

## Method
* **Unit:** ZIP code x month. Label `flooded` = at least one NFIP claim. Regression target =
  log(1 + total $ paid), on months with money paid (30.5% of flood months had $0 paid).
* **Features (21):** monthly rain total, max 1-day and 3-day rain, days over 25 and 50 mm, prior
  30-day rain, season, past 5-year and all-time flood history (strictly past months only),
  elevation, local relief, center lower than surroundings, paved %, FEMA A/V share, policy count, ZIP area.
* **LSTM input:** daily rain for the 61 days ending on the last day of the month, joined with the tabular features.
* **Split by time:** train 2010 to 2020, validation 2021 to 2022, test 2023 to 2025.
  Hyperparameters chosen by time-based CV (train on years before Y, validate on Y, Y = 2018, 2019, 2020);
  neural nets tuned on the validation years with early stopping.
* **Imbalance:** training keeps every flood month and 10x as many random non-flood months;
  evaluation uses all rows. Main metric: PR-AUC. Model outputs are relative risk scores, not calibrated probabilities.
* **Map gap:** FEMA low risk = under 20% of a ZIP's policies in A/V zones; model high risk = top
  10% of ZIPs by average predicted risk over the test period.
* **Helene:** NC, SC, GA, TN, VA in Sept and Oct 2024 (test period, never trained on).

## Limitations
* Claims only exist where homes are insured, so the policy count is a strong feature (exposure).
* ZIP-level features cannot explain per-house damage severity.
* Neural net results vary slightly between GPU runs.
