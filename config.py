"""Project settings. Change these to make the project bigger or smaller."""
from pathlib import Path

# States to study. Helene states + Indiana/Ohio (Aug 2026 Midwest flood story).
# Tip: start with ["NC", "IN"] for a fast first run, then add the rest.
STATES = ["NC", "SC", "GA", "TN", "VA", "IN", "OH"]

START = "2010-01-01"     # first day of data
END = "2025-12-31"       # last day of data (recent claims are still being filed)

# Time-based split (no shuffling across time)
TRAIN_END = "2020-12"    # train: 2010-01 .. 2020-12
VAL_END = "2022-12"      # validation: 2021-01 .. 2022-12, test: 2023-01 .. END
CV_YEARS = [2018, 2019, 2020]   # time-based CV folds inside the training period

# Held-out disaster: Hurricane Helene (landfall Sept 26, 2024). It is in the test period,
# so the models never see it during training.
HELENE_STATES = ["NC", "SC", "GA", "TN", "VA"]
HELENE_MONTHS = ["2024-09", "2024-10"]

SEQ_DAYS = 61            # LSTM input: daily rain for the 61 days ending on the last day of the month
NEG_PER_POS = 10         # training: keep all flood months + 10x as many no-flood months
FEMA_LOW_RISK_SHARE = 0.20   # a ZIP is "FEMA low risk" if < 20% of its policies are in A/V zones
TOP_RISK_PCT = 0.10      # "model high risk" = top 10% of ZIPs by predicted risk
SEED = 42

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
MODELS = RESULTS / "models"
for p in [RAW, INTERIM, PROCESSED, RESULTS, FIGURES, MODELS]:
    p.mkdir(parents=True, exist_ok=True)

# Regression target: "log_paid_per_claim" (avg $ per paid claim) or "log_paid" (total $ in ZIP-month)
REG_TARGET = "log_paid"
