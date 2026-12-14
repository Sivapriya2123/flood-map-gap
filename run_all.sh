#!/usr/bin/env bash
# Runs the whole pipeline in order. Each step caches its downloads, so you can re-run safely.
set -e
python s01_zip_codes.py
python s02_claims.py
python s03_policies.py
python s04_rainfall.py
python s05_terrain.py
python s06_landcover.py
python s07_build_dataset.py
python s08_classic_models.py
python s09_deep_models.py
python s10_analysis.py
