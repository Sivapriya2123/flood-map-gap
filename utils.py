"""Shared helpers: downloads with retries, metrics."""
import time
from pathlib import Path
from urllib.parse import urlencode, quote

import numpy as np
import requests
from sklearn.metrics import (average_precision_score, roc_auc_score, f1_score,
                             precision_score, recall_score, mean_squared_error,
                             mean_absolute_error, r2_score, precision_recall_curve)

HEADERS = {"User-Agent": "flood-map-gap-student-project"}


def get(url, params=None, tries=5, timeout=120):
    """GET with retries. Params are encoded with %20 for spaces (OpenFEMA likes that)."""
    if params:
        url = url + "?" + urlencode(params, quote_via=quote, safe=",'$:")
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            if r.status_code == 200:
                return r
            if r.status_code in (400, 404):      # bad query: retrying will not help
                r.raise_for_status()
            last = f"HTTP {r.status_code}"
        except requests.HTTPError:
            raise
        except Exception as e:                   # network hiccup
            last = repr(e)
        time.sleep(2 ** i)
    raise RuntimeError(f"Failed after {tries} tries: {url[:200]} ({last})")


def download(url, dest: Path):
    """Download a file once (skips if it already exists)."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  already have {dest.name}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url}")
    with requests.get(url, headers=HEADERS, stream=True, timeout=300) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    return dest


def best_threshold(y, p):
    """Threshold that maximizes F1 (picked on validation data only)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.nanargmax(f1[:-1])) if len(thr) else 0
    return float(thr[i]) if len(thr) else 0.5


def cls_metrics(y, p, thr):
    y = np.asarray(y); p = np.asarray(p); yhat = (p >= thr).astype(int)
    out = {"n": len(y), "positives": int(y.sum())}
    if y.min() == y.max():
        out.update(roc_auc=np.nan, pr_auc=np.nan)
    else:
        out.update(roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p))
    out.update(f1=f1_score(y, yhat, zero_division=0),
               precision=precision_score(y, yhat, zero_division=0),
               recall=recall_score(y, yhat, zero_division=0))
    # recall when we flag the top 10% riskiest rows (useful "warning list" metric)
    k = max(1, int(0.10 * len(p)))
    top = np.argsort(-p)[:k]
    out["recall_at_top10pct"] = y[top].sum() / max(1, y.sum())
    return out


def reg_metrics(y_log, p_log):
    y_log = np.asarray(y_log); p_log = np.asarray(p_log)
    return {"n": len(y_log),
            "rmse_log": float(np.sqrt(mean_squared_error(y_log, p_log))),
            "mae_log": float(mean_absolute_error(y_log, p_log)),
            "r2_log": float(r2_score(y_log, p_log)),
            "median_abs_err_usd": float(np.median(np.abs(np.expm1(y_log) - np.expm1(p_log))))}
