"""Loading data + time-based folds shared by the model scripts."""
import json
import numpy as np
import pandas as pd
from config import PROCESSED, CV_YEARS, NEG_PER_POS, SEED


def load():
    df = pd.read_parquet(PROCESSED / "dataset.parquet")
    feats = json.load(open(PROCESSED / "features.json"))["features"]
    return df, feats


def train_sample(df, seed=SEED):
    """All flooded training rows + NEG_PER_POS x as many random non-flooded rows."""
    tr = df[df["split"] == "train"]
    pos = tr.index[tr["flooded"] == 1]
    neg = tr.index[tr["flooded"] == 0]
    rng = np.random.default_rng(seed)
    neg = rng.choice(neg, size=min(len(neg), NEG_PER_POS * len(pos)), replace=False)
    idx = np.sort(np.concatenate([pos, neg]))
    return idx


def year_folds(months):
    """Time-based CV: for each year Y in CV_YEARS, train on years < Y and validate on Y."""
    years = pd.Series(months).str[:4].astype(int).values
    folds = []
    for y in CV_YEARS:
        tr, va = np.where(years < y)[0], np.where(years == y)[0]
        if len(tr) and len(va):
            folds.append((tr, va))
    return folds
