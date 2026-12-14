"""Step 9: Deep neural networks in PyTorch.
  MLP  : feed-forward net on the tabular features
  LSTM : reads the 61-day daily rain sequence, then joins it with the tabular features
Both are trained for classification (flooded?) and regression (log $ paid, flooded rows only).
Small hyperparameter grid, chosen by validation score (early stopping on validation).
Outputs in results/: metrics_*_dnn.csv, tuning_dnn.csv, curves_dnn.csv, preds_*_dnn.parquet
"""
import itertools
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from config import RESULTS, MODELS, PROCESSED, SEED, REG_TARGET
from common import load, train_sample
from utils import best_threshold, cls_metrics, reg_metrics
from sklearn.metrics import average_precision_score

QUICK = os.environ.get("QUICK") == "1"   # QUICK=1 = tiny grid for a fast test run
GRID = {"hidden": [64, 128], "lr": [1e-3, 3e-4], "dropout": [0.2]}
if QUICK:
    GRID = {"hidden": [32], "lr": [1e-3], "dropout": [0.2]}
EPOCHS, PATIENCE, BATCH = (3, 1, 1024) if QUICK else (15, 3, 1024)

torch.manual_seed(SEED); np.random.seed(SEED)
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Step 9: deep models on {dev}")

df, FEATS = load()
seq_all = np.load(PROCESSED / "seq.npy", mmap_mode="r")

# Preprocessing fitted on training rows only
tr_rows = df["split"] == "train"
med = df.loc[tr_rows, FEATS].median()
X_all = df[FEATS].fillna(med).values.astype(np.float32)
mu, sd = X_all[tr_rows.values].mean(0), X_all[tr_rows.values].std(0) + 1e-6
X_all = (X_all - mu) / sd
s_mu = float(np.log1p(np.asarray(seq_all[np.where(tr_rows)[0][::50]], dtype=np.float32)).mean())
s_sd = float(np.log1p(np.asarray(seq_all[np.where(tr_rows)[0][::50]], dtype=np.float32)).std() + 1e-6)


def get_seq(idx):
    s = np.log1p(np.asarray(seq_all[idx], dtype=np.float32))
    return ((s - s_mu) / s_sd)[:, :, None]


class MLP(nn.Module):
    def __init__(self, d, h, p):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(h, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, 1))

    def forward(self, x, s=None):
        return self.net(x).squeeze(-1)


class LSTMNet(nn.Module):
    def __init__(self, d, h, p):
        super().__init__()
        self.lstm = nn.LSTM(1, h, batch_first=True)
        self.head = nn.Sequential(nn.Linear(h + d, h), nn.ReLU(), nn.Dropout(p),
                                  nn.Linear(h, h // 2), nn.ReLU(), nn.Linear(h // 2, 1))

    def forward(self, x, s):
        _, (hT, _) = self.lstm(s)
        return self.head(torch.cat([hT[-1], x], dim=1)).squeeze(-1)


def predict(model, idx, use_seq):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(idx), 8192):
            b = idx[i:i + 8192]
            x = torch.from_numpy(X_all[b]).to(dev)
            s = torch.from_numpy(get_seq(b)).to(dev) if use_seq else None
            out.append(model(x, s).float().cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def train(kind, task, tr_idx, va_idx, y, h, lr, p, log_curve):
    use_seq = kind == "lstm"
    model = (LSTMNet if use_seq else MLP)(len(FEATS), h, p).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    if task == "cls":
        pw = (y[tr_idx] == 0).sum() / max(1, (y[tr_idx] == 1).sum())
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw ** 0.5, device=dev))
    else:
        loss_fn = nn.MSELoss()
    best, best_state, bad = -np.inf, None, 0
    for ep in range(EPOCHS):
        model.train(); perm = np.random.permutation(tr_idx); tot = 0.0
        for i in range(0, len(perm), BATCH):
            b = np.sort(perm[i:i + BATCH])
            x = torch.from_numpy(X_all[b]).to(dev)
            s = torch.from_numpy(get_seq(b)).to(dev) if use_seq else None
            t = torch.from_numpy(y[b].astype(np.float32)).to(dev)
            loss = loss_fn(model(x, s), t)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        pv = predict(model, va_idx, use_seq)
        score = (average_precision_score(y[va_idx], pv) if task == "cls"
                 else -np.sqrt(np.mean((y[va_idx] - pv) ** 2)))
        log_curve.append({"model": kind, "task": task, "hidden": h, "lr": lr, "dropout": p, "epoch": ep + 1,
                          "train_loss": tot / len(perm), "val_score": score})
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, best


tuning, curves = [], []
y_cls = df["flooded"].values.astype(np.float32)
y_reg = df[REG_TARGET].values.astype(np.float32)
_tp = (df["paid"] > 0) & (df["split"] == "train")
r_mu, r_sd = float(y_reg[_tp].mean()), float(y_reg[_tp].std() + 1e-6)
y_reg_std = (y_reg - r_mu) / r_sd            # neural nets learn better on a standardized target
tr_cls = train_sample(df)
va_all = np.where(df["split"] == "val")[0]
ev = np.where(df["split"].isin(["val", "test"]))[0]
pos = df["paid"] > 0
tr_reg = np.where(pos & (df["split"] == "train"))[0]
va_reg = np.where(pos & (df["split"] == "val"))[0]
ev_reg = np.where(pos & df["split"].isin(["val", "test"]))[0]

cls_rows, reg_rows = [], []
cls_preds = df.iloc[ev][["zcta", "month", "split", "helene", "state", "flooded"]].copy()
reg_preds = df.iloc[ev_reg][["zcta", "month", "split", "helene", REG_TARGET]].copy()

for kind in ["mlp", "lstm"]:
    for task in ["cls", "reg"]:
        tr_idx, va_idx, y = (tr_cls, va_all, y_cls) if task == "cls" else (tr_reg, va_reg, y_reg_std)
        best = (-np.inf, None, None)
        for h, lr, p in itertools.product(GRID["hidden"], GRID["lr"], GRID["dropout"]):
            t = time.time()
            model, score = train(kind, task, tr_idx, va_idx, y, h, lr, p, curves)
            tuning.append({"model": kind, "task": task, "hidden": h, "lr": lr, "dropout": p, "val_score": score})
            print(f"  {kind}/{task} hidden={h} lr={lr} dropout={p}: val={score:.4f} ({time.time() - t:.0f}s)")
            if score > best[0]:
                best = (score, model, {"hidden": h, "lr": lr, "dropout": p})
        _, model, params = best
        torch.save(model.state_dict(), MODELS / f"{task}_{kind}.pt")
        name = f"{kind}"
        if task == "cls":
            pr = 1 / (1 + np.exp(-predict(model, ev, kind == "lstm")))   # logits -> probability
            cls_preds[name] = pr
            v = (cls_preds["split"] == "val").values
            thr = best_threshold(cls_preds.loc[v, "flooded"], pr[v])
            for subset, m in {"val": v, "test": (cls_preds["split"] == "test").values,
                              "helene": cls_preds["helene"].values}.items():
                cls_rows.append({"model": name, "subset": subset, "threshold": thr, "best_params": str(params),
                                 **cls_metrics(cls_preds.loc[m, "flooded"], pr[m], thr)})
        else:
            pr = predict(model, ev_reg, kind == "lstm") * r_sd + r_mu     # back to log $
            reg_preds[name] = pr
            for subset in ["val", "test"]:
                m = (reg_preds["split"] == subset).values
                reg_rows.append({"model": name, "subset": subset, "best_params": str(params),
                                 **reg_metrics(reg_preds.loc[m, REG_TARGET], pr[m])})

pd.DataFrame(tuning).to_csv(RESULTS / "tuning_dnn.csv", index=False)
pd.DataFrame(curves).to_csv(RESULTS / "curves_dnn.csv", index=False)
pd.DataFrame(cls_rows).to_csv(RESULTS / "metrics_cls_dnn.csv", index=False)
pd.DataFrame(reg_rows).to_csv(RESULTS / "metrics_reg_dnn.csv", index=False)
cls_preds.to_parquet(RESULTS / "preds_cls_dnn.parquet", index=False)
reg_preds.to_parquet(RESULTS / "preds_reg_dnn.parquet", index=False)
print(pd.DataFrame(cls_rows)[["model", "subset", "roc_auc", "pr_auc", "f1", "recall_at_top10pct"]].round(3).to_string(index=False))
print(pd.DataFrame(reg_rows)[["model", "subset", "rmse_log", "r2_log"]].round(3).to_string(index=False))
