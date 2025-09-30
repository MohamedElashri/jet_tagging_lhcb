#!/usr/bin/env python3
import argparse, json, os
import numpy as np
import pandas as pd
from typing import Tuple
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import torch
import torch.nn as nn
import torch.optim as optim
from model import TinyMLP, kd_loss

def load_splits(splits_npz: str, scaler_json: str, feature_order_json: str):
    data = np.load(splits_npz)
    with open(scaler_json) as f: scaler = json.load(f)
    with open(feature_order_json) as f: feature_order = json.load(f)
    return (data["X_train"], data["y_train"],
            data["X_val"], data["y_val"],
            data["X_test"], data["y_test"],
            scaler, feature_order)

def train_teacher_xgb(Xtr, ytr, Xval, yval, num_class=3, seed=42):
    params = {
        "objective": "multi:softprob",
        "num_class": num_class,
        "eval_metric": "mlogloss",
        "max_depth": 7,
        "eta": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "tree_method": "hist",
        "seed": seed,
        "verbosity": 1,
    }
    dtr = xgb.DMatrix(Xtr, label=ytr)
    dval = xgb.DMatrix(Xval, label=yval)
    evals = [(dtr, "train"), (dval, "val")]
    bst = xgb.train(params, dtr, num_boost_round=1200, evals=evals, early_stopping_rounds=100)
    # Soft targets on train and val
    Ptr = bst.predict(dtr)  # (Ntr, num_class)
    Pval = bst.predict(dval)
    return bst, Ptr, Pval

def class_weights(y, num_class=3):
    counts = np.bincount(y, minlength=num_class).astype(np.float32)
    inv = counts.sum() / np.maximum(counts, 1.0)
    w = inv / inv.mean()
    return torch.tensor(w, dtype=torch.float32)

def train_student(Xtr, ytr, Ptr, Xval, yval, Pval, device="cuda", seed=42,
                  lr=3e-3, epochs=100, T_kd=3.0, lambda_kd=1.0, label_smooth=0.05):
    torch.manual_seed(seed)
    D = Xtr.shape[1]
    model = TinyMLP(D=D).to(device)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    cw = class_weights(ytr).to(device)
    ce = nn.CrossEntropyLoss(weight=cw, label_smoothing=label_smooth)

    Xtr_t = torch.from_numpy(Xtr).to(device)
    ytr_t = torch.from_numpy(ytr).to(device)
    Ptr_t = torch.from_numpy(Ptr).to(device)
    Xval_t = torch.from_numpy(Xval).to(device)
    yval_t = torch.from_numpy(yval).to(device)
    Pval_t = torch.from_numpy(Pval).to(device)

    best = {"auc": -1.0, "state": None}

    for ep in range(1, epochs+1):
        model.train()
        logits = model(Xtr_t)
        loss = ce(logits, ytr_t) + lambda_kd * kd_loss(logits, Ptr_t, T_kd)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        # Validation
        model.eval()
        with torch.no_grad():
            z = model(Xval_t)
            probs = torch.softmax(z, dim=1).cpu().numpy()
        # One-vs-rest macro AUC
        aucs = []
        for c in range(3):
            y_true = (yval == c).astype(np.int32)
            aucs.append(roc_auc_score(y_true, probs[:, c]))
        mean_auc = float(np.mean(aucs))

        if mean_auc > best["auc"]:
            best["auc"] = mean_auc
            best["state"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        if ep % 10 == 0:
            print(f"[{ep:03d}] loss={loss.item():.4f} valAUC={mean_auc:.4f}")
    # Load best
    model.load_state_dict(best["state"])
    return model, best["auc"]

def temperature_scale(logits: np.ndarray, y: np.ndarray) -> float:
    # Fit a single scalar T on validation by minimizing NLL
    import scipy.optimize as opt
    def nll(T):
        z = logits / T
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
        return -np.mean(np.log(p[np.arange(len(y)), y] + 1e-12))
    res = opt.minimize_scalar(nll, bounds=(0.5, 5.0), method="bounded")
    return float(res.x)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True, help="path to splits.npz from data.py")
    ap.add_argument("--scaler", required=True, help="path to scaler.json")
    ap.add_argument("--features", required=True, help="path to feature_order.json")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    Xtr, ytr, Xval, yval, Xte, yte, scaler, feat_order = load_splits(args.splits, args.scaler, args.features)

    # 1) Teacher
    teacher, Ptr, Pval = train_teacher_xgb(Xtr, ytr, Xval, yval)
    teacher_path = os.path.join(args.outdir, "teacher.json")
    teacher.save_model(teacher_path)

    # 2) Student with KD
    student, best_val_auc = train_student(Xtr, ytr, Ptr, Xval, yval, Pval, device=args.device)
    ckpt = os.path.join(args.outdir, "student.pt")
    torch.save({"state_dict": student.state_dict(), "D": Xtr.shape[1], "H1": 64, "H2": 32}, ckpt)

    # 3) Calibration
    student.eval()
    with torch.no_grad():
        z_val = student(torch.from_numpy(Xval).to(args.device)).cpu().numpy()
    T_cal = temperature_scale(z_val, yval)
    with open(os.path.join(args.outdir, "calibration.json"), "w") as f:
        json.dump({"T_cal": T_cal}, f, indent=2)

    # 4) Save scaler and features alongside
    with open(os.path.join(args.outdir, "scaler.json"), "w") as f:
        json.dump(scaler, f, indent=2)
    with open(os.path.join(args.outdir, "feature_order.json"), "w") as f:
        json.dump(feat_order, f, indent=2)

    # 5) Quick test AUC on held-out test
    with torch.no_grad():
        z_te = student(torch.from_numpy(Xte).to(args.device)).cpu().numpy()
    from sklearn.metrics import roc_auc_score
    p_te = np.exp(z_te / T_cal); p_te = p_te / p_te.sum(axis=1, keepdims=True)
    for c in range(3):
        auc = roc_auc_score((yte==c).astype(int), p_te[:, c])
        print(f"Test AUC class {c}: {auc:.4f}")
    print(f"Saved to {args.outdir}")

if __name__ == "__main__":
    main()
