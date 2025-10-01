#!/usr/bin/env python3
import argparse
import json
import os
from typing import Tuple

import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.optim as optim

from model import TinyMLP, kd_loss, focal_loss


def load_splits(splits_npz: str, scaler_json: str, feature_order_json: str):
    data = np.load(splits_npz)
    with open(scaler_json) as f:
        scaler = json.load(f)
    with open(feature_order_json) as f:
        feature_order = json.load(f)
    return (
        data["X_train"],
        data["y_train"],
        data["X_val"],
        data["y_val"],
        data["X_test"],
        data["y_test"],
        scaler,
        feature_order,
    )


def train_teacher_xgb(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xval: np.ndarray,
    yval: np.ndarray,
    num_class: int = 3,
    seed: int = 42,
):
    """
    Stronger, class-weighted XGBoost teacher producing soft targets.
    """
    params = {
        "objective": "multi:softprob",
        "num_class": num_class,
        "eval_metric": "mlogloss",
        "max_depth": 8,
        "eta": 0.03,
        "subsample": 0.90,
        "colsample_bytree": 0.90,
        "min_child_weight": 2.0,
        "gamma": 0.0,
        "reg_lambda": 1.0,
        "tree_method": "hist",
        "seed": seed,
        "verbosity": 1,
    }

    # inverse-frequency sample weights
    counts = np.bincount(ytr, minlength=num_class).astype(np.float32)
    inv = counts.sum() / np.maximum(counts, 1.0)
    wtr = inv[ytr] / inv.mean()
    wval = inv[yval] / inv.mean()

    dtr = xgb.DMatrix(Xtr, label=ytr, weight=wtr)
    dval = xgb.DMatrix(Xval, label=yval, weight=wval)
    evals = [(dtr, "train"), (dval, "val")]

    bst = xgb.train(
        params,
        dtr,
        num_boost_round=1600,
        evals=evals,
        early_stopping_rounds=150,
    )

    Ptr = bst.predict(dtr)   # (Ntr, C) soft targets
    Pval = bst.predict(dval) # (Nval, C)
    return bst, Ptr, Pval


def class_weights(y: np.ndarray, num_class: int = 3) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_class).astype(np.float32)
    inv = counts.sum() / np.maximum(counts, 1.0)
    w = inv / inv.mean()
    return torch.tensor(w, dtype=torch.float32)


def train_student(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Ptr: np.ndarray,
    Xval: np.ndarray,
    yval: np.ndarray,
    Pval: np.ndarray,
    device: str = "cuda",
    seed: int = 42,
    lr: float = 3e-3,
    epochs: int = 120,
    T_kd: float = 2.5,
    lambda_kd: float = 0.5,
    label_smooth: float = 0.03,
    use_focal: bool = True,
    focal_gamma: float = 2.0,
):
    """
    Student = TinyMLP(D -> 128 -> 64 -> 3)
    Loss = 0.6*CE + lambda_kd*KD + 0.4*Focal  (if use_focal=True)
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    D = Xtr.shape[1]
    model = TinyMLP(D=D, H1=128, H2=64).to(device)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    cw = class_weights(ytr).to(device)         # CE class weights
    alpha = class_weights(ytr).to(device)      # focal alpha (same heuristic)
    ce = nn.CrossEntropyLoss(weight=cw, label_smoothing=label_smooth)

    Xtr_t = torch.from_numpy(Xtr).to(device)
    ytr_t = torch.from_numpy(ytr).to(device)
    Ptr_t = torch.from_numpy(Ptr).to(device)

    Xval_t = torch.from_numpy(Xval).to(device)
    yval_t = torch.from_numpy(yval).to(device)
    Pval_t = torch.from_numpy(Pval).to(device)

    best = {"auc": -1.0, "state": None}

    for ep in range(1, epochs + 1):
        model.train()
        logits = model(Xtr_t)

        loss_ce = ce(logits, ytr_t)
        loss_kd = kd_loss(logits, Ptr_t, T_kd)
        if use_focal:
            loss_f = focal_loss(logits, ytr_t, alpha=alpha, gamma=focal_gamma)
            loss = 0.6 * loss_ce + lambda_kd * loss_kd + 0.4 * loss_f
        else:
            loss = loss_ce + lambda_kd * loss_kd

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
            print(f"[{ep:03d}] loss={loss.item():.5f} valAUC={mean_auc:.4f} "
                  f"(per-class: {aucs[0]:.4f}, {aucs[1]:.4f}, {aucs[2]:.4f})")

    # Load best
    model.load_state_dict(best["state"])
    return model, best["auc"]


def temperature_scale(logits: np.ndarray, y: np.ndarray) -> float:
    """
    Fit a single scalar temperature T on validation logits by minimizing NLL.
    """
    import scipy.optimize as opt

    def nll(T: float) -> float:
        z = logits / T
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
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

    Xtr, ytr, Xval, yval, Xte, yte, scaler, feat_order = load_splits(
        args.splits, args.scaler, args.features
    )

    # 1) Train teacher
    print("[teacher] training XGBoost teacher...")
    teacher, Ptr, Pval = train_teacher_xgb(Xtr, ytr, Xval, yval)
    teacher_path = os.path.join(args.outdir, "teacher.json")
    teacher.save_model(teacher_path)
    print(f"[teacher] saved model -> {teacher_path}")

    # 2) Train student with KD (+ focal + CE)
    print("[student] training TinyMLP with KD + focal...")
    student, best_val_auc = train_student(
        Xtr,
        ytr,
        Ptr,
        Xval,
        yval,
        Pval,
        device=args.device,
        lr=3e-3,
        epochs=120,
        T_kd=2.5,
        lambda_kd=0.5,
        label_smooth=0.03,
        use_focal=True,
        focal_gamma=2.0,
    )
    ckpt = os.path.join(args.outdir, "student.pt")
    torch.save({"state_dict": student.state_dict(), "D": Xtr.shape[1], "H1": 128, "H2": 64}, ckpt)
    print(f"[student] saved checkpoint -> {ckpt}")
    print(f"[student] best val macro AUC: {best_val_auc:.4f}")

    # 3) Calibration on validation set
    print("[calibration] fitting temperature on validation logits...")
    student.eval()
    with torch.no_grad():
        z_val = student(torch.from_numpy(Xval).to(args.device)).cpu().numpy()
    T_cal = temperature_scale(z_val, yval)
    with open(os.path.join(args.outdir, "calibration.json"), "w") as f:
        json.dump({"T_cal": T_cal}, f, indent=2)
    print(f"[calibration] T_cal = {T_cal:.4f}")

    # 4) Save scaler and feature order alongside (for completeness)
    with open(os.path.join(args.outdir, "scaler.json"), "w") as f:
        json.dump(scaler, f, indent=2)
    with open(os.path.join(args.outdir, "feature_order.json"), "w") as f:
        json.dump(feat_order, f, indent=2)

    # 5) Quick smoke test on held-out test set
    student.eval()
    with torch.no_grad():
        z_te = student(torch.from_numpy(Xte).to(args.device)).cpu().numpy()
    p_te = np.exp(z_te / T_cal)
    p_te /= p_te.sum(axis=1, keepdims=True)

    for c in range(3):
        auc = roc_auc_score((yte == c).astype(int), p_te[:, c])
        print(f"[test] AUC class {c}: {auc:.4f}")

    print(f"[done] artifacts in {args.outdir}")


if __name__ == "__main__":
    main()
