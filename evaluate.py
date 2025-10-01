#!/usr/bin/env python3
import argparse, json, os
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report
from model import TinyMLP

FEATURES = [
    "PT","ETA","drSvrJet","fdChi2","fdrMin","m","mCor","mCorErr",
    "nTrk","nTrkJet","pt","ptSvrJet","tau","ipChi2Sum"
]

def apply_scaler(X: np.ndarray, scaler: dict) -> np.ndarray:
    mean = np.array(scaler["mean"], dtype=np.float32)
    invs = np.array(scaler["inv_std"], dtype=np.float32)
    return (X - mean) * invs

def load_student(ckpt_path: str, device="cpu") -> TinyMLP:
    ckpt = torch.load(ckpt_path, map_location=device)
    model = TinyMLP(D=ckpt["D"], H1=ckpt.get("H1", 64), H2=ckpt.get("H2", 32))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model.to(device)

def eval_split(splits_npz: str, scaler_json: str, ckpt_path: str, cal_json: str, device="cpu"):
    data = np.load(splits_npz)
    Xte, yte = data["X_test"], data["y_test"]
    with open(scaler_json) as f: scaler = json.load(f)
    with open(cal_json) as f: Tcal = json.load(f)["T_cal"]

    model = load_student(ckpt_path, device=device)
    with torch.no_grad():
        z = model(torch.from_numpy(Xte).to(device)).cpu().numpy()
    p = np.exp(z / Tcal); p /= p.sum(axis=1, keepdims=True)

    # AUCs
    for c in range(3):
        auc = roc_auc_score((yte==c).astype(int), p[:, c])
        print(f"AUC (one-vs-rest) class {c}: {auc:.4f}")

    # Argmax predictions
    yhat = p.argmax(axis=1)
    print("Confusion matrix:\n", confusion_matrix(yte, yhat))
    print("Report:\n", classification_report(yte, yhat, digits=3))

def eval_competition(comp_csv: str, scaler_json: str, feature_order_json: str, ckpt_path: str, cal_json: str, out_csv: str, device="cpu"):
    df = pd.read_csv(comp_csv)
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"competitionData missing columns: {missing}")
    
    # Add engineered features
    eps = 1e-6
    df["pt_ratio"]      = df["pt"] / (df["ptSvrJet"] + eps)
    df["sv_pt_frac"]    = df["ptSvrJet"] / (df["pt"] + eps)
    df["track_frac"]    = df["nTrk"] / (df["nTrkJet"].clip(lower=1))
    df["log_fdChi2"]    = np.log1p(df["fdChi2"].clip(lower=0))
    df["log_ipChi2Sum"] = np.log1p(df["ipChi2Sum"].clip(lower=0))
    df["mcor_over_m"]   = df["mCor"] / (df["m"].abs() + eps)
    
    with open(scaler_json) as f: scaler = json.load(f)
    with open(feature_order_json) as f: feature_order = json.load(f)
    with open(cal_json) as f: Tcal = json.load(f)["T_cal"]

    X = df[feature_order].values.astype(np.float32)
    X = apply_scaler(X, scaler)

    model = load_student(ckpt_path, device=device)
    with torch.no_grad():
        z = model(torch.from_numpy(X).to(device)).cpu().numpy()
    p = np.exp(z / Tcal); p /= p.sum(axis=1, keepdims=True)

    out = pd.DataFrame({
        "p_b": p[:,0],
        "p_c": p[:,1],
        "p_l": p[:,2],
        "pred": p.argmax(axis=1)
    })
    out.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True)
    ap.add_argument("--scaler", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cal", required=True)
    ap.add_argument("--competition", required=False)
    ap.add_argument("--out-scores", required=False, default="scores.csv")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    eval_split(args.splits, args.scaler, args.ckpt, args.cal, device=args.device)

    if args.competition:
        eval_competition(args.competition, args.scaler, args.features, args.ckpt, args.cal, args.out_scores, device=args.device)

if __name__ == "__main__":
    main()
