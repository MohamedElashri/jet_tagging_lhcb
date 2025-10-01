#!/usr/bin/env python3
import argparse, json, os
from dataclasses import dataclass
from typing import Tuple, List, Dict
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ALL_COLUMNS = [
    "PT","ETA","mc_flavour","drSvrJet","fdChi2","fdrMin","m","mCor","mCorErr",
    "nTrk","nTrkJet","pt","ptSvrJet","tau","ipChi2Sum"
]

# Features: exclude mc_flavour to avoid label leakage
FEATURES = [
    "PT","ETA","drSvrJet","fdChi2","fdrMin","m","mCor","mCorErr",
    "nTrk","nTrkJet","pt","ptSvrJet","tau","ipChi2Sum",
    "pt_ratio","sv_pt_frac","track_frac","log_fdChi2","log_ipChi2Sum","mcor_over_m"

]
LABEL_COL = "y"   # 0=b, 1=c, 2=l

@dataclass
class SplitData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val:   np.ndarray
    y_val:   np.ndarray
    X_test:  np.ndarray
    y_test:  np.ndarray
    feature_order: List[str]
    scaler: Dict[str, List[float]]  # {"mean": [...], "inv_std": [...]}

def _load_csv(path: str, expected_cols: List[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    return df[expected_cols].copy()

def _attach_label(df: pd.DataFrame, label: int) -> pd.DataFrame:
    df = df.copy()
    df[LABEL_COL] = label
    return df

def load_merged(bjet_csv: str, cjet_csv: str, ljet_csv: str) -> pd.DataFrame:
    b = _attach_label(_load_csv(bjet_csv, ALL_COLUMNS), 0)
    c = _attach_label(_load_csv(cjet_csv, ALL_COLUMNS), 1)
    l = _attach_label(_load_csv(ljet_csv, ALL_COLUMNS), 2)
    df = pd.concat([b, c, l], ignore_index=True)

    # --- engineered features ---
    eps = 1e-6
    df["pt_ratio"]      = df["pt"] / (df["ptSvrJet"] + eps)
    df["sv_pt_frac"]    = df["ptSvrJet"] / (df["pt"] + eps)
    df["track_frac"]    = df["nTrk"] / (df["nTrkJet"].clip(lower=1))
    df["log_fdChi2"]    = np.log1p(df["fdChi2"].clip(lower=0))
    df["log_ipChi2Sum"] = np.log1p(df["ipChi2Sum"].clip(lower=0))
    df["mcor_over_m"]   = df["mCor"] / (df["m"].abs() + eps)
    # ---------------------------

    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df


def build_splits(df: pd.DataFrame, test_size=0.15, val_size=0.15, seed=42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    X = df[FEATURES].values.astype(np.float32)
    y = df[LABEL_COL].values.astype(np.int64)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=(test_size+val_size), stratify=y, random_state=seed)
    rel_val = val_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=(1.0-rel_val), stratify=y_temp, random_state=seed)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

def fit_scaler(X_train: np.ndarray) -> Dict[str, List[float]]:
    mean = X_train.mean(axis=0)
    std  = X_train.std(axis=0)
    std[std < 1e-8] = 1.0
    inv_std = 1.0 / std
    return {"mean": mean.tolist(), "inv_std": inv_std.tolist()}

def apply_scaler(X: np.ndarray, scaler: Dict[str, List[float]]) -> np.ndarray:
    mean = np.array(scaler["mean"], dtype=np.float32)
    invs = np.array(scaler["inv_std"], dtype=np.float32)
    return (X - mean) * invs

def prepare(bjet_csv: str, cjet_csv: str, ljet_csv: str, seed=42) -> SplitData:
    df = load_merged(bjet_csv, cjet_csv, ljet_csv)
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = build_splits(df, seed=seed)
    scaler = fit_scaler(X_train)
    X_train = apply_scaler(X_train, scaler)
    X_val   = apply_scaler(X_val, scaler)
    X_test  = apply_scaler(X_test, scaler)
    return SplitData(X_train, y_train, X_val, y_val, X_test, y_test, FEATURES, scaler)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bjet", required=True)
    ap.add_argument("--cjet", required=True)
    ap.add_argument("--ljet", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    split = prepare(args.bjet, args.cjet, args.ljet, seed=42)
    np.savez_compressed(os.path.join(args.outdir, "splits.npz"),
                        X_train=split.X_train, y_train=split.y_train,
                        X_val=split.X_val, y_val=split.y_val,
                        X_test=split.X_test, y_test=split.y_test)
    with open(os.path.join(args.outdir, "feature_order.json"), "w") as f:
        json.dump(split.feature_order, f, indent=2)
    with open(os.path.join(args.outdir, "scaler.json"), "w") as f:
        json.dump(split.scaler, f, indent=2)
    print("Prepared splits and scaler.")

if __name__ == "__main__":
    main()
