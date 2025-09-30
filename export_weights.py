#!/usr/bin/env python3
import argparse, json, os, struct, hashlib
import numpy as np
import torch
from model import TinyMLP

def to_fp16(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float16).view(np.uint16)

def dump_bin_and_header(ckpt_path: str, scaler_json: str, cal_json: str, outdir: str):
    os.makedirs(outdir, exist_ok=True)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    D, H1, H2, C = ckpt["D"], ckpt.get("H1",64), ckpt.get("H2",32), 3
    state = ckpt["state_dict"]

    W1 = state["fc1.weight"].numpy()   # [H1, D]
    b1 = state["fc1.bias"].numpy()     # [H1]
    W2 = state["fc2.weight"].numpy()   # [H2, H1]
    b2 = state["fc2.bias"].numpy()     # [H2]
    W3 = state["fc3.weight"].numpy()   # [C, H2]
    b3 = state["fc3.bias"].numpy()     # [C]

    with open(scaler_json) as f: scaler = json.load(f)
    with open(cal_json) as f: T_cal = json.load(f)["T_cal"]

    # Row-major as exported by PyTorch (already [out, in])
    W1_u16 = to_fp16(W1)
    W2_u16 = to_fp16(W2)
    W3_u16 = to_fp16(W3)

    # Write a single binary blob for weights (FP16) + biases (FP32) + mu/inv_sigma (FP32) + T_cal
    bin_path = os.path.join(outdir, "weights_fp16.bin")
    with open(bin_path, "wb") as f:
        for arr in [W1_u16, W2_u16, W3_u16]:
            f.write(arr.tobytes(order="C"))
        for arr in [b1.astype(np.float32), b2.astype(np.float32), b3.astype(np.float32)]:
            f.write(arr.tobytes(order="C"))
        f.write(np.array(scaler["mean"], dtype=np.float32).tobytes(order="C"))
        f.write(np.array(scaler["inv_std"], dtype=np.float32).tobytes(order="C"))
        f.write(np.array([T_cal], dtype=np.float32).tobytes(order="C"))

    sha = hashlib.sha256(open(bin_path,"rb").read()).hexdigest()

    # Emit C++ header with externs (arrays are provided at link time or loaded from bin)
    hdr = f"""#pragma once
#include <cstdint>

namespace JetTagger {{
  constexpr int D  = {D};
  constexpr int H1 = {H1};
  constexpr int H2 = {H2};
  constexpr int C  = {C};

  // SHA256 of weights_fp16.bin
  static constexpr const char* SHA256 = "{sha}";

  // Layout in weights_fp16.bin:
  // W1(H1*D, fp16) | W2(H2*H1, fp16) | W3(C*H2, fp16) |
  // b1(H1, fp32) | b2(H2, fp32) | b3(C, fp32) |
  // mu(D, fp32) | inv_sigma(D, fp32) | T_cal(1, fp32)

  // If you prefer compile-time embedding, generate arrays instead
  // and place them into __constant__ memory from your CUDA code.
}}
"""
    with open(os.path.join(outdir, "weights.h"), "w") as f:
        f.write(hdr)

    print(f"Wrote {bin_path} and weights.h")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="student.pt")
    ap.add_argument("--scaler", required=True, help="scaler.json")
    ap.add_argument("--cal", required=True, help="calibration.json")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()
    dump_bin_and_header(args.ckpt, args.scaler, args.cal, args.outdir)

if __name__ == "__main__":
    main()
