#!/usr/bin/env bash
set -euo pipefail

# ----------------------------------------------------------------------
# Jet Tagger Orchestrator
#
# Profiles:
#   ./run.sh prep          # build splits + scaler from ./data
#   ./run.sh train         # train XGBoost teacher + MLP student + calibrate
#   ./run.sh eval          # evaluate on test split and optional competitionData.csv
#   ./run.sh export        # export CUDA-ready weights (bin + header)
#   ./run.sh all           # prep -> train -> eval -> export
#
# Flags (override defaults without env vars):
#   -d, --datadir DIR        Path to CSVs (default: ./data)
#   -o, --outdir DIR         Artifacts directory (default: ./artifacts)
#   -c, --competition FILE   competitionData.csv path (default: ./data/competitionData.csv)
#   -D, --device DEV         cpu | cuda (default: cpu)
#   -h, --help               Show this help
#
# Environment variables (alternative to flags):
#   DATADIR, OUTDIR, COMPETITION, DEVICE
#
# Examples:
#   ./run.sh all
#   ./run.sh train -D cuda
#   ./run.sh eval --datadir ./data --outdir ./artifacts --competition ./data/competitionData.csv
#   DEVICE=cuda OUTDIR=./artifacts_prod ./run.sh all
# ----------------------------------------------------------------------

print_help() {
  sed -n '1,100p' "$0" | sed -n '1,75p' | sed 's/^# \{0,1\}//'
  cat <<'USAGE'

Usage:
  run.sh [profile] [flags]

Profiles:
  prep     Build splits and scaler from CSVs.
  train    Train teacher (XGBoost) + student (TinyMLP) and calibrate.
  eval     Evaluate on test split; if competitionData.csv exists or is given, score it.
  export   Export CUDA-ready weights (weights_fp16.bin + weights.h).
  all      Run prep -> train -> eval -> export.

Flags:
  -d, --datadir DIR        CSV directory (default: ./data)
  -o, --outdir DIR         Output artifacts directory (default: ./artifacts)
  -c, --competition FILE   competitionData.csv path (default: ./data/competitionData.csv)
  -D, --device DEV         cpu | cuda (default: cpu)
  -h, --help               Show this help and exit

Files expected under --datadir:
  bjet_train.csv
  cjet_train.csv
  ljet_train.csv
  (optional) competitionData.csv

Artifacts written under --outdir:
  splits.npz, scaler.json, feature_order.json,
  student.pt, calibration.json,
  weights_header/{weights_fp16.bin, weights.h},
  scores_competition.csv (if competition provided)

USAGE
}

# Defaults (overridable by env or flags)
DEVICE="${DEVICE:-cpu}"
OUTDIR="${OUTDIR:-./artifacts}"
DATADIR="${DATADIR:-./data}"
COMPETITION="${COMPETITION:-${DATADIR}/competitionData.csv}"

# Parse flags
PROFILE="${1:-all}"
shift || true
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) print_help; exit 0 ;;
    -D|--device) DEVICE="${2:-}"; shift 2 ;;
    -d|--datadir) DATADIR="${2:-}"; shift 2 ;;
    -o|--outdir) OUTDIR="${2:-}"; shift 2 ;;
    -c|--competition) COMPETITION="${2:-}"; shift 2 ;;
    --) shift; break ;;
    -*)
      echo "Unknown flag: $1" >&2
      echo "Use --help for usage." >&2
      exit 2
      ;;
    *) # stray arg → treat as profile then break
      PROFILE="$1"; shift ;;
  esac
done

# Derived paths
BJET="${DATADIR}/bjet_train.csv"
CJET="${DATADIR}/cjet_train.csv"
LJET="${DATADIR}/ljet_train.csv"
SPLITS="${OUTDIR}/splits.npz"
SCALER="${OUTDIR}/scaler.json"
FEATURES="${OUTDIR}/feature_order.json"
CKPT="${OUTDIR}/student.pt"
CALIB="${OUTDIR}/calibration.json"
WEIGHTS_DIR="${OUTDIR}/weights_header"
SCORES="${OUTDIR}/scores_competition.csv"

ensure_data() {
  local missing=()
  [[ -f "$BJET" ]] || missing+=("$BJET")
  [[ -f "$CJET" ]] || missing+=("$CJET")
  [[ -f "$LJET" ]] || missing+=("$LJET")
  if ((${#missing[@]})); then
    echo "Missing required CSVs:" >&2
    printf '  %s\n' "${missing[@]}" >&2
    exit 1
  fi
}

prep() {
  ensure_data
  mkdir -p "$OUTDIR"
  echo "[prep] Building splits and scaler -> $OUTDIR"
  python data.py \
    --bjet "$BJET" \
    --cjet "$CJET" \
    --ljet "$LJET" \
    --outdir "$OUTDIR"
}

train() {
  [[ -f "$SPLITS" && -f "$SCALER" && -f "$FEATURES" ]] || prep
  mkdir -p "$OUTDIR"
  echo "[train] Training teacher+student -> $OUTDIR (device=$DEVICE)"
  python train.py \
    --splits "$SPLITS" \
    --scaler "$SCALER" \
    --features "$FEATURES" \
    --outdir "$OUTDIR" \
    --device "$DEVICE"
}

eval_run() {
  [[ -f "$CKPT" && -f "$CALIB" && -f "$SCALER" && -f "$FEATURES" && -f "$SPLITS" ]] || train
  echo "[eval] Evaluating on test split"
  python evaluate.py \
    --splits "$SPLITS" \
    --scaler "$SCALER" \
    --features "$FEATURES" \
    --ckpt "$CKPT" \
    --cal "$CALIB" \
    --device "$DEVICE"

  if [[ -f "$COMPETITION" ]]; then
    echo "[eval] Scoring competitionData.csv -> $SCORES"
    python evaluate.py \
      --splits "$SPLITS" \
      --scaler "$SCALER" \
      --features "$FEATURES" \
      --ckpt "$CKPT" \
      --cal "$CALIB" \
      --competition "$COMPETITION" \
      --out-scores "$SCORES" \
      --device "$DEVICE"
  else
    echo "[eval] Skipping competitionData.csv (not found at $COMPETITION)"
  fi
}

export_weights() {
  [[ -f "$CKPT" && -f "$CALIB" && -f "$SCALER" ]] || train
  mkdir -p "$WEIGHTS_DIR"
  echo "[export] Writing CUDA-ready weights -> $WEIGHTS_DIR"
  python export_weights.py \
    --ckpt "$CKPT" \
    --scaler "$SCALER" \
    --cal "$CALIB" \
    --outdir "$WEIGHTS_DIR"
}

case "$PROFILE" in
  -h|--help) print_help ;;
  prep)      prep ;;
  train)     train ;;
  eval)      eval_run ;;
  export)    export_weights ;;
  all)       prep; train; eval_run; export_weights ;;
  *)
    echo "Unknown profile: $PROFILE" >&2
    echo "Use --help for usage." >&2
    exit 2
    ;;
esac
echo "[done]"