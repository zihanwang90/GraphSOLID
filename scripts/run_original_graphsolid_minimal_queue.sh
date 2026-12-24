#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -n "${GRAPHSOLID_LD_LIBRARY_PATH:-}" ]]; then
  export LD_LIBRARY_PATH="${GRAPHSOLID_LD_LIBRARY_PATH}:${LD_LIBRARY_PATH:-}"
fi

PY="${GRAPHSOLID_PYTHON:-python}"
DEVICE="${GRAPHSOLID_DEVICE:-cuda:0}"
COMMON=(--device "$DEVICE" --wait_for_gpu --min_free_gpu_mb 9000 --gpu_poll_seconds 60)

"$PY" -u scripts/run_original_graphsolid_followups.py --suite table4 "${COMMON[@]}"
"$PY" -u scripts/run_original_graphsolid_followups.py --suite ablation "${COMMON[@]}"
"$PY" -u scripts/run_original_graphsolid_followups.py --suite t_sensitivity --dataset Cora "${COMMON[@]}"
"$PY" -u scripts/run_original_graphsolid_followups.py --suite t_sensitivity --dataset PubMed "${COMMON[@]}"