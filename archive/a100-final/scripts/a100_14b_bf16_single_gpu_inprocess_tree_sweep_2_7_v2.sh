#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd -P)
RUNNER="$SCRIPT_DIR/a100_14b_bf16_single_gpu_grpc_tree_sweep_2_7_v2.sh"
if [[ ! -s $RUNNER ]]; then
    printf '找不到同目录的树深实验入口 %s\n' "$RUNNER" >&2
    exit 1
fi
exec bash "$RUNNER" --inprocess "$@"
