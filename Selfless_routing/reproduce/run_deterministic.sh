#!/usr/bin/env bash
# Reproducible launcher for the evaluation harness.
#
# Two sources of run-to-run non-determinism were identified during the revision
# and are pinned here so every number is bitwise reproducible:
#   PYTHONHASHSEED=0        - fixes Python set-iteration order over vehicle ids,
#                             which sets the route-commit order (and therefore the
#                             reservation field) in the MAPPO controller.
#   CUDA_VISIBLE_DEVICES=   - forces CPU inference; CUDA reductions are not
#                             bitwise deterministic and can flip an argmax.
# SUMO's own RNG is fixed per run via --seed in the harness (--reps enumerates
# the SUMO seeds averaged over per scenario).
#
# Usage:  Selfless_routing/reproduce/run_deterministic.sh <script.py> [args...]
#   e.g.  run_deterministic.sh attribution_eval.py --workers 10
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
SCRIPT="$1"; shift
export PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
exec "$REPO/.venv/bin/python" "$HERE/$SCRIPT" "$@"
