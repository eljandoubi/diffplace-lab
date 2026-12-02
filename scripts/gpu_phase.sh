#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$ROOT/src:${PYTHONPATH:-}"

make CXX=g++

if [ ! -f "$ROOT/results/sa_tuning.json" ]; then
    echo "results/sa_tuning.json is required for the tracked SA parameters" >&2
    exit 1
fi

RUN_DIR="$ROOT/results/linux_gpu"
SA_PARAMS="$ROOT/results/sa_tuning.json"

python3 "$ROOT/scripts/run_studies.py" --only s2 --s2-iters 80 \
    --s2-sizes 50,100,200,400,800,1600,3200,6400 --results-dir "$RUN_DIR"
python3 "$ROOT/scripts/run_studies.py" --only s1 \
    --s1-sizes 50,100,200,400,800,1600,3200 --results-dir "$RUN_DIR" \
    --sa-params "$SA_PARAMS"
