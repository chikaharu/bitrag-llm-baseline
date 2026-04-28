#!/usr/bin/env bash
# Helper: launch one LLM eval run in background with absolute paths.
# Usage: _launch_one.sh PROVIDER MODEL LABEL OUTFILE LOGFILE
set -e
PROVIDER="$1"
MODEL="$2"
LABEL="$3"
OUT="$4"
LOG="$5"
PY=/home/runner/workspace/.pythonlibs/bin/python3.11
BENCH=/tmp/bitrag-llm-baseline/results/bench_sub.jsonl
SCRIPT=/tmp/bitrag-llm-baseline/scripts/run_llm_eval.py
mkdir -p "$(dirname "$OUT")" "$(dirname "$LOG")"
exec "$PY" "$SCRIPT" --bench "$BENCH" --out "$OUT" \
  --provider "$PROVIDER" --model "$MODEL" --system-label "$LABEL"
