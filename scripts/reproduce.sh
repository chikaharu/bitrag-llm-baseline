#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# reproduce.sh — end-to-end reproduction of the bitRAG vs LLM baseline.
#
# Requirements:
#   - rustc / cargo (1.88+)
#   - python 3.11
#   - git
#   - Replit AI Integrations env vars (or compatible OpenAI / Anthropic /
#     OpenRouter base URLs and keys), see .env.example.
#
# Output: results/ contains
#   - bench_full.jsonl, bench_sub.jsonl   (corpus + corruption)
#   - pred_bitrag_*.jsonl                 (E132+E133 predictions)
#   - pred_{gpt,claude,deepseek}.jsonl    (LLM predictions)
#   - outcomes_*.jsonl                    (per-file scored outcomes)
#   - mcnemar_*.md                        (paired statistical tests)
#   - paper_section.md                    (results table for MAIN-B 系 C)
set -euo pipefail
cd "$(dirname "$0")/.."

CORPUS_ROOT="${CORPUS_ROOT:-/tmp/cargo-corpus}"
CORPUS_COMMIT="${CORPUS_COMMIT:-38dba85b349d84fcb54128e5aed2b33efa34b24a}"
PY="${PY:-python3.11}"
NSAMPLE="${NSAMPLE:-100}"

mkdir -p results results/logs

# 1. Corpus snapshot ----------------------------------------------------------
if [[ ! -d "$CORPUS_ROOT/.git" ]]; then
  echo "[reproduce] cloning rust-lang/cargo into $CORPUS_ROOT"
  git clone --no-tags https://github.com/rust-lang/cargo.git "$CORPUS_ROOT"
fi
( cd "$CORPUS_ROOT" && git checkout -q "$CORPUS_COMMIT" )

# 2. Build the Rust binaries --------------------------------------------------
cargo build --release

# 3. Prepare bench (full = first 1000 .rs files ≥ 30 bytes) ------------------
./target/release/prepare-bench --corpus-root "$CORPUS_ROOT" \
  --out results/bench_full.jsonl --limit 1000

# 4. Stratified subset: every 10th item -> 100 items
awk 'NR % 10 == 1' results/bench_full.jsonl > results/bench_sub.jsonl

# 5. Run bitRAG E132+E133 on both ---------------------------------------------
./target/release/run-bitrag --bench results/bench_full.jsonl \
  --out results/pred_bitrag_full.jsonl --k 20
./target/release/run-bitrag --bench results/bench_sub.jsonl \
  --out results/pred_bitrag_sub.jsonl --k 20

# 6. Run LLMs on the subset ---------------------------------------------------
if [[ -z "${SKIP_LLM:-}" ]]; then
  $PY scripts/run_llm_eval.py --bench results/bench_sub.jsonl \
    --out results/pred_gpt.jsonl --provider openai \
    --model "${GPT_MODEL:-gpt-5.4}" --system-label gpt-5.4
  $PY scripts/run_llm_eval.py --bench results/bench_sub.jsonl \
    --out results/pred_claude.jsonl --provider anthropic \
    --model "${CLAUDE_MODEL:-claude-sonnet-4-6}" --system-label claude-sonnet-4-6
  $PY scripts/run_llm_eval.py --bench results/bench_sub.jsonl \
    --out results/pred_deepseek.jsonl --provider openrouter \
    --model "${DEEPSEEK_MODEL:-deepseek/deepseek-chat-v3.1}" \
    --system-label deepseek-v3.1
fi

# 7. Score everything together (paired outcomes) -----------------------------
./target/release/score \
  --bench results/bench_sub.jsonl \
  --pred bitrag=results/pred_bitrag_sub.jsonl \
  --pred gpt-5.4=results/pred_gpt.jsonl \
  --pred claude-sonnet-4-6=results/pred_claude.jsonl \
  --pred deepseek-v3.1=results/pred_deepseek.jsonl \
  --out results/outcomes_all.jsonl | tee results/score_summary.txt

# 8. McNemar tests ------------------------------------------------------------
$PY scripts/mcnemar.py --outcomes results/outcomes_all.jsonl \
  --reference bitrag --metric parse_repaired \
  --out results/mcnemar_parse_repaired.md
$PY scripts/mcnemar.py --outcomes results/outcomes_all.jsonl \
  --reference bitrag --metric byte_exact \
  --out results/mcnemar_byte_exact.md
$PY scripts/mcnemar.py --outcomes results/outcomes_all.jsonl \
  --reference bitrag --metric parse_recovered \
  --out results/mcnemar_parse_recovered.md

# 9. Build the paper-ready section --------------------------------------------
$PY scripts/build_paper_section.py \
  --outcomes results/outcomes_all.jsonl \
  --bitrag-full results/outcomes_bitrag_full.jsonl \
  --out paper_section.md

echo "[reproduce] DONE — see paper_section.md and results/*.md"
