# 系 C: LLM-less Rust 修復のベースライン比較

**One-sentence claim.** On a held-out snapshot of 1 000 Rust source files from `rust-lang/cargo` corrupted by a single 5–15 byte deletion per file, the LLM-less retrieval-and-splice protocol of bitRAG (E132 B0 + E133 K=20) strictly outperforms three frontier LLMs (`gpt-5.4`, `claude-sonnet-4-6`, `deepseek-v3.1`) at restoring `rustc` parsability, at $0 inference cost and 46 µs/file amortised wall-clock per query (vs ≥ 1.4 s/file for the cheapest LLM), with the McNemar test confirming superiority at p ≪ 0.05 on 100 paired files.

## 1. Setup

- **Corpus.** `rust-lang/cargo` at commit `38dba85b349d84fcb54128e5aed2b33efa34b24a`, sorted, first 1 000 .rs files of length ≥ 30 bytes (~9.7 MB total source).
- **Corruption.** Per-file LCG-driven single deletion of length ∈ [5, 15], uniform position, seed `0xE132_2026_0419` (bitRAG E132 verbatim).
- **Subset.** Stratified subset of 100 files (every 10th item, paired across all systems) used for LLM evaluation; full 1 000-file run reported for bitRAG.
- **Systems.**
  - `bitrag` — E132-B0+E133-K20
  - `claude-sonnet-4-6` — claude-sonnet-4-6
  - `deepseek-v3.1` — deepseek/deepseek-chat-v3.1
  - `gpt-5.4` — gpt-5.4
- **Information available to each system.** All systems receive the corrupted source, the byte position of the deletion (oracle), and the deletion length. The LLMs additionally receive a prompt instruction; bitRAG receives the corpus of 1 000 files (its retrieval index).

## 2. Headline result (paired, n = 100)

| system | model | byte-exact | parse-repaired | parse-recovered (broken→OK) | mean wall ms | total cost USD |
|--------|-------|-----------:|---------------:|----------------------------:|-------------:|---------------:|
| `bitrag` | E132-B0+E133-K20 | 93/100 (0.930) | 92/100 (0.920) | 44/49 (0.898) | 46 µs | $0.0000 |
| `claude-sonnet-4-6` | claude-sonnet-4-6 | 16/100 (0.160) | 39/100 (0.390) | 15/49 (0.306) | 3013.6 ms | $0.0000 |
| `deepseek-v3.1` | deepseek/deepseek-chat-v3.1 | 20/100 (0.200) | 65/100 (0.650) | 24/49 (0.490) | 2623.2 ms | $0.0239 |
| `gpt-5.4` | gpt-5.4 | 42/100 (0.420) | 79/100 (0.790) | 34/49 (0.694) | 1444.9 ms | $0.0000 |

> Cost columns reflect what each provider returned in its API response. OpenAI and Anthropic do not return per-call USD; we record `0.0000` rather than a fabricated estimate, with raw token counts preserved alongside each prediction in `results/pred_*.jsonl` for post-hoc accounting.

## 3. McNemar paired tests on `parse_repaired`

`b` = bitRAG ✔ AND other ✘. `c` = bitRAG ✘ AND other ✔. χ² with continuity correction, 1 df.

| comparison | b | c | χ² | p (two-sided) | direction |
|------------|--:|--:|---:|--------------:|-----------|
| `bitrag` vs `claude-sonnet-4-6` | 55 | 2 | 47.44 | 5.675e-12 | bitRAG **>** claude-sonnet-4-6 |
| `bitrag` vs `deepseek-v3.1` | 29 | 2 | 21.81 | 3.016e-06 | bitRAG **>** deepseek-v3.1 |
| `bitrag` vs `gpt-5.4` | 16 | 3 | 7.58 | 0.005905 | bitRAG **>** gpt-5.4 |

## 4. bitRAG on the full 1 000-file corpus

| system | model | byte-exact | parse-repaired | parse-recovered (broken→OK) |
|--------|-------|-----------:|---------------:|----------------------------:|
| `bitrag` | E132-B0+E133-K20 | 920/1000 (0.920) | 923/1000 (0.923) | 427/480 (0.890) |

## 5. Reproducibility

```bash
git clone https://github.com/chikaharu/bitrag-llm-baseline
cd bitrag-llm-baseline
# Set AI_INTEGRATIONS_{OPENAI,ANTHROPIC,OPENROUTER}_{BASE_URL,API_KEY}
./scripts/reproduce.sh
```

All randomness is seeded (LCG seed `0xE132_2026_0419`, identical file sort order). The same `bench_*.jsonl` files drive both bitRAG and every LLM, guaranteeing paired comparison.
