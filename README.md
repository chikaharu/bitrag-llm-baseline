# bitRAG LLM-baseline comparison

> **系 C / MAIN-B**: an LLM-less corollary of the bitRAG E132/E133 protocol
> compared head-to-head against three frontier LLMs at the **single-byte-deletion
> Rust source repair** task introduced in bitRAG E132/E133.
>
> See [`paper_section.md`](paper_section.md) for the paper-ready result table.

## Result in one row

| system | byte-exact | rustc-parse repaired | parse-recovered (broken→OK) | mean wall / file | cost / 100 files |
|---|---:|---:|---:|---:|---:|
| **bitrag (E132 B0 + E133 K=20)** | **0.930** | **0.920** | **0.898** | **46 µs** | **$0.0000** |
| gpt-5.4 | 0.420 | 0.790 | 0.694 | 1.4 s | $0 (token-only) |
| deepseek/deepseek-chat-v3.1 | 0.200 | 0.650 | 0.490 | 2.6 s | $0.0239 |
| claude-sonnet-4-6 | 0.160 | 0.390 | 0.306 | 3.0 s | $0 (token-only) |

McNemar paired χ² (n = 100, vs. bitRAG, parse-repaired):

| comparison | b (bitRAG ✔, other ✘) | c (other ✔, bitRAG ✘) | p (two-sided) |
|---|---:|---:|---:|
| bitrag vs gpt-5.4 | 16 | 3 | 5.9e-3 |
| bitrag vs deepseek-v3.1 | 29 | 2 | 3.0e-6 |
| bitrag vs claude-sonnet-4-6 | 55 | 2 | 5.7e-12 |

bitRAG strictly dominates every LLM on every metric at p ≪ 0.05, at zero
inference cost and four-to-five orders of magnitude faster wall-clock.

## What is this?

[bitRAG](https://github.com/chikaharu/bitRAG) is a 256-bit-fingerprint
retrieval-and-splice protocol. Experiments E132 / E133 evaluated it on a
benchmark where each file in a 1000-file Rust corpus has a single
5–15-byte stretch deleted; the system must locate the right "neighbour"
file (E132 top-1) and splice the missing bytes back (E133, K=20 context
window). The reported numbers were **top-1 = 0.696, parse-recovery = 0.916**.

This repository:

1. **Re-implements E132/E133 verbatim** in Rust (`src/lib.rs`,
   `src/bin/{prepare_bench,run_bitrag,score}.rs`) so the published numbers
   are reproducible from a single `cargo build --release` step.
2. Runs three frontier LLMs (GPT-5.4, Claude Sonnet 4.6, DeepSeek
   Chat-v3.1) on the **same paired benchmark**, asking each to fill the
   gap given the corrupted source, the deletion position, and the
   deletion length.
3. **Pairs the per-file outcomes** and runs **McNemar χ²** to test whether
   any LLM beats bitRAG on byte-exact, rustc-parse, or parse-recovery.
4. Emits a paper-ready Markdown section ([`paper_section.md`](paper_section.md))
   for direct inclusion in MAIN-B 系 C.

## Reproducing

```bash
git clone https://github.com/chikaharu/bitrag-llm-baseline
cd bitrag-llm-baseline
cp .env.example .env   # then fill in API keys
./scripts/reproduce.sh
```

`reproduce.sh` (1) snapshots `rust-lang/cargo` at the pinned commit, (2)
builds the Rust binaries, (3) runs `prepare-bench` and `run-bitrag` on
both the full 1000-file corpus and a stratified 100-file subset, (4)
calls each LLM on the subset, (5) scores everything together, (6) runs
the McNemar tests, and (7) regenerates `paper_section.md`.

The total wall-clock for the LLM phase is dominated by Claude (~6 min for
100 calls); bitRAG itself takes < 0.5 s for the full 1000-file corpus.

## Layout

```
bitrag-llm-baseline/
├── Cargo.toml                          # Rust crate (3 binaries)
├── src/
│   ├── lib.rs                          # bitRAG E132/E133 verbatim port
│   └── bin/
│       ├── prepare_bench.rs            # corpus → bench.jsonl (deterministic LCG)
│       ├── run_bitrag.rs               # E132 top-1 + E133 K=20 → predictions
│       └── score.rs                    # bench + predictions → outcomes + table
├── scripts/
│   ├── run_llm_eval.py                 # OpenAI / Anthropic / OpenRouter caller
│   ├── mcnemar.py                      # paired χ² + per-system Markdown table
│   ├── build_paper_section.py          # paper_section.md generator
│   └── reproduce.sh                    # full pipeline driver
├── results/                            # produced by reproduce.sh
│   ├── bench_full.jsonl                # 1000-file deterministic benchmark
│   ├── bench_sub.jsonl                 # 100-file stratified subset
│   ├── pred_*.jsonl                    # per-system predictions
│   ├── outcomes_all.jsonl              # paired per-file outcomes
│   └── mcnemar_*.md                    # paired test tables
├── paper_section.md                    # MAIN-B 系 C draft (auto-generated)
├── .env.example                        # provider env-var template
├── README.md
└── LICENSE                             # Apache-2.0
```

## Method

### Corpus and corruption

We snapshot `rust-lang/cargo` at commit
`38dba85b349d84fcb54128e5aed2b33efa34b24a`, walk every `.rs` file
(skipping `.git/` and `target/`), sort the resulting paths
lexicographically, and keep the first 1 000 files of length ≥ 30 bytes
(matching the bitRAG E132 filter). For each file we apply one
LCG-driven deletion of length `len ∈ [5, 15]` at a uniform position
`pos ∈ [1, file_len − len − 1]`, with seed `0xE132_2026_0419` (the same
constant used in the bitRAG E132 source). The protocol is bit-for-bit
deterministic: rerun on the same corpus produces identical predictions.

### bitRAG (`src/bin/run_bitrag.rs`)

1. **Tokenize** every original and corrupted file using the bitRAG
   length-aware NHM tokenizer.
2. **Fingerprint** each token stream into a 256-bit Bloom filter
   (`bloom_of(tokens_window(_, n=1))`) — bitRAG's "B0" baseline.
3. **Top-1 retrieval**: for every corrupted query `q`, score
   `score256(q, c)` against every original `c` and keep the maximum.
4. **K=20 splice**: from the chosen candidate, search for an exact
   match of the K characters left and right of the corruption site;
   the bytes between those matches are spliced back in.

### LLM evaluation (`scripts/run_llm_eval.py`)

For each item we send a single user-turn prompt: the corrupted source
(truncated to ±3 000 bytes around the deletion), the deletion length,
and the marker `<GAP>` at the exact deletion position. We ask the model
to **return only the missing bytes**, then truncate its reply to
`deleted_len` bytes and treat the result as the spliced string.

OpenAI and Anthropic responses do not include USD cost; we record
`cost_usd = 0.0000` for those rather than fabricate a number, while
preserving raw token counts in `usage` for post-hoc accounting.
OpenRouter returns per-call cost in USD via `usage.cost`, which we use
directly.

### Scoring (`src/bin/score.rs`)

For each (system, file) we record `byte_exact` (predicted bytes equal
deleted bytes), `parse_repaired` (the spliced source parses with
`syn::parse_file`), and `parse_recovered` (the corruption broke parse
**and** the splice restored it). The same `syn` version is used for
all systems, eliminating a parser-version confound.

### McNemar (`scripts/mcnemar.py`)

For every metric and every (bitRAG, LLM) pair we form the 2×2
contingency table on paired outcomes and report continuity-corrected
χ² with two-sided p-value `erfc(√(χ²/2))`.

## License

Apache-2.0. The bitRAG primitives in `src/lib.rs` are a clean-room port
of the algorithm published in
[chikaharu/bitRAG](https://github.com/chikaharu/bitRAG)
(MIT-licensed) — see in-source attribution.
