// SPDX-License-Identifier: Apache-2.0
//
// run-bitrag
//
// Re-runs the bitRAG E132 (B0 retrieval) + E133 (K=20 context-window
// repair) protocol on a `prepare-bench` JSONL and dumps per-file outcomes
// in the prediction format consumed by `score`.
//
// Usage:
//   run-bitrag --bench <BENCH.jsonl> --out <PRED.jsonl> [--k 20]

use bitrag_llm_baseline::*;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Serialize, Deserialize)]
pub struct PredItem {
    pub id: usize,
    pub system: String,
    pub model: String,
    /// Inserted-string base64. Empty string ⇒ no repair attempted.
    pub inserted_b64: String,
    /// Wall-clock milliseconds for this single prediction.
    pub wall_ms: f64,
    /// Inference cost in USD (0 for bitRAG; LLM cost from API for LLMs).
    pub cost_usd: f64,
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut bench: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut k = 20usize;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--bench" => bench = args.next().map(PathBuf::from),
            "--out" => out = args.next().map(PathBuf::from),
            "--k" => k = args.next().and_then(|s| s.parse().ok()).unwrap_or(20),
            _ => {
                eprintln!("unknown flag: {}", a);
                std::process::exit(2);
            }
        }
    }
    let bench_path = bench.expect("--bench required");
    let out_path = out.expect("--out required");

    // Load bench
    let f = std::fs::File::open(&bench_path).expect("bench");
    let rdr = std::io::BufReader::new(f);
    let mut items: Vec<BenchItem> = Vec::new();
    for line in rdr.lines() {
        let l = line.expect("line");
        if l.trim().is_empty() {
            continue;
        }
        items.push(serde_json::from_str(&l).expect("parse"));
    }
    let n = items.len();
    eprintln!("[run-bitrag] loaded {} items", n);

    // Decode all originals + corrupted
    let originals: Vec<Vec<u8>> = items.iter().map(|it| b64_decode(&it.original_b64)).collect();
    let corrupted: Vec<Vec<u8>> = items
        .iter()
        .map(|it| b64_decode(&it.corrupted_b64))
        .collect();

    // ---------- B0 retrieval ----------
    let t_fp = Instant::now();
    let orig_toks: Vec<Vec<Tok>> = originals.iter().map(|b| tokenize(b)).collect();
    let corr_toks: Vec<Vec<Tok>> = corrupted.iter().map(|b| tokenize(b)).collect();
    let orig_fps: Vec<[u64; 4]> = orig_toks
        .iter()
        .map(|t| bloom_of(&tokens_window(t, 1)))
        .collect();
    let corr_fps: Vec<[u64; 4]> = corr_toks
        .iter()
        .map(|t| bloom_of(&tokens_window(t, 1)))
        .collect();
    let fp_ms = t_fp.elapsed().as_secs_f64() * 1000.0;
    eprintln!("[run-bitrag] fingerprint phase: {:.0} ms", fp_ms);

    // top-1 (E133 tie-break: prefer self when scores tie — only matters when corruption is empty)
    let t_sr = Instant::now();
    let top1: Vec<usize> = corr_fps
        .iter()
        .enumerate()
        .map(|(qi, qfp)| {
            let mut best = (0u32, 0usize);
            for (ci, cfp) in orig_fps.iter().enumerate() {
                let s = score256(qfp, cfp);
                if s > best.0 || (s == best.0 && ci == qi) {
                    best = (s, ci);
                }
            }
            best.1
        })
        .collect();
    let sr_ms = t_sr.elapsed().as_secs_f64() * 1000.0;
    let top1_correct = (0..n).filter(|&i| top1[i] == i).count();
    eprintln!(
        "[run-bitrag] retrieval: {:.0} ms — top-1 correct = {} / {} = {:.3}",
        sr_ms,
        top1_correct,
        n,
        top1_correct as f64 / n as f64
    );

    // ---------- E133 K=20 repair ----------
    let t_rep_total = Instant::now();
    let mut f = std::fs::File::create(&out_path).expect("open out");
    let mut attempted = 0usize;
    let mut byte_exact = 0usize;
    for (i, it) in items.iter().enumerate() {
        let cand_idx = top1[i];
        let cand = &originals[cand_idx];
        let corr = &corrupted[i];
        let pos = it.pos;
        let t_one = Instant::now();
        let inserted: Vec<u8> = repair_file(corr, pos, cand, k)
            .map(|repaired| {
                if repaired.len() >= corr.len() {
                    repaired[pos..pos + (repaired.len() - corr.len())].to_vec()
                } else {
                    Vec::new()
                }
            })
            .unwrap_or_default();
        let wall_ms = t_one.elapsed().as_secs_f64() * 1000.0;
        if !inserted.is_empty() {
            attempted += 1;
            if inserted == b64_decode(&it.deleted_b64) {
                byte_exact += 1;
            }
        }
        let pred = PredItem {
            id: it.id,
            system: "bitrag".to_string(),
            model: format!("E132-B0+E133-K{}", k),
            inserted_b64: b64_encode(&inserted),
            wall_ms,
            cost_usd: 0.0,
        };
        let line = serde_json::to_string(&pred).expect("ser");
        writeln!(f, "{}", line).expect("write");
    }
    let rep_ms = t_rep_total.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "[run-bitrag] K={} repair: {:.0} ms — attempted={} ({:.3}), byte-exact={} ({:.3})",
        k,
        rep_ms,
        attempted,
        attempted as f64 / n as f64,
        byte_exact,
        byte_exact as f64 / n as f64
    );
    eprintln!("[run-bitrag] wrote {} predictions to {}", n, out_path.display());
}
