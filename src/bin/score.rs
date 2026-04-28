// SPDX-License-Identifier: Apache-2.0
//
// score
//
// Reads a `prepare-bench` JSONL and one or more prediction JSONLs and
// produces a per-file outcome JSONL plus a summary table.
//
// For each (item, system) pair we compute:
//   - `byte_exact`: predicted insertion equals deleted bytes
//   - `parse_recovered`: original parses AND corrupted does NOT AND repaired DOES
//   - `parse_repaired_ok`: repaired source parses (regardless of corrupted parse state)
//   - wall_ms / cost_usd from the prediction file
//
// Per-file outcomes feed the McNemar test in `scripts/mcnemar.py`.
//
// Usage:
//   score --bench BENCH.jsonl --pred SYS=PRED.jsonl --pred SYS2=PRED2.jsonl --out OUT.jsonl

use bitrag_llm_baseline::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::PathBuf;

#[derive(Deserialize)]
struct PredItem {
    id: usize,
    system: String,
    #[allow(dead_code)]
    model: String,
    inserted_b64: String,
    wall_ms: f64,
    cost_usd: f64,
}

#[derive(Serialize)]
struct Outcome {
    id: usize,
    path: String,
    system: String,
    model: String,
    deletion_len: usize,
    inserted_len: usize,
    byte_exact: bool,
    parse_original: bool,
    parse_corrupted: bool,
    parse_repaired: bool,
    /// True iff the corruption broke the file AND the repair restored parse.
    parse_recovered: bool,
    wall_ms: f64,
    cost_usd: f64,
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut bench: Option<PathBuf> = None;
    let mut preds: Vec<(String, PathBuf)> = Vec::new();
    let mut out: Option<PathBuf> = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--bench" => bench = args.next().map(PathBuf::from),
            "--pred" => {
                let v = args.next().expect("--pred SYS=PATH");
                let mut it = v.splitn(2, '=');
                let sys = it.next().unwrap().to_string();
                let p = PathBuf::from(it.next().expect("missing path"));
                preds.push((sys, p));
            }
            "--out" => out = args.next().map(PathBuf::from),
            _ => {
                eprintln!("unknown flag: {}", a);
                std::process::exit(2);
            }
        }
    }
    let bench_path = bench.expect("--bench");
    let out_path = out.expect("--out");

    // Load bench
    let f = std::fs::File::open(&bench_path).expect("bench");
    let mut items: HashMap<usize, BenchItem> = HashMap::new();
    let mut order: Vec<usize> = Vec::new();
    for line in std::io::BufReader::new(f).lines() {
        let l = line.expect("line");
        if l.trim().is_empty() {
            continue;
        }
        let it: BenchItem = serde_json::from_str(&l).expect("parse");
        order.push(it.id);
        items.insert(it.id, it);
    }
    eprintln!("[score] bench items: {}", items.len());

    // Pre-compute parse_original and parse_corrupted per item (cache).
    let mut parse_original = HashMap::new();
    let mut parse_corrupted = HashMap::new();
    for (id, it) in items.iter() {
        let orig = b64_decode(&it.original_b64);
        let corr = b64_decode(&it.corrupted_b64);
        parse_original.insert(*id, syn_ok(&orig));
        parse_corrupted.insert(*id, syn_ok(&corr));
    }
    let parse_orig_ct = parse_original.values().filter(|v| **v).count();
    let parse_corr_ct = parse_corrupted.values().filter(|v| **v).count();
    let broken_ct = items
        .keys()
        .filter(|id| parse_original[*id] && !parse_corrupted[*id])
        .count();
    eprintln!(
        "[score] parse: original {}/{} ({:.3}), corrupted {}/{} ({:.3}), broken={}",
        parse_orig_ct,
        items.len(),
        parse_orig_ct as f64 / items.len() as f64,
        parse_corr_ct,
        items.len(),
        parse_corr_ct as f64 / items.len() as f64,
        broken_ct
    );

    let mut out_f = std::fs::File::create(&out_path).expect("out");
    println!("\n=== Summary table ===\n");
    println!(
        "| system | model | byte-exact | parse_repaired_ok | parse_recovered (broken→OK) | mean wall ms | total cost USD |"
    );
    println!(
        "|--------|-------|-----------:|-----------------:|---------------------------:|-------------:|---------------:|"
    );

    for (sys_label, pred_path) in &preds {
        let f = std::fs::File::open(pred_path).expect("pred file");
        // Group by system in the file (it can have multiple systems in one file, but typically one)
        let mut sys_to_preds: HashMap<String, HashMap<usize, PredItem>> = HashMap::new();
        for line in std::io::BufReader::new(f).lines() {
            let l = line.expect("line");
            if l.trim().is_empty() {
                continue;
            }
            let p: PredItem = serde_json::from_str(&l).expect("parse");
            sys_to_preds
                .entry(p.system.clone())
                .or_default()
                .insert(p.id, p);
        }

        for (sys_in_file, preds_by_id) in sys_to_preds {
            let label = if sys_in_file != *sys_label {
                format!("{}({})", sys_label, sys_in_file)
            } else {
                sys_label.clone()
            };
            let model = preds_by_id
                .values()
                .next()
                .map(|p| p.model.clone())
                .unwrap_or_default();

            let mut byte_exact = 0usize;
            let mut parse_ok = 0usize;
            let mut parse_recovered = 0usize;
            let mut sum_wall = 0.0;
            let mut sum_cost = 0.0;
            let mut total = 0usize;

            for &id in &order {
                let it = &items[&id];
                let pred = match preds_by_id.get(&id) {
                    Some(p) => p,
                    None => continue,
                };
                let inserted = b64_decode(&pred.inserted_b64);
                let deleted = b64_decode(&it.deleted_b64);
                let corr = b64_decode(&it.corrupted_b64);
                // Build repaired = corr[..pos] ++ inserted ++ corr[pos..]
                let mut repaired = Vec::with_capacity(corr.len() + inserted.len());
                repaired.extend_from_slice(&corr[..it.pos]);
                repaired.extend_from_slice(&inserted);
                repaired.extend_from_slice(&corr[it.pos..]);
                let parse_rep = syn_ok(&repaired);

                let be = inserted == deleted;
                let was_broken = parse_original[&id] && !parse_corrupted[&id];
                let recovered = was_broken && parse_rep;

                if be {
                    byte_exact += 1;
                }
                if parse_rep {
                    parse_ok += 1;
                }
                if recovered {
                    parse_recovered += 1;
                }
                sum_wall += pred.wall_ms;
                sum_cost += pred.cost_usd;
                total += 1;

                let oc = Outcome {
                    id,
                    path: it.path.clone(),
                    system: label.clone(),
                    model: model.clone(),
                    deletion_len: it.deleted_len,
                    inserted_len: inserted.len(),
                    byte_exact: be,
                    parse_original: parse_original[&id],
                    parse_corrupted: parse_corrupted[&id],
                    parse_repaired: parse_rep,
                    parse_recovered: recovered,
                    wall_ms: pred.wall_ms,
                    cost_usd: pred.cost_usd,
                };
                writeln!(out_f, "{}", serde_json::to_string(&oc).unwrap()).unwrap();
            }

            let n_broken: usize = order
                .iter()
                .filter(|id| parse_original[*id] && !parse_corrupted[*id] && preds_by_id.contains_key(*id))
                .count();
            let mean_wall = if total > 0 { sum_wall / total as f64 } else { 0.0 };
            println!(
                "| {} | {} | {}/{} ({:.3}) | {}/{} ({:.3}) | {}/{} ({:.3}) | {:.1} | {:.4} |",
                label,
                model,
                byte_exact,
                total,
                byte_exact as f64 / total as f64,
                parse_ok,
                total,
                parse_ok as f64 / total as f64,
                parse_recovered,
                n_broken,
                if n_broken == 0 {
                    0.0
                } else {
                    parse_recovered as f64 / n_broken as f64
                },
                mean_wall,
                sum_cost
            );
        }
    }

    println!(
        "\n[score] per-file outcomes written to {}",
        out_path.display()
    );
}
