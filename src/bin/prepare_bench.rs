// SPDX-License-Identifier: Apache-2.0
//
// prepare-bench
//
// Reproduces the bitRAG E132 / E133 corpus + corruption protocol on a
// fixed snapshot of `rust-lang/cargo` and emits a deterministic JSONL
// benchmark file: one line per (file, deletion) pair.
//
// Usage:
//   prepare-bench --corpus-root <DIR> --out <OUT.jsonl> [--limit N]
//
// The JSONL is the source of truth for both the bitRAG re-run and the
// LLM evaluation: identical seeds / positions guarantee paired outcomes
// for the McNemar test.

use bitrag_llm_baseline::*;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;

fn list_rs(root: &PathBuf) -> Vec<PathBuf> {
    fn walk(p: &PathBuf, out: &mut Vec<PathBuf>) {
        let rd = match std::fs::read_dir(p) {
            Ok(r) => r,
            Err(_) => return,
        };
        let mut entries: Vec<_> = rd.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for e in entries {
            let path = e.path();
            // Skip .git, target, etc — anything starting with '.'
            if let Some(name) = path.file_name() {
                let s = name.to_string_lossy();
                if s.starts_with('.') || s == "target" {
                    continue;
                }
            }
            if path.is_dir() {
                walk(&path, out);
            } else if path.extension().and_then(|s| s.to_str()) == Some("rs") {
                out.push(path);
            }
        }
    }
    let mut out = Vec::new();
    walk(root, &mut out);
    out.sort();
    out
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut corpus_root: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut limit: Option<usize> = None;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--corpus-root" => corpus_root = args.next().map(PathBuf::from),
            "--out" => out = args.next().map(PathBuf::from),
            "--limit" => limit = args.next().and_then(|s| s.parse().ok()),
            _ => {
                eprintln!("unknown flag: {}", a);
                std::process::exit(2);
            }
        }
    }
    let corpus = corpus_root.expect("--corpus-root required");
    let out_path = out.expect("--out required");

    let paths = list_rs(&corpus);
    eprintln!("[prepare-bench] candidate .rs files (sorted): {}", paths.len());

    // E132 reads files into Vec<u8>, drops anything with len < 30. We mirror that.
    let mut files: Vec<(PathBuf, Vec<u8>)> = paths
        .iter()
        .filter_map(|p| std::fs::read(p).ok().map(|b| (p.clone(), b)))
        .filter(|(_, b)| b.len() >= 30)
        .collect();
    if let Some(n) = limit {
        files.truncate(n);
    }
    let n = files.len();
    eprintln!(
        "[prepare-bench] usable files (len ≥ 30): {} (limit={:?})",
        n, limit
    );

    let mut rng = Rng::new(E132_SEED);
    let mut total_bytes = 0usize;
    let mut len_hist: BTreeMap<usize, usize> = BTreeMap::new();
    let mut f = std::fs::File::create(&out_path).expect("open out");

    for (i, (path, original)) in files.iter().enumerate() {
        let (corrupted, pos, deleted) = make_deletion(original, &mut rng);
        total_bytes += original.len();
        *len_hist.entry(deleted.len()).or_insert(0) += 1;

        // Use repo-relative path for portability.
        let rel = path
            .strip_prefix(&corpus)
            .unwrap_or(path)
            .to_string_lossy()
            .into_owned();
        let item = BenchItem {
            id: i,
            path: rel,
            original_len: original.len(),
            pos,
            deleted_len: deleted.len(),
            original_b64: b64_encode(original),
            corrupted_b64: b64_encode(&corrupted),
            deleted_b64: b64_encode(&deleted),
        };
        let line = serde_json::to_string(&item).expect("ser");
        writeln!(f, "{}", line).expect("write");
    }

    eprintln!(
        "[prepare-bench] wrote {} items to {} ({:.1} MB total source)",
        n,
        out_path.display(),
        total_bytes as f64 / 1e6
    );
    eprintln!("[prepare-bench] deletion-length histogram (5..=15):");
    for k in 5..=15 {
        eprintln!("  len {} -> {}", k, len_hist.get(&k).copied().unwrap_or(0));
    }
}
