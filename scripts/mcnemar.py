#!/usr/bin/env python3.11
# SPDX-License-Identifier: Apache-2.0
"""
mcnemar.py — paired McNemar test on per-file outcomes.

Reads the JSONL emitted by `score` (one row per (system, file) outcome
with `byte_exact`, `parse_repaired`, `parse_recovered`, …), pivots into
a per-file boolean matrix per metric, and computes the McNemar χ² test
against a designated reference system (default: `bitrag`).

Output: a Markdown table summarizing each system × metric, plus a
McNemar-comparison table (paired with the reference). Optionally writes
the results to a file with --out.

Usage:
  mcnemar.py --outcomes results/outcomes_all.jsonl \\
             --metric parse_repaired \\
             --reference bitrag \\
             --out results/mcnemar_parse.md
"""
import argparse
import json
import math
import sys
from collections import defaultdict


def mcnemar(b: int, c: int):
    """Exact-style McNemar χ² with continuity correction.

    b = #files where ref correct AND other wrong
    c = #files where ref wrong   AND other correct
    Returns (chi2, p_two_sided).
    """
    n = b + c
    if n == 0:
        return 0.0, 1.0
    chi2 = (abs(b - c) - 1) ** 2 / n if n > 0 else 0.0
    # Two-sided p-value from χ² with 1 df: erfc(sqrt(chi2/2))
    p = math.erfc(math.sqrt(chi2 / 2.0))
    return chi2, p


def load(path: str):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcomes", required=True)
    ap.add_argument("--reference", default="bitrag")
    ap.add_argument(
        "--metric",
        default="parse_repaired",
        choices=["byte_exact", "parse_repaired", "parse_recovered"],
        help="Outcome field used for paired comparison",
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = load(args.outcomes)
    # Index: (system, id) -> outcome row
    by_sys = defaultdict(dict)
    all_ids = set()
    for r in rows:
        by_sys[r["system"]][r["id"]] = r
        all_ids.add(r["id"])
    systems = sorted(by_sys.keys())
    if args.reference not in systems:
        print(f"ERROR: reference system '{args.reference}' not found among {systems}",
              file=sys.stderr)
        sys.exit(2)

    # Restrict to ids present in ALL systems for paired comparison.
    paired_ids = sorted(
        i for i in all_ids if all(i in by_sys[s] for s in systems)
    )
    n = len(paired_ids)

    lines = []
    lines.append(f"## McNemar paired comparison on **{args.metric}**\n")
    lines.append(
        f"Files paired across {len(systems)} systems: **n = {n}** "
        f"(reference = `{args.reference}`)\n"
    )

    # Per-system summary
    lines.append("### Per-system outcomes\n")
    lines.append("| system | model | byte_exact | parse_repaired | parse_recovered | mean wall ms | total cost USD |")
    lines.append("|--------|-------|-----------:|---------------:|----------------:|-------------:|---------------:|")
    for s in systems:
        recs = [by_sys[s][i] for i in paired_ids]
        be = sum(1 for r in recs if r["byte_exact"])
        pr = sum(1 for r in recs if r["parse_repaired"])
        # parse_recovered: only counts where corruption broke parse → /n_broken
        broken = [r for r in recs if r["parse_original"] and not r["parse_corrupted"]]
        rec = sum(1 for r in broken if r["parse_recovered"])
        mw = sum(r["wall_ms"] for r in recs) / max(1, len(recs))
        cost = sum(r["cost_usd"] for r in recs)
        model = recs[0]["model"] if recs else ""
        lines.append(
            f"| `{s}` | {model} | {be}/{n} ({be/n:.3f}) | {pr}/{n} ({pr/n:.3f}) | "
            f"{rec}/{len(broken)} ({rec/max(1,len(broken)):.3f}) | {mw:.1f} | ${cost:.4f} |"
        )

    # McNemar table on the chosen metric
    lines.append(f"\n### McNemar χ² on `{args.metric}` vs `{args.reference}`\n")
    lines.append(
        "Cells are 2×2 contingency counts.  "
        "**b** = ref ✔, other ✘.  **c** = ref ✘, other ✔.  "
        "p-value: two-sided continuity-corrected χ², 1 df.\n"
    )
    lines.append("| comparison | both ✔ | only ref ✔ (b) | only other ✔ (c) | both ✘ | χ² | p (two-sided) | sign |")
    lines.append("|------------|-------:|---------------:|-----------------:|-------:|---:|--------------:|------|")
    ref_recs = by_sys[args.reference]
    for s in systems:
        if s == args.reference:
            continue
        a = b = c = d = 0
        for i in paired_ids:
            r1 = bool(ref_recs[i][args.metric])
            r2 = bool(by_sys[s][i][args.metric])
            if r1 and r2:
                a += 1
            elif r1 and not r2:
                b += 1
            elif not r1 and r2:
                c += 1
            else:
                d += 1
        chi2, p = mcnemar(b, c)
        if p >= 0.05:
            sign = "n.s."
        elif b > c:
            sign = f"ref **>** other (p={p:.2g})"
        else:
            sign = f"other **>** ref (p={p:.2g})"
        lines.append(
            f"| `{args.reference}` vs `{s}` | {a} | {b} | {c} | {d} | {chi2:.2f} | {p:.4g} | {sign} |"
        )

    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
        print(f"[mcnemar] wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
