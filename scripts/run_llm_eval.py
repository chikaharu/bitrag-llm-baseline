#!/usr/bin/env python3.11
# SPDX-License-Identifier: Apache-2.0
"""
run_llm_eval.py — LLM baseline runner for bitRAG E132/E133.

Reads a `prepare-bench` JSONL and queries one LLM per item, asking it to
fill in the EXACTLY N bytes that were deleted at a known position. Writes
the output in the same `PredItem` JSONL format consumed by `score`.

The LLM is given the SAME information bitRAG E133 has at repair time:
  - the corrupted source
  - the byte position of the deletion (oracle pos)
  - the deletion length N

…but NOT the corpus. This isolates "in-context next-N-bytes prediction"
from any retrieval/repair machinery — a clean LLM-only baseline.

Providers (via Replit AI Integrations):
  --provider openai     (uses AI_INTEGRATIONS_OPENAI_*)
  --provider anthropic  (uses AI_INTEGRATIONS_ANTHROPIC_*)
  --provider openrouter (uses AI_INTEGRATIONS_OPENROUTER_*)

Cost reporting:
  - openrouter returns per-call USD cost via `usage.cost`. We use it directly.
  - openai / anthropic do not return USD. We record `cost_usd = 0` and rely
    on token counts (saved verbatim in `meta_b64`); a price table can be
    applied post-hoc but we mark cost_usd=0 to avoid fabricated numbers.
"""
import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request

CONTEXT_BYTES = 3000  # bytes on EACH side of the deletion site
MAX_RETRIES = 3
RETRY_BACKOFF_S = 2.0


def b64(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


def b64d(s: str) -> bytes:
    return base64.b64decode(s)


def http_post_json(url: str, headers: dict, body: dict, timeout: float = 120.0):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body_text = e.read().decode("utf-8", errors="replace")
            last_err = f"HTTP {e.code}: {body_text[:500]}"
            if e.code in (408, 429, 500, 502, 503, 504) and attempt + 1 < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_S * (attempt + 1))
                continue
            break
        except (urllib.error.URLError, TimeoutError) as e:
            last_err = f"URL error: {e}"
            if attempt + 1 < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_S * (attempt + 1))
                continue
            break
    raise RuntimeError(last_err or "unknown HTTP failure")


def build_prompt(corrupted: bytes, pos: int, deleted_len: int):
    """Build the user prompt. We keep CONTEXT_BYTES on each side of the gap
    to stay within reasonable token budgets even for large files."""
    left_lo = max(0, pos - CONTEXT_BYTES)
    right_hi = min(len(corrupted), pos + CONTEXT_BYTES)
    left = corrupted[left_lo:pos].decode("utf-8", errors="replace")
    right = corrupted[pos:right_hi].decode("utf-8", errors="replace")
    truncated_left = left_lo > 0
    truncated_right = right_hi < len(corrupted)
    left_label = "...(truncated left)..." if truncated_left else ""
    right_label = "...(truncated right)..." if truncated_right else ""

    instruction = (
        f"You are repairing a Rust source file. EXACTLY {deleted_len} consecutive "
        f"bytes were deleted at one location, marked below as <GAP>. The deletion "
        f"length is exactly {deleted_len}. Output ONLY the {deleted_len} missing "
        f"bytes that should replace <GAP>. Output raw bytes only — no quotes, no "
        f"code fences, no commentary, no surrounding whitespace beyond the missing "
        f"bytes themselves. The output MUST be exactly {deleted_len} bytes long."
    )
    code_block = f"```rust\n{left_label}{left}<GAP>{right}{right_label}\n```"
    return f"{instruction}\n\n{code_block}"


def call_openai(prompt: str, model: str):
    base = os.environ["AI_INTEGRATIONS_OPENAI_BASE_URL"].rstrip("/")
    key = os.environ["AI_INTEGRATIONS_OPENAI_API_KEY"]
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_completion_tokens": 256,
    }
    t0 = time.perf_counter()
    resp = http_post_json(
        f"{base}/chat/completions",
        {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        body,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    text = resp["choices"][0]["message"]["content"] or ""
    usage = resp.get("usage", {})
    return text, wall_ms, 0.0, usage


def call_anthropic(prompt: str, model: str):
    base = os.environ["AI_INTEGRATIONS_ANTHROPIC_BASE_URL"].rstrip("/")
    key = os.environ["AI_INTEGRATIONS_ANTHROPIC_API_KEY"]
    body = {
        "model": model,
        "max_tokens": 256,
        "messages": [{"role": "user", "content": prompt}],
    }
    t0 = time.perf_counter()
    resp = http_post_json(
        f"{base}/v1/messages",
        {
            "x-api-key": key,
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        },
        body,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    parts = resp.get("content", []) or []
    text = "".join(p.get("text", "") for p in parts if p.get("type") == "text")
    usage = resp.get("usage", {})
    return text, wall_ms, 0.0, usage


def call_openrouter(prompt: str, model: str):
    base = os.environ["AI_INTEGRATIONS_OPENROUTER_BASE_URL"].rstrip("/")
    key = os.environ["AI_INTEGRATIONS_OPENROUTER_API_KEY"]
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 256,
        "usage": {"include": True},
    }
    t0 = time.perf_counter()
    resp = http_post_json(
        f"{base}/chat/completions",
        {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        body,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    text = resp["choices"][0]["message"]["content"] or ""
    usage = resp.get("usage", {}) or {}
    cost = float(usage.get("cost", 0.0) or 0.0)
    return text, wall_ms, cost, usage


PROVIDERS = {
    "openai": call_openai,
    "anthropic": call_anthropic,
    "openrouter": call_openrouter,
}


def normalize_output(text: str) -> str:
    """Strip the most common ways an LLM ignores 'no code fences' instructions."""
    s = text
    if s.startswith("```"):
        # ```rust\n...\n```  or  ```\n...\n```
        nl = s.find("\n")
        if nl >= 0:
            s = s[nl + 1 :]
        if s.endswith("```"):
            s = s[:-3]
        elif s.rfind("```") >= 0:
            s = s[: s.rfind("```")]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--provider", required=True, choices=list(PROVIDERS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--system-label", required=True,
                    help="Tag written to PredItem.system, e.g. 'gpt-5.4'")
    ap.add_argument("--limit", type=int, default=0,
                    help="Process at most this many items (0 = all)")
    ap.add_argument("--resume", action="store_true",
                    help="Skip ids already present in --out")
    args = ap.parse_args()

    fn = PROVIDERS[args.provider]
    items = []
    with open(args.bench) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    if args.limit and args.limit < len(items):
        items = items[: args.limit]
    print(f"[llm-eval] provider={args.provider} model={args.model} "
          f"label={args.system_label} items={len(items)}", file=sys.stderr)

    done = set()
    if args.resume and os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    pass
        print(f"[llm-eval] resume: skipping {len(done)} already-done items", file=sys.stderr)

    mode = "a" if args.resume else "w"
    out_f = open(args.out, mode)
    total_wall = 0.0
    total_cost = 0.0
    n_ok = 0
    n_byte_exact = 0
    n_done = 0
    for it in items:
        if it["id"] in done:
            continue
        corrupted = b64d(it["corrupted_b64"])
        deleted = b64d(it["deleted_b64"])
        prompt = build_prompt(corrupted, it["pos"], it["deleted_len"])
        try:
            text, wall_ms, cost, usage = fn(prompt, args.model)
        except Exception as e:
            print(f"[llm-eval] id={it['id']} ERROR: {e}", file=sys.stderr)
            text, wall_ms, cost, usage = "", 0.0, 0.0, {"error": str(e)[:300]}
        norm = normalize_output(text)
        # Take exactly deleted_len bytes (truncate or accept short).
        b = norm.encode("utf-8", errors="replace")
        if len(b) > it["deleted_len"]:
            b = b[: it["deleted_len"]]
        be = (b == deleted)
        if be:
            n_byte_exact += 1
        if b:
            n_ok += 1
        total_wall += wall_ms
        total_cost += cost
        n_done += 1
        pred = {
            "id": it["id"],
            "system": args.system_label,
            "model": args.model,
            "inserted_b64": b64(b),
            "wall_ms": wall_ms,
            "cost_usd": cost,
            "usage": usage,
        }
        out_f.write(json.dumps(pred) + "\n")
        out_f.flush()
        if n_done % 10 == 0 or n_done == len(items):
            print(
                f"[llm-eval] {n_done}/{len(items)} | byte-exact={n_byte_exact} "
                f"({n_byte_exact/n_done:.3f}) | mean_wall={total_wall/n_done:.0f}ms "
                f"| cost_usd={total_cost:.4f}",
                file=sys.stderr,
            )
    out_f.close()
    print(
        f"[llm-eval] DONE | n={n_done} | byte-exact={n_byte_exact} | "
        f"non-empty={n_ok} | total_wall={total_wall/1000:.1f}s | total_cost=${total_cost:.4f}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
