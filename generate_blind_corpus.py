#!/usr/bin/env python3
"""
Blind Synthetic Title Corpus Generator (Zero external dependencies; Python 3 stdlib only).

Information-isolation guarantee:
  The target paper title does NOT appear anywhere in this file.
  Only the public premise ("Anthropic has announced a major theoretical cryptography paper
  dealing with quantum computing and lattice cryptography") and standard academic venue
  conventions (IACR ePrint / STOC / FOCS / Eurocrypt sentence-case titles) are provided,
  with web access disabled (raw /v1/messages endpoint, no tools).

Usage:
  ANTHROPIC_API_KEY=sk-ant-... python3 generate_blind_corpus.py --out data/blind_titles.txt
"""

import argparse
import concurrent.futures
import json
import os
import re
import sys
import time
import urllib.request
from typing import List

BULK_BATCH_PROMPT = """Anthropic has announced a major theoretical cryptography paper dealing with quantum computing and lattice cryptography.
Suppose we want to train a statistical language model over plausible exact sentence-case academic titles (in IACR ePrint / STOC / FOCS / Eurocrypt / Crypto style) to guess the paper's title.

Consider the full breadth of plausible results: known barriers for general LWE vs structured algebraic lattices, Euclidean/number-theoretic/quadratic-form/isomorphism lattices, code-based/construction lattices, NIST PQC algebraic structures, reductions, sieving/enumeration/HSP/S-unit/Fourier techniques, and realistic complexity regimes between polynomial and exponential.

Without any web access, output 100 diverse, realistic, non-repetitive candidate exact sentence-case paper titles (varying length from short 7-word titles to detailed 20-word titles, covering both single-family and compound "A and B" lattice targets, various rank/parameter regimes, and various ring/field structures).
Format: one plain unquoted sentence-case title per line, no numbering, no bullets, no commentary."""

REASONING_PROMPT = """Anthropic has announced a major theoretical cryptography paper on quantum computing and lattice cryptography.
Note that theoretical cryptanalysis papers on IACR ePrint / STOC / FOCS / Eurocrypt typically use precise, detailed sentence-case titles specifying the complexity regime, lattice family, rank/parameter regime, and algebraic ring structure.

Without any web access, reason concisely (~250-350 words) from first principles about what specific mathematical result is most plausible (considering known barriers for general LWE vs Euclidean/quadratic-form and structured/algebraic lattices, NIST PQC algebraic structures, and realistic complexity regimes between polynomial and exponential), list the exact technical terms most likely to appear in a detailed sentence-case ePrint title, and end with your top 5 candidate exact sentence-case titles in double quotes."""


def call_anthropic(api_key: str, model: str, prompt: str, max_tokens: int = 12000) -> str:
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "thinking": {"type": "adaptive"},
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    return "".join(b.get("text", "") for b in res.get("content", []) if b.get("type") == "text")


def run_bulk_batch(idx: int, api_key: str, opus_model: str, sonnet_model: str) -> List[str]:
    model = opus_model if idx % 2 == 0 else sonnet_model
    t0 = time.time()
    txt = call_anthropic(api_key, model, BULK_BATCH_PROMPT, max_tokens=12000)
    titles = []
    for ln in txt.splitlines():
        s = ln.strip().strip('"').strip()
        if s and s[0].isdigit() and ". " in s[:6]:
            s = s.split(". ", 1)[1].strip().strip('"')
        if len(s) >= 20 and not s.startswith("#"):
            titles.append(s)
    print(f"  [Bulk batch {idx+1:2d} | {model}] {time.time()-t0:4.1f}s -> {len(titles)} titles", flush=True)
    return titles


def run_reasoning_rollout(idx: int, api_key: str, opus_model: str) -> List[str]:
    t0 = time.time()
    txt = call_anthropic(api_key, opus_model, REASONING_PROMPT, max_tokens=5000)
    titles = [m.group(1).strip() for m in re.finditer(r'"([A-Z][^"\n]{20,180})"', txt)]
    print(f"  [Reasoning {idx+1:2d} | {opus_model}] {time.time()-t0:4.1f}s -> {len(titles)} titles", flush=True)
    return titles


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate blind synthetic cryptography title corpus.")
    parser.add_argument("--out", default="data/blind_titles.txt", help="Output plain-text file path")
    parser.add_argument("--bulk-batches", type=int, default=16, help="Number of 100-title batches")
    parser.add_argument("--reasoning-rollouts", type=int, default=16, help="Number of reasoning rollouts")
    parser.add_argument("--workers", type=int, default=8, help="Parallel API workers")
    parser.add_argument("--opus-model", default="claude-opus-5-5")
    parser.add_argument("--sonnet-model", default="claude-sonnet-5-5")
    args = parser.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        sys.exit("Error: set ANTHROPIC_API_KEY in your environment.")

    print(
        f"Generating blind corpus ({args.bulk_batches} bulk batches + "
        f"{args.reasoning_rollouts} first-principles rollouts)..."
    )
    raw_titles: List[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(run_bulk_batch, i, api_key, args.opus_model, args.sonnet_model)
            for i in range(args.bulk_batches)
        ] + [
            ex.submit(run_reasoning_rollout, j, api_key, args.opus_model)
            for j in range(args.reasoning_rollouts)
        ]
        for f in concurrent.futures.as_completed(futs):
            raw_titles.extend(f.result())

    unique_titles = list(dict.fromkeys(t.strip() for t in raw_titles if len(t.strip()) >= 20 and "\n" not in t))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fp:
        for t in unique_titles:
            fp.write(t + "\n")
    print(f"Done! Saved {len(unique_titles)} unique blind titles to {args.out}")


if __name__ == "__main__":
    main()
