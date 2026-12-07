"""Encoder-only run over the FULL dataset. No LLM calls, no API keys.

For every question, every scorer and every level it records what the compressor
kept: token reduction and whether a gold answer survived compression.

    python -m data.prepare_datasets full     # once, creates data/squad_full.json
    python -m evaluation.run_encoder_full

Resumable: rerunning skips sample ids already in each output CSV.
"""

import csv
import json
import os
import time

import pandas as pd

from prompt_compression.compressor import build_compressor

SAMPLE_PATH = "data/squad_full.json"
OUT_DIR = "evaluation/results"
BACKEND = "groq"                      # only decides which tokenizer counts the budget
SCORERS = ("tfidf", "bi_encoder", "cross_encoder")
LEVELS = (0.3, 0.5, 0.7)
WINDOW_SIZE = 2
SPLITTER = "regex"


def _done_ids(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {r["sample_id"] for r in csv.DictReader(f)}


def run_one(samples, compressor, scorer, level):
    out_path = f"{OUT_DIR}/encoder_full_{scorer}_{level}.csv"
    done = _done_ids(out_path)
    pending = [s for s in samples if s["id"] not in done]
    print(f"{scorer} @ {level}: {len(done)} done, {len(pending)} pending", flush=True)
    if not pending:
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    fields = ["sample_id", "scorer", "level", "tokens_original", "tokens_compressed",
              "token_reduction_pct", "segment_count", "answer_retained", "encode_ms"]
    with open(out_path, "a" if done else "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not done:
            writer.writeheader()
        for i, s in enumerate(pending, 1):
            golds = s.get("answers") or [s["answer"]]
            t0 = time.perf_counter()
            res = compressor.compress(s["context"], query=s["question"], level=level)
            ms = (time.perf_counter() - t0) * 1000
            low = res.text.lower()
            writer.writerow({
                "sample_id": s["id"], "scorer": scorer, "level": level,
                "tokens_original": res.original_tokens,
                "tokens_compressed": res.compressed_tokens,
                "token_reduction_pct": res.token_reduction_pct,
                "segment_count": res.segment_count,
                "answer_retained": any(g.lower() in low for g in golds),
                "encode_ms": round(ms, 2),
            })
            if i % 500 == 0:
                f.flush()
                print(f"  {i}/{len(pending)}", flush=True)


def summarize():
    rows = []
    for scorer in SCORERS:
        for level in LEVELS:
            p = f"{OUT_DIR}/encoder_full_{scorer}_{level}.csv"
            if not os.path.exists(p):
                continue
            df = pd.read_csv(p)
            rows.append({
                "scorer": scorer, "level": level, "n": len(df),
                "token_reduction_%": round(df["token_reduction_pct"].mean(), 1),
                "answer_retained_%": round(df["answer_retained"].mean() * 100, 1),
                "ms_per_question": round(df["encode_ms"].mean(), 1),
            })
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(f"{OUT_DIR}/encoder_full_summary.csv", index=False)


if __name__ == "__main__":
    with open(SAMPLE_PATH, encoding="utf-8") as f:
        samples = json.load(f)
    print(f"{len(samples)} questions")
    for scorer in SCORERS:
        compressor = build_compressor("selective", backend=BACKEND, scorer=scorer,
                                      window_size=WINDOW_SIZE, splitter=SPLITTER)
        for level in LEVELS:
            run_one(samples, compressor, scorer, level)
    summarize()