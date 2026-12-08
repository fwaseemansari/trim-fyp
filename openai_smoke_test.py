"""20-question OpenAI check before the full runs. Costs a few cents.

    python openai_smoke_test.py

Runs 20 baseline questions and 20 compressed (cross-encoder, 0.5) on the OpenAI backend, writes
evaluation/results/openai_test_*.csv, and prints F1, latency and a projected cost per full run.
Delete the two openai_test_*.csv files afterwards (they are not used anywhere else).

The cost in the CSV is estimated from the tokenizer, not from OpenAI's usage numbers, so it
cannot show hidden reasoning tokens. Latency can: if reasoning is still on, calls take seconds.
Also compare the OpenAI dashboard's usage for this test with what the script prints.
"""

import os

import pandas as pd

from evaluation.run_experiment import run_experiment

R = "evaluation/results"
N = 20
FULL_N = 5928
RUNS = {
    "baseline": dict(compression_enabled=False),
    "cross_encoder_0.5": dict(compression_enabled=True, compression_method="selective",
                              compression_scorer="cross_encoder", compression_level=0.5),
}

for name, kw in RUNS.items():
    out = f"{R}/openai_test_{N}_{name}.csv"
    if os.path.exists(out):
        os.remove(out)
    run_experiment(sample_path="data/squad_full.json", n_samples=N, backend="openai",
                   compression_window_size=2, delay_seconds=0.1, out_path=out, **kw)
    df = pd.read_csv(out)
    cost = df["end_to_end_cost_usd"].mean()
    lat = df["latency_ms"].mean()
    print(f"\n== {name} ==")
    print(f"n={len(df)}  F1={df['f1'].mean():.3f}  EM={df['em'].mean():.3f}  "
          f"latency={lat:.0f} ms  tokens/call={df['total_tokens'].mean():.0f}")
    print(f"estimated cost: ${cost:.6f}/question -> about ${cost * FULL_N:.2f} per full run")
    print("sample answers:", [str(x)[:60] for x in df["llm_response"].head(3)])
    if lat > 2500:
        print("WARNING: slow calls. Reasoning may still be on; check reasoning_effort and the dashboard.")
    if df["f1"].mean() < 0.5:
        print("WARNING: very low F1. Look at the sample answers above for format problems.")