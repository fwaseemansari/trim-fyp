"""Rewrite compression on a fixed random 500-question subset, OpenAI backend.

    python run_rewrite_openai.py

Run it AFTER openai_full_baseline.csv and openai_full_selective_cross_encoder_0.5.csv exist, because
the comparison pairs these 500 questions by sample_id against those two files.
Output: evaluation/results/openai_full_rewrite_cross_encoder_0.5_500.csv (resumable).
Do not run evaluation/rescore_results.py on it: that script only uses the first gold answer.
"""

import json
import os
import random

from evaluation.run_experiment import run_experiment

SUBSET = "data/squad_rewrite_500.json"

if not os.path.exists(SUBSET):
    with open("data/squad_full.json", encoding="utf-8") as f:
        full = json.load(f)
    with open(SUBSET, "w", encoding="utf-8") as f:
        json.dump(random.Random(42).sample(full, 500), f, ensure_ascii=False)
    print(f"Created {SUBSET}")

run_experiment(sample_path=SUBSET, n_samples=None, backend="openai",
               compression_window_size=2, delay_seconds=0.1,
               compression_enabled=True, compression_method="rewrite",
               compression_scorer="cross_encoder", compression_level=0.5,
               out_path="evaluation/results/openai_full_rewrite_cross_encoder_0.5_500.csv")