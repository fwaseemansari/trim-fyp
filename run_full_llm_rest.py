"""Remaining full-dataset LLM runs: TF-IDF and bi-encoder at 0.3 and 0.7.

    python run_full_llm_rest.py

Same settings as run_full_llm.py (same backend, delay, window size). Resumable.
"""

from evaluation.run_experiment import run_experiment

R = "evaluation/results"
BACKEND = "groq"
DELAY = 1.5
COMMON = dict(sample_path="data/squad_full.json", backend=BACKEND,
              compression_window_size=2, delay_seconds=DELAY)

# TF-IDF 0.3 first: it showed the clearest drop in the 300-sample pilot.
for scorer, level in [("tfidf", 0.3), ("bi_encoder", 0.3), ("tfidf", 0.7), ("bi_encoder", 0.7)]:
    run_experiment(n_samples=None, out_path=f"{R}/full_selective_{scorer}_{level}.csv",
                   compression_enabled=True, compression_method="selective",
                   compression_scorer=scorer, compression_level=level, **COMMON)