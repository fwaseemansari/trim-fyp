"""Full-dataset LLM runs (answer quality). Same pattern as run_all_300.py.

    python run_full_llm.py

Order is by priority, so if the budget runs out you still have the key runs.
Every run resumes: rerun the script and it skips finished sample ids.
All runs must use the SAME backend/model, including the baseline.
"""

from evaluation.run_experiment import run_experiment

R = "evaluation/results"
BACKEND = "groq"       # "openai" = gpt-4o-mini; see notes on cost and rate limits
DELAY = 1.5            # seconds between calls; lower it on a paid backend
COMMON = dict(sample_path="data/squad_full.json", backend=BACKEND,
              compression_window_size=2, delay_seconds=DELAY)


def go(name, **kw):
    # n_samples=None -> json list [:None] -> the whole file
    run_experiment(n_samples=None, out_path=f"{R}/{name}.csv", **COMMON, **kw)


go("full_baseline", compression_enabled=False)

for level in (0.5, 0.3, 0.7):
    go(f"full_selective_cross_encoder_{level}", compression_enabled=True,
       compression_method="selective", compression_scorer="cross_encoder",
       compression_level=level)

# Comparison scorers at one level (drop these if the budget is tight).
for scorer in ("tfidf", "bi_encoder"):
    go(f"full_selective_{scorer}_0.5", compression_enabled=True,
       compression_method="selective", compression_scorer=scorer,
       compression_level=0.5)