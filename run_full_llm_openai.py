"""All SQuAD full-dataset LLM runs on the OpenAI backend (gpt-6-luna). Every output file is
named openai_full_*.csv, so nothing from the Groq runs is read, skipped or overwritten.

    python run_full_llm_openai.py              # everything, one after the other
    python run_full_llm_openai.py cross_encoder  # just one group (see GROUPS below)

Each run is about 3 hours when run alone (one API call per question), so the practical way is
four terminals at once, one group each: baseline_extractive, cross_encoder, tfidf, bi_encoder.
The groups write different files, and OpenAI's rate limits are far above this pace.

Needs OPENAI_API_KEY in .env. Resumable: rerun a group and it skips finished sample ids.
The comparison baseline must be the OpenAI baseline: never pair across backends.
"""

import sys

from evaluation.run_experiment import run_experiment

R = "evaluation/results"
BACKEND = "openai"
DELAY = 0.1            # the OpenAI rate limits are far above this pace
COMMON = dict(sample_path="data/squad_full.json", backend=BACKEND,
              compression_window_size=2, delay_seconds=DELAY)
LEVELS = (0.5, 0.3, 0.7)


def go(name, **kw):
    run_experiment(n_samples=None, out_path=f"{R}/openai_{name}.csv", **COMMON, **kw)


def baseline_extractive():
    go("full_baseline", compression_enabled=False)
    # Sentence-level TF-IDF (the earlier extractive baseline), from the original plan's method
    # matrix. Remove this loop if you decide extractive is superseded by selective TF-IDF.
    for level in LEVELS:
        go(f"full_extractive_{level}", compression_enabled=True,
           compression_method="extractive", compression_level=level)


def selective(scorer):
    for level in LEVELS:
        go(f"full_selective_{scorer}_{level}", compression_enabled=True,
           compression_method="selective", compression_scorer=scorer,
           compression_level=level)


GROUPS = {
    "baseline_extractive": baseline_extractive,
    "cross_encoder": lambda: selective("cross_encoder"),
    "tfidf": lambda: selective("tfidf"),
    "bi_encoder": lambda: selective("bi_encoder"),
}

if __name__ == "__main__":
    chosen = sys.argv[1:] or list(GROUPS)
    for name in chosen:
        if name not in GROUPS:
            raise SystemExit(f"Unknown group {name!r}. Choose from: {', '.join(GROUPS)}")
    for name in chosen:
        GROUPS[name]()