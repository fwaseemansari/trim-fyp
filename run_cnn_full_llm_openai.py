"""CNN/DailyMail LLM runs using the OpenAI backend. The model comes from pipeline/config.py
(OPENAI_MODEL, set to gpt-6-luna with reasoning off by apply_openai_patch.py); every teammate must
have that patch applied, so all three parts use the same model.

Single-person use:
    python run_cnn_full_llm_openai.py                   # all 9 experiments, full dataset
    python run_cnn_full_llm_openai.py lead_0.3 lead_0.7  # only the named ones

Team split by article range (three teammates, no overlap):
    1) Run split_cnn_dataset.py once to produce data/cnn_full_partA/B/C.json.
    2) Each teammate sets two environment variables before running, naming
       their own part and a unique suffix so output files never collide:

         $env:CNN_SAMPLE_FILE = "data/cnn_full_partA.json"
         $env:CNN_OUT_SUFFIX = "_partA"
         python run_cnn_full_llm_openai.py

       Person B uses partB.json / "_partB", person C uses partC.json / "_partC".
    3) Output files become cnn_sub_openai_<name>_partA.csv, _partB.csv, _partC.csv
       etc., one triplet per experiment, each with disjoint sample_ids (no
       article was processed by more than one person).
    4) Once everyone has finished, merge each experiment's three files into one
       combined CSV per experiment before running summarize_cnn on it.

IMPORTANT if everyone shares ONE OpenAI key: OpenAI's rate limits apply to the
key/organization as a whole, not per terminal. Three people running
simultaneously on the same key does not give 3x speed, it means the shared
limit gets reached three times as fast. Check platform.openai.com/settings/
organization/limits and agree on a DELAY that respects the account's real
limit divided across however many of you are running at once, before
assuming this will be three times faster.

Resumable: finished experiments, and finished rows within an in-progress one,
are skipped, scoped to whichever file this terminal is writing to.
"""

import os
import sys
import traceback

from evaluation.run_cnn_experiment import run_cnn_experiment

R = "evaluation/results"
SAMPLE = os.environ.get("CNN_SAMPLE_FILE", "data/cnn_full.json")
SUFFIX = os.environ.get("CNN_OUT_SUFFIX", "")
BACKEND = "openai"
# Seconds to wait between calls. One call takes ~2 s anyway, and the OpenAI limits for this model
# (thousands of requests per minute) are far above three people at ~30 requests/minute each, so
# a long delay only slows everything down. Override without editing: $env:CNN_DELAY = "0.5"
DELAY = float(os.environ.get("CNN_DELAY", "0.2"))

ALL_EXPERIMENTS = [
    ("none", "No compression", dict(compression_method="none")),
    ("selective_cross_encoder_0.5", "Selective, 0.5",
     dict(compression_method="selective", compression_scorer="cross_encoder", compression_level=0.5)),
    ("lead_0.5", "Lead, 0.5", dict(compression_method="lead", compression_level=0.5)),
    ("selective_cross_encoder_0.3", "Selective, 0.3",
     dict(compression_method="selective", compression_scorer="cross_encoder", compression_level=0.3)),
    ("lead_0.3", "Lead, 0.3", dict(compression_method="lead", compression_level=0.3)),
    ("selective_cross_encoder_0.7", "Selective, 0.7",
     dict(compression_method="selective", compression_scorer="cross_encoder", compression_level=0.7)),
    ("lead_0.7", "Lead, 0.7", dict(compression_method="lead", compression_level=0.7)),
    ("selective_tfidf_0.5", "TF-IDF",
     dict(compression_method="selective", compression_scorer="tfidf", compression_level=0.5)),
    ("selective_bi_encoder_0.5", "Bi-encoder",
     dict(compression_method="selective", compression_scorer="bi_encoder", compression_level=0.5)),
]


def main():
    requested = sys.argv[1:]
    if requested:
        by_name = {name: (name, desc, kw) for name, desc, kw in ALL_EXPERIMENTS}
        unknown = [n for n in requested if n not in by_name]
        if unknown:
            print(f"[!] Unknown experiment name(s): {unknown}")
            print(f"    Valid names: {[n for n, _, _ in ALL_EXPERIMENTS]}")
            sys.exit(1)
        experiments = [by_name[n] for n in requested]
    else:
        experiments = ALL_EXPERIMENTS

    print(f"[openai] dataset file: {SAMPLE}", flush=True)
    print(f"[openai] output suffix: '{SUFFIX}' (outputs: cnn_sub_openai_<name>{SUFFIX}.csv)", flush=True)

    total = len(experiments)
    failed = []
    for n, (name, desc, kw) in enumerate(experiments, 1):
        print(f"\n=== Experiment {n}/{total}: {name} ({desc}) [openai] ===", flush=True)
        try:
            run_cnn_experiment(sample_path=SAMPLE, n_samples=None, backend=BACKEND, delay_seconds=DELAY,
                               out_path=f"{R}/cnn_sub_openai_{name}{SUFFIX}.csv", **kw)
        except Exception:
            traceback.print_exc()
            failed.append(name)
            print(f"[!] Experiment {name} failed; moving on to the next one. "
                  "Rerun later to resume it.", flush=True)
    if failed:
        print(f"\nFinished, but these experiments did not complete: {failed}. Rerun to resume them.", flush=True)
    else:
        print("\nAll requested experiments finished.", flush=True)


if __name__ == "__main__":
    main()