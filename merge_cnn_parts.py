"""Merges the three per-teammate partial CNN result files for each experiment
into one combined CSV, after everyone has finished their part.

Run once, from the repo root, after all three parts are done:
    python merge_cnn_parts.py

For each of the 9 experiments, looks for
    evaluation/results/cnn_sub_openai_<name>_partA.csv
    evaluation/results/cnn_sub_openai_<name>_partB.csv
    evaluation/results/cnn_sub_openai_<name>_partC.csv
and writes the combined result to
    evaluation/results/cnn_sub_openai_<name>.csv
(the plain name, with no _part suffix, so summarize_cnn works on it exactly
like the Groq results).

Checks that all three parts exist, that the rows add up to 13,368 and that no sample_id appears twice
(which would mean the same article got processed by two people, worth
investigating before trusting the merged file) before writing anything.
"""

import glob
import os
import sys

import pandas as pd

RESULTS_DIR = os.environ.get("CNN_RESULTS_DIR", "evaluation/results")
EXPECTED_TOTAL = 13368     # all CNN/DailyMail validation articles
ALLOW_PARTIAL = "--allow-partial" in sys.argv   # merge unfinished parts anyway (for a progress check only)
EXPERIMENT_NAMES = [
    "none", "selective_cross_encoder_0.5", "lead_0.5", "selective_cross_encoder_0.3",
    "lead_0.3", "selective_cross_encoder_0.7", "lead_0.7", "selective_tfidf_0.5",
    "selective_bi_encoder_0.5",
]

for name in EXPERIMENT_NAMES:
    pattern = os.path.join(RESULTS_DIR, f"cnn_sub_openai_{name}_part*.csv")
    part_files = sorted(glob.glob(pattern))
    if not part_files:
        print(f"[skip] {name}: no part files found matching {pattern}")
        continue

    try:
        frames = [pd.read_csv(p, encoding="utf-8") for p in part_files]
    except UnicodeDecodeError as e:
        print(f"[!] {name}: one of {part_files} is not valid UTF-8 ({e}). It was probably opened and "
              "re-saved in Excel. Get a fresh copy of that file. NOT merging this experiment.")
        continue
    combined = pd.concat(frames, ignore_index=True)

    if len(part_files) != 3:
        print(f"[!] {name}: found {len(part_files)} part file(s), expected 3 ({[os.path.basename(p) for p in part_files]}).")
        if not ALLOW_PARTIAL:
            print("    NOT writing a merged file. Wait for the missing part, or pass --allow-partial.")
            continue

    dupes = combined["sample_id"].duplicated().sum()
    if dupes:
        print(f"[!] {name}: {dupes} duplicate sample_id(s) across parts, "
              "same article processed by more than one person. NOT writing "
              "a merged file for this experiment until you resolve this.")
        continue

    if len(combined) != EXPECTED_TOTAL:
        print(f"[!] {name}: {len(combined)} rows, expected {EXPECTED_TOTAL} "
              f"({[len(f) for f in frames]} per part). Some part is unfinished.")
        if not ALLOW_PARTIAL:
            print("    NOT writing a merged file. Rerun the unfinished part (it resumes), or pass --allow-partial.")
            continue

    out_path = os.path.join(RESULTS_DIR, f"cnn_sub_openai_{name}.csv")
    combined.to_csv(out_path, index=False)
    print(f"[ok] {name}: merged {len(part_files)} file(s), {len(combined)} total rows -> {out_path}")