"""Splits data/cnn_full.json into 3 equal, non-overlapping parts so three
teammates can each process a different slice of articles with no overlap
and no duplicate work.

Run once (per machine, or just once and share the 3 files):
    python split_cnn_dataset.py

Produces:
    data/cnn_full_partA.json
    data/cnn_full_partB.json
    data/cnn_full_partC.json

IMPORTANT: this assumes cnn_full.json is in the same order every time it's
generated (prepare_datasets.py does not shuffle the full set, only the
1,000-article subset uses a fixed random seed). Before trusting a multi-day
run, every teammate should run this script and confirm all three get the
SAME part sizes and the SAME first/last article id in each part. If they
don't match, cnn_full.json was generated differently on different machines
and the split is not actually consistent, stop and investigate before
running the real experiments.
"""

import json

with open("data/cnn_full.json", encoding="utf-8") as f:
    data = json.load(f)

n = len(data)
third = n // 3
parts = {
    "A": data[:third],
    "B": data[third:2 * third],
    "C": data[2 * third:],
}

for label, part in parts.items():
    out_path = f"data/cnn_full_part{label}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(part, f)
    first_id = part[0]["id"] if part else None
    last_id = part[-1]["id"] if part else None
    print(f"Part {label}: {len(part)} articles -> {out_path} "
          f"(first id: {first_id}, last id: {last_id})")
