"""Build frontend/src/data/results.json from the CSVs in evaluation/results/.

Run from the repo root after any new evaluation run:

    python scripts/build_dashboard_data.py

Sources
  SQuAD v2   full_results_summary.csv (Groq), openai_full_results_summary.csv (OpenAI)
  CNN e2e    cnn_sub_*.csv (Groq) and cnn_sub_openai_*.csv (OpenAI); each variant is
             compared with the no-compression run on the sample_ids both have
  CNN stage  cnn_encoder_cnn_full_summary.csv (compression only, no LLM)
  LoCoMo     locomo_live_groq_*.csv (Groq), locomo_openai_*.csv (OpenAI)
"""
import glob
import json
import math
import os
import re
from datetime import date

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "evaluation", "results")
OUT = os.path.join(ROOT, "frontend", "src", "data", "results.json")

NAMES = {"lead": "Lead-N", "selective_cross_encoder": "Cross-encoder",
         "selective_tfidf": "TF-IDF", "selective_bi_encoder": "Bi-encoder"}


def r(x, nd=4):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), nd)


def squad(path):
    d = pd.read_csv(path)
    return {
        "baseline": {"n": int(d.n.iloc[0]), "f1": r(d.f1_base.iloc[0]), "em": r(d.em_base.iloc[0])},
        "rows": [{"name": x["name"], "level": float(x.level), "n": int(x.n), "f1": r(x.f1),
                  "delta": r(x.d_f1), "ci_lo": r(x.ci_lo), "ci_hi": r(x.ci_hi),
                  "p_adj": r(x.p_adj), "token_reduction": r(x.token_reduction, 1)}
                 for _, x in d.iterrows()],
    }


def cnn_e2e(prefix_openai):
    pat = "cnn_sub_openai_*.csv" if prefix_openai else "cnn_sub_*.csv"
    files = [f for f in glob.glob(os.path.join(R, pat))
             if not re.search(r"_part[ABC]\.csv$", f)
             and (prefix_openai or "_openai_" not in os.path.basename(f))]
    cols = ["sample_id", "compression_method", "compression_level", "token_reduction_pct", "rougeL_f1"]
    runs = {}
    for f in files:
        d = pd.read_csv(f, usecols=cols).drop_duplicates("sample_id")
        runs[(d.compression_method.iloc[0], float(d.compression_level.iloc[0]))] = d
    base = runs.get(("none", 1.0))
    if base is None:
        return None
    out = []
    for (method, level), d in runs.items():
        if method == "none":
            continue
        m = d.merge(base[["sample_id", "rougeL_f1"]], on="sample_id", suffixes=("", "_base"))
        diff = (m.rougeL_f1 - m.rougeL_f1_base).to_numpy()
        n = len(diff)
        mean, se = diff.mean(), diff.std(ddof=1) / math.sqrt(n)
        p = math.erfc(abs(mean / se) / math.sqrt(2)) if se > 0 else 1.0
        out.append({"name": NAMES.get(method, method), "level": level, "n": n,
                    "rougeL": r(m.rougeL_f1.mean()), "base": r(m.rougeL_f1_base.mean()),
                    "delta": r(mean), "ci_lo": r(mean - 1.96 * se), "ci_hi": r(mean + 1.96 * se),
                    "p": r(p, 6), "token_reduction": r(m.token_reduction_pct.mean(), 1)})
    out.sort(key=lambda x: -x["delta"])
    return {"baseline": {"n": len(base), "rougeL": r(base.rougeL_f1.mean())}, "rows": out}


def locomo(prefix):
    rows = []
    for s, label in [("full", "Full history"), ("relevance_aware", "Relevance-aware"),
                     ("hybrid_scoring", "Hybrid"), ("sliding_window", "Sliding window")]:
        d = pd.read_csv(os.path.join(R, f"{prefix}_{s}.csv"))
        rows.append({"strategy": label, "n": len(d), "f1": r(d.f1.mean()), "em": r(d.em.mean()),
                     "answer_in_response": r(d.answer_in_response.mean()),
                     "tokens": int(round(d.total_tokens.mean())), "cost": r(d.cost_usd.sum())})
    return rows


def encoder_stage():
    d = pd.read_csv(os.path.join(R, "cnn_encoder_cnn_full_summary.csv"))
    return [{"name": NAMES.get("selective_" + v if v != "lead" else v, v.title()) if v != "full" else "Full text",
             "level": float(l), "n": int(n), "token_reduction": r(t, 1), "rougeL_recall": r(rl, 3)}
            for v, l, n, t, rl in zip(d.variant, d.level, d.n, d["token_reduction_%"], d.rougeL_recall)]


data = {
    "generated": date.today().isoformat(),
    "squad": {"groq": squad(os.path.join(R, "full_results_summary.csv")),
              "openai": squad(os.path.join(R, "openai_full_results_summary.csv"))},
    "cnn_e2e": {"groq": cnn_e2e(False), "openai": cnn_e2e(True)},
    "cnn_encoder": encoder_stage(),
    "locomo": {"groq": locomo("locomo_live_groq"), "openai": locomo("locomo_openai")},
}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=1)
print("wrote", OUT)
for b in ("groq", "openai"):
    print(b, "CNN e2e baseline n =", data["cnn_e2e"][b]["baseline"]["n"])
    for x in data["cnn_e2e"][b]["rows"]:
        print(f"  {x['name']:14s} {x['level']} n={x['n']:6d} delta={x['delta']:+.4f} "
              f"[{x['ci_lo']:+.4f},{x['ci_hi']:+.4f}] p={x['p']} tok-{x['token_reduction']}%")