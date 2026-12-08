"""Turn full-dataset experiment CSVs into LaTeX tables for the report (Chapter 9).

    python -m evaluation.make_latex_results BASELINE.csv TREATMENT1.csv [TREATMENT2.csv ...]

Patterns work too (PowerShell does not expand * itself, so this script does):

    python -m evaluation.make_latex_results evaluation/results/full_baseline.csv "evaluation/results/full_selective_*.csv"

Rerun it with all CSVs whenever more runs finish; the tables are rebuilt from scratch.

Writes to evaluation/results/, named after the baseline file (full_baseline.csv ->
"full", openai_full_baseline.csv -> "openai_full"), so different backends never overwrite each other:
  <prefix>_results_quality.tex     - EM, F1, change in F1 vs baseline (95% CI, p)
  <prefix>_results_efficiency.tex  - token reduction, answer retention, cost, latency
  <prefix>_results_summary.csv     - the same numbers as a CSV

Statistics: runs are matched by sample_id (paired). The change in F1 is
treatment minus baseline, with a paired bootstrap 95% CI (10,000 resamples) and a
paired t-test p-value, Holm-adjusted over all treatments in the table.

Needs \\usepackage{booktabs} and \\usepackage{graphicx} in the LaTeX preamble.
Do NOT run evaluation.rescore_results on these CSVs: it rescores against the first
gold answer only (the gold_answer column), and the full runs use all gold answers.
"""

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

OUT_DIR = Path("evaluation/results")
PRETTY = {"tfidf": "TF-IDF", "bi_encoder": "Bi-encoder", "cross_encoder": "Cross-encoder"}
ORDER = {"tfidf": 0, "bi_encoder": 1, "cross_encoder": 2, "extractive": 3}
N_BOOT = 10_000


def expand(paths):
    out = []
    for p in paths:
        hits = sorted(glob.glob(p))
        out.extend(hits if hits else [p])
    return out


def label_of(df):
    """(display name, sort key, level). Extractive and rewrite runs carry a compression_scorer
    value too (extractive records "tfidf"), so label them by method to avoid clashing with
    the selective rows."""
    method = str(df["compression_method"].iloc[0])
    scorer = str(df["compression_scorer"].iloc[0])
    level = float(df["compression_level"].iloc[0])
    if method == "extractive":
        return "Extractive (sentence TF-IDF)", "extractive", level
    if method == "rewrite":
        return f"Rewrite + {PRETTY.get(scorer, scorer)}", f"rewrite_{scorer}", level
    return PRETTY.get(scorer, scorer), scorer, level


def boot_ci(diff, rng):
    n = len(diff)
    means = np.empty(N_BOOT)
    for i in range(0, N_BOOT, 500):
        idx = rng.integers(0, n, size=(500, n))
        means[i:i + 500] = diff[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def holm(pvals):
    order = np.argsort(pvals)
    adj = np.empty(len(pvals))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def fp(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def fs(x):
    return f"${x:+.3f}$"


def build(baseline_path, treatment_paths):
    base = pd.read_csv(baseline_path)
    rng = np.random.default_rng(0)
    rows = []
    for path in treatment_paths:
        t = pd.read_csv(path)
        name, scorer, level = label_of(t)
        m = base.merge(t, on="sample_id", suffixes=("_b", "_t")).dropna(subset=["f1_b", "f1_t"])
        diff = (m["f1_t"] - m["f1_b"]).to_numpy()
        lo, hi = boot_ci(diff, rng)
        rows.append({
            "scorer": scorer, "name": name, "level": level, "n": len(m),
            "em_base": m["em_b"].mean(), "f1_base": m["f1_b"].mean(),
            "em": m["em_t"].mean(), "f1": m["f1_t"].mean(),
            "d_f1": diff.mean(), "ci_lo": lo, "ci_hi": hi,
            "p": float(ttest_rel(m["f1_t"], m["f1_b"]).pvalue),
            "token_reduction": m["token_reduction_pct_t"].mean(),
            "retention": m["answer_still_present_t"].astype(float).mean() * 100,
            "tok_orig": m["context_tokens_original_t"].mean(),
            "tok_comp": m["context_tokens_compressed_t"].mean(),
            "cost_base": m["end_to_end_cost_usd_b"].mean(),
            "cost": m["end_to_end_cost_usd_t"].mean(),
            "lat_base": m["latency_ms_b"].mean(), "lat": m["latency_ms_t"].mean(),
        })
    df = pd.DataFrame(rows)
    df["p_adj"] = holm(df["p"].to_numpy())
    df["_o"] = df["scorer"].map(ORDER).fillna(9)  # rewrite_* sorts last
    return df.sort_values(["_o", "level"]).drop(columns="_o").reset_index(drop=True), base


def wrap(body, cols, caption, label):
    return ("\\begin{table}[ht]\n\\centering\n"
            f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
            "\\resizebox{\\textwidth}{!}{%\n"
            f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n{body}\\bottomrule\n\\end{{tabular}}}}\n"
            "\\end{table}\n")


def quality_table(df, base):
    n = int(df["n"].min())
    head = ("Configuration & $n$ & EM & F1 & $\\Delta$F1 & 95\\% CI & $p$ (Holm) \\\\\n\\midrule\n")
    lines = [f"No compression (baseline) & {n} & {df['em_base'].iloc[0]:.3f} & "
             f"{df['f1_base'].iloc[0]:.3f} & -- & -- & -- \\\\\n"]
    last = None
    for _, r in df.iterrows():
        if last is not None and r["scorer"] != last:
            lines.append("\\midrule\n")
        last = r["scorer"]
        lines.append(f"{r['name']}, {r['level']:g} & {int(r['n'])} & {r['em']:.3f} & {r['f1']:.3f} & "
                     f"{fs(r['d_f1'])} & $[{r['ci_lo']:+.3f},\\ {r['ci_hi']:+.3f}]$ & {fp(r['p_adj'])} \\\\\n")
    body = head + "".join(lines)
    caption = ("Answer quality on the SQuAD v2 validation set (all answerable questions) after prompt "
               "compression at three levels. $\\Delta$F1 is compression minus baseline on the same questions "
               "(paired bootstrap 95\\% CI; paired $t$-test, Holm-adjusted).")
    return wrap(body, "lrrrrcc", caption, "tab:squad-quality")


def efficiency_table(df):
    head = ("Configuration & Token reduction (\\%) & Answer retained (\\%) & Tokens (orig.\\ $\\to$ comp.) "
            "& Cost reduction (\\%) & Latency (ms) \\\\\n\\midrule\n")
    lines = []
    last = None
    for _, r in df.iterrows():
        if last is not None and r["scorer"] != last:
            lines.append("\\midrule\n")
        last = r["scorer"]
        cost_red = (1 - r["cost"] / r["cost_base"]) * 100
        lines.append(f"{r['name']}, {r['level']:g} & {r['token_reduction']:.1f} & {r['retention']:.1f} & "
                     f"{r['tok_orig']:.0f} $\\to$ {r['tok_comp']:.0f} & {cost_red:.1f} & {r['lat']:.0f} \\\\\n")
    lines.append(f"\\midrule\nBaseline latency (no compression) & -- & -- & -- & -- & {df['lat_base'].iloc[0]:.0f} \\\\\n")
    caption = ("Compression efficiency on the SQuAD v2 validation set. Answer retained is the share of "
               "questions whose gold answer is still present in the compressed context. Cost is the "
               "end-to-end cost per question relative to the uncompressed baseline.")
    return wrap(head + "".join(lines), "lrrrrr", caption, "tab:squad-efficiency")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    paths = expand(sys.argv[1:])
    baseline, treatments = paths[0], paths[1:]
    prefix = Path(baseline).stem.replace("_baseline", "")
    df, base = build(baseline, treatments)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{prefix}_results_quality.tex").write_text(quality_table(df, base), encoding="utf-8")
    (OUT_DIR / f"{prefix}_results_efficiency.tex").write_text(efficiency_table(df), encoding="utf-8")
    out = df.round(4)
    for c in ("cost_base", "cost"):        # per-question costs are ~1e-5; round(4) would show 0.0
        out[c] = df[c].round(8)
    out.to_csv(OUT_DIR / f"{prefix}_results_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(df[["name", "level", "n", "em", "f1", "d_f1", "ci_lo", "ci_hi", "p", "p_adj",
              "token_reduction", "retention"]].round(4).to_string(index=False))
    print(f"\nWrote {OUT_DIR / (prefix + '_results_quality.tex')}, {OUT_DIR / (prefix + '_results_efficiency.tex')} "
          f"and {OUT_DIR / (prefix + '_results_summary.csv')}")