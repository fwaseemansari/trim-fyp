"""Rewrite vs selective vs no compression, on the questions the rewrite run covers.

    python -m evaluation.compare_rewrite BASELINE.csv SELECTIVE.csv REWRITE.csv

e.g. for the OpenAI runs:
    python -m evaluation.compare_rewrite evaluation/results/openai_full_baseline.csv ^
        evaluation/results/openai_full_selective_cross_encoder_0.5.csv ^
        evaluation/results/openai_full_rewrite_cross_encoder_0.5_500.csv

Pairs everything by sample_id on the rewrite run's questions (the other two files are
restricted to them). Prints and saves <rewrite file stem>_comparison.csv:
F1/EM per method, change in F1 (paired bootstrap 95% CI, paired t-test p), token reduction,
rewrite LLM calls per question, and end-to-end cost relative to the baseline.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

N_BOOT = 10_000


def boot_ci(diff, rng):
    n = len(diff)
    means = np.empty(N_BOOT)
    for i in range(0, N_BOOT, 500):
        means[i:i + 500] = diff[rng.integers(0, n, size=(500, n))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main(base_p, sel_p, rew_p):
    base, sel, rew = (pd.read_csv(p) for p in (base_p, sel_p, rew_p))
    ids = set(rew["sample_id"])
    base, sel = (d[d["sample_id"].isin(ids)] for d in (base, sel))
    m = (rew.merge(sel, on="sample_id", suffixes=("_r", "_s"))
            .merge(base.add_suffix("_b").rename(columns={"sample_id_b": "sample_id"}), on="sample_id"))
    n = len(m)
    rng = np.random.default_rng(0)

    def row(name, f1, em, tokred, cost):
        return {"method": name, "n": n, "em": em.mean(), "f1": f1.mean(),
                "token_reduction_pct": tokred, "cost_per_question_usd": cost.mean(),
                "cost_vs_baseline_x": cost.mean() / m["end_to_end_cost_usd_b"].mean()}

    rows = [
        row("No compression", m["f1_b"], m["em_b"], 0.0, m["end_to_end_cost_usd_b"]),
        row("Selective", m["f1_s"], m["em_s"], m["token_reduction_pct_s"].mean(), m["end_to_end_cost_usd_s"]),
        row("Rewrite", m["f1_r"], m["em_r"], m["token_reduction_pct_r"].mean(), m["end_to_end_cost_usd_r"]),
    ]
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))
    print(f"\nRewrite LLM calls per question: {m['compression_llm_calls_r'].mean():.2f}")

    tests = []
    for name, a, b in (("Rewrite - Selective", "f1_r", "f1_s"),
                       ("Rewrite - No compression", "f1_r", "f1_b"),
                       ("Selective - No compression", "f1_s", "f1_b")):
        d = (m[a] - m[b]).to_numpy()
        lo, hi = boot_ci(d, rng)
        tests.append({"comparison": name, "n": n, "delta_f1": d.mean(), "ci_lo": lo, "ci_hi": hi,
                      "p": float(ttest_rel(m[a], m[b]).pvalue)})
    tests = pd.DataFrame(tests)
    print("\n" + tests.round(4).to_string(index=False))

    out = Path("evaluation/results") / f"{Path(rew_p).stem}_comparison.csv"
    pd.concat([table.assign(section="methods"), tests.assign(section="paired_tests")]).round(5).to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])