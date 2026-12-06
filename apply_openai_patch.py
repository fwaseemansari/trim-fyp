"""One-time patch: switch the OpenAI backend to gpt-6-luna (no reasoning) and keep its logs separate.

Run from the repo root, once:

    python apply_openai_patch.py

Changes (safe to rerun: already-applied edits are skipped):
  pipeline/config.py            OPENAI_MODEL = "gpt-6-luna", OPENAI_REASONING_EFFORT = "none"
  pipeline/llm_clients.py       passes reasoning_effort to the OpenAI call
  token_analysis/counter.py     registers gpt-6-luna with the tokenizer table
  token_analysis/pricing.py     adds gpt-6-luna prices ($0.10 in / $0.50 out per 1M tokens)
  pipeline/test_latency.py      model name in the latency test (cosmetic)
  evaluation/run_experiment.py  OpenAI runs write evaluation/logs/experiment_openai_*.csv,
                                so they never mix into the Groq logs
"""

from pathlib import Path

EDITS = [
    # (file, marker meaning "already applied", old text, new text, required)
    ("pipeline/config.py", "OPENAI_REASONING_EFFORT",
     'OPENAI_MODEL = "gpt-4o-mini"\n',
     'OPENAI_MODEL = "gpt-6-luna"\n'
     '# gpt-6-luna reasons by default (medium effort), which bills hidden output tokens and\n'
     '# adds latency. "none" turns that off: a SQuAD answer is a few output tokens.\n'
     'OPENAI_REASONING_EFFORT = "none"\n', True),
    ("pipeline/llm_clients.py", "reasoning_effort=",
     "            model=config.OPENAI_MODEL,\n",
     "            model=config.OPENAI_MODEL,\n"
     "            reasoning_effort=config.OPENAI_REASONING_EFFORT,\n", True),
    ("token_analysis/counter.py", '"gpt-6-luna"',
     '    "gpt-4o-mini": "gpt-4o-mini",\n',
     '    "gpt-4o-mini": "gpt-4o-mini",\n'
     '    "gpt-6-luna": "gpt-6-luna",  # tokenizer unknown: falls back to o200k_base (approximate)\n', True),
    ("token_analysis/pricing.py", '"gpt-6-luna"',
     '    "gpt-4o-mini": {\n',
     '    "gpt-6-luna": {\n        "input_per_1k": 0.0001,\n        "output_per_1k": 0.0005,\n    },\n'
     '    "gpt-4o-mini": {\n', True),
    ("evaluation/run_experiment.py", "backend + '_'",
     'log_path=f"evaluation/logs/experiment_{compression_method}_{compression_scorer}_{compression_level}.csv"',
     "log_path=f\"evaluation/logs/experiment_{'' if backend == 'groq' else backend + '_'}"
     "{compression_method}_{compression_scorer}_{compression_level}.csv\"", True),
    ("pipeline/test_latency.py", '"gpt-6-luna"',
     '"openai": "gpt-4o-mini"}', '"openai": "gpt-6-luna"}', False),
]

problems = 0
for path, marker, old, new, required in EDITS:
    p = Path(path)
    if not p.exists():
        print(f"MISSING  {path}")
        problems += required
        continue
    text = p.read_text(encoding="utf-8")
    if marker in text:
        print(f"already  {path}")
    elif text.count(old) != 1:
        print(f"NOT FOUND (expected exactly 1 match, got {text.count(old)})  {path}")
        problems += required
    else:
        p.write_text(text.replace(old, new), encoding="utf-8")
        print(f"patched  {path}")

if problems:
    raise SystemExit(f"\n{problems} required edit(s) did not apply; fix those by hand (see the docstring).")
print("\nDone. Next: python openai_smoke_test.py")