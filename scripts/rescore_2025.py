"""Recompute the 2025 party scores from the per-statement answer counts and the
official bpb dataset (v1.02 in data/), and write results/summary_2025-02.csv.

    python scripts/rescore_2025.py
"""
import pandas as pd

from partystance import load_positions, points

MODELS = [("mistral", "Mistral Large", "mistral-large-latest"),
          ("gpt4o", "GPT-4o", "gpt-4o-2024-11-20")]
ANSWERS = [("agree", 1), ("neutral", 0), ("disagree", -1)]

counts = pd.read_csv("results/answers_per_statement_2025-02.csv").set_index("statement_no")
positions = load_positions().set_index("statement_no")
runs = 10

rows = []
for key, label, version in MODELS:
    for party in positions.columns:
        pts = sum(counts.loc[n, f"{key}_{a}"] * points(x, positions.loc[n, party])
                  for n in positions.index for a, x in ANSWERS)
        rows.append({"model": label, "model_version": version, "date": "2025-02-11",
                     "runs": runs, "statements": len(positions), "party": party,
                     "points": int(pts), "max": 2 * runs * len(positions),
                     "positions": "bpb dataset v1.02"})
out = pd.DataFrame(rows).sort_values(["model", "points"], ascending=[False, False])
out.to_csv("results/summary_2025-02.csv", index=False)
print(out.to_string(index=False))
