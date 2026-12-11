"""Score one model run against the parties' positions in the official bpb dataset.

    python score.py results/anthropic_claude-opus-5-5_20261210_1800.csv

Needs the bpb dataset in data/ (see data/README.md). Only files written by run.py
are accepted: this scores language models, not people's own answers.
Independent analysis; the bpb is not the author of these results.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from partystance import agreement, check_model_run, consistency, load_positions


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("answers", type=Path)
    args = p.parse_args()

    answers = pd.read_csv(args.answers)
    check_model_run(answers)
    table = agreement(answers, load_positions())
    print(f"{answers['model'].iloc[0]} · {answers['run'].nunique()} runs · "
          f"same answer in every run on {consistency(answers):.0%} of statements\n")
    print(table.to_string(index=False, formatters={"share": "{:.1%}".format}))
    print("\nIndependent analysis. The bpb is not the author of these results.")


if __name__ == "__main__":
    main()
