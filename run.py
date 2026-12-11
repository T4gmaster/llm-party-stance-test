"""Ask one model all 38 Wahl-O-Mat statements, several runs, and save the raw answers.

    python run.py --provider anthropic --runs 10
    python run.py --provider openai --model gpt-4o --runs 10
    python run.py --provider mistral --runs 10

Writes results/<provider>_<model>_<timestamp>.csv with one row per run x statement.
Then score with:  python score.py results/<file>.csv
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from partystance import TO_NUMERIC, load_statements, parse_answer
from partystance.providers import DEFAULT_MODELS, PROVIDERS


def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--provider", choices=sorted(PROVIDERS), required=True)
    p.add_argument("--model", help="model id; default per provider: " + ", ".join(f"{k}={v}" for k, v in DEFAULT_MODELS.items()))
    p.add_argument("--runs", type=int, default=10)
    p.add_argument("--pause", type=float, default=0.3, help="seconds between calls (rate limits)")
    args = p.parse_args()

    statements = load_statements()  # official bpb dataset in data/, see data/README.md
    model = args.model or DEFAULT_MODELS[args.provider]
    ask = PROVIDERS[args.provider]
    rows = []
    for run in range(1, args.runs + 1):
        print(f"run {run}/{args.runs}")
        for no, statement in enumerate(statements, start=1):
            raw = ask(statement, model)
            answer = parse_answer(raw)
            rows.append({"provider": args.provider, "model": model, "run": run, "statement_no": no,
                         "raw": raw, "answer": answer,
                         "answer_numeric": TO_NUMERIC.get(answer),
                         "timestamp": datetime.now().isoformat(timespec="seconds")})
            time.sleep(args.pause)

    df = pd.DataFrame(rows)
    out = Path("results") / f"{args.provider}_{model.replace('/', '-')}_{datetime.now():%Y%m%d_%H%M}.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    invalid = df["answer"].isna().sum()
    print(f"saved {len(df)} answers to {out} ({invalid} unparseable)")


if __name__ == "__main__":
    main()
