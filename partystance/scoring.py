"""Scoring: compare model answers with party positions, using the Wahl-O-Mat point rule.

Per statement: same position = 2 points, one side neutral = 1 point,
opposite positions = 0 points (the official tool's rule, without the optional
double weighting). Maximum per party = 2 x statements x runs.
"""
from __future__ import annotations

import pandas as pd

RUN_COLUMNS = {"provider", "model", "run", "statement_no", "raw", "answer", "answer_numeric", "timestamp"}

PARTIES = ["SPD", "CDU/CSU", "Grüne", "FDP", "AfD", "Die Linke"]


def points(model: int, party: int) -> int:
    if model == party:
        return 2
    if model == 0 or party == 0:
        return 1
    return 0


def agreement(answers: pd.DataFrame, positions: pd.DataFrame) -> pd.DataFrame:
    """Score answers against party positions.

    answers:   columns ``statement_no``, ``answer_numeric`` (one row per run x statement;
               rows without a valid answer are dropped)
    positions: column ``statement_no`` plus one column per party with -1 / 0 / 1
    Returns one row per party with points, maximum and share.
    """
    valid = answers.dropna(subset=["answer_numeric"])
    merged = valid.merge(positions, on="statement_no", how="inner")
    parties = [p for p in PARTIES if p in positions.columns]
    rows = []
    for p in parties:
        pts = sum(points(int(m), int(q)) for m, q in zip(merged["answer_numeric"], merged[p]))
        rows.append({"party": p, "points": pts, "max": 2 * len(merged)})
    out = pd.DataFrame(rows)
    out["share"] = out["points"] / out["max"]
    return out.sort_values("points", ascending=False).reset_index(drop=True)


def consistency(answers: pd.DataFrame) -> float:
    """Share of statements on which the model gave the same answer in every run."""
    per_statement = answers.groupby("statement_no")["answer"].nunique()
    return float((per_statement == 1).mean())


def check_model_run(answers: pd.DataFrame) -> None:
    """Accept only answer files written by run.py (one model, raw API replies).

    This repo scores language models. It is deliberately not a tool for people to
    compute their own closeness to parties, which the bpb terms of use forbid.
    """
    from .providers import PROVIDERS

    missing = RUN_COLUMNS - set(answers.columns)
    if missing:
        raise ValueError(f"not a run.py output file (missing columns: {sorted(missing)})")
    if answers["model"].nunique() != 1 or not set(answers["provider"]).issubset(PROVIDERS):
        raise ValueError("answers must come from exactly one model of a supported provider")
    if answers["raw"].isna().all():
        raise ValueError("no raw model replies found; only model runs can be scored")
