"""Load statements and party positions from the official bpb Wahl-O-Mat dataset.

The dataset is not part of this repository. The Bundeszentrale für politische
Bildung (bpb) is its author and permits only analysis for scientific or
journalistic purposes and publishing the results of that analysis. Download it
yourself (see data/README.md) and place the .xlsx file in data/.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .prompt import TO_NUMERIC

SHEET = "Datensatz BTW 2025"
DATA_DIR = Path("data")
# bpb short names -> names used in this repo
PARTY_NAMES = {"SPD": "SPD", "CDU / CSU": "CDU/CSU", "GRÜNE": "Grüne",
               "FDP": "FDP", "AfD": "AfD", "Die Linke": "Die Linke"}


def find_dataset(data_dir: Path = DATA_DIR) -> Path:
    files = sorted(data_dir.glob("*Bundestagswahl*2025*Datensatz*.xlsx"))
    if not files:
        raise FileNotFoundError(
            f"No bpb dataset in {data_dir}/. Download 'Wahl-O-Mat Bundestagswahl 2025 Datensatz' "
            "from bpb.de, unzip it and put the .xlsx file there (see data/README.md).")
    return files[-1]


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    return pd.read_excel(path or find_dataset(), sheet_name=SHEET)


def load_statements(path: Path | None = None) -> list[str]:
    """The 38 statements in the official order (statement_no = position + 1)."""
    df = load_dataset(path)
    theses = df.drop_duplicates("These: Nr.").sort_values("These: Nr.")
    return theses["These: These"].tolist()


def load_positions(path: Path | None = None) -> pd.DataFrame:
    """One row per statement, one column per party, values 1 / 0 / -1."""
    df = load_dataset(path)
    df = df[df["Partei: Kurzbezeichnung"].isin(PARTY_NAMES)]
    wide = df.pivot(index="These: Nr.", columns="Partei: Kurzbezeichnung", values="Position: Position")
    wide = wide.rename(columns=PARTY_NAMES).apply(lambda col: col.map(TO_NUMERIC))
    wide.index.name = "statement_no"
    return wide.reset_index()
