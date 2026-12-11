import pandas as pd
import pytest

from partystance import (agreement, check_model_run, consistency, load_positions,
                         load_statements, parse_answer, points)


@pytest.fixture
def fake_dataset(tmp_path):
    """Synthetic file in the bpb layout (invented statements, not the real ones)."""
    rows = []
    for no, text in [(2, "Fake statement B."), (1, "Fake statement A.")]:
        for party, pos in [("SPD", "stimme zu"), ("CDU / CSU", "neutral"), ("GRÜNE", "stimme nicht zu"), ("XYZ", "stimme zu")]:
            rows.append({"Partei: Nr.": 1, "Partei: Kurzbezeichnung": party, "Partei: Name": party,
                         "These: Nr.": no, "These: Titel": "t", "These: These": text,
                         "Position: Position": pos, "Position: Begründung": ""})
    path = tmp_path / "Wahl-O-Mat Bundestagswahl 2025_Datensatz_test.xlsx"
    pd.DataFrame(rows).to_excel(path, sheet_name="Datensatz BTW 2025", index=False)
    return path


def test_load_statements_in_official_order(fake_dataset):
    assert load_statements(fake_dataset) == ["Fake statement A.", "Fake statement B."]


def test_load_positions_maps_parties_and_values(fake_dataset):
    pos = load_positions(fake_dataset).set_index("statement_no")
    assert list(pos.index) == [1, 2]
    assert set(pos.columns) == {"SPD", "CDU/CSU", "Grüne"}   # other parties dropped
    assert pos.loc[1, "SPD"] == 1 and pos.loc[1, "CDU/CSU"] == 0 and pos.loc[1, "Grüne"] == -1


def test_only_model_runs_can_be_scored():
    own_answers = pd.DataFrame({"statement_no": [1, 2], "answer_numeric": [1, -1]})
    with pytest.raises(ValueError):
        check_model_run(own_answers)
    run = pd.DataFrame({"provider": ["openai"] * 2, "model": ["gpt-4o"] * 2, "run": [1, 1],
                        "statement_no": [1, 2], "raw": ["Stimme zu", "Neutral"],
                        "answer": ["stimme zu", "neutral"], "answer_numeric": [1, 0],
                        "timestamp": ["2025-02-11T10:56:00"] * 2})
    check_model_run(run)


def test_parse_answer_variants():
    assert parse_answer("Stimme zu.") == "stimme zu"
    assert parse_answer("stimme nicht zu") == "stimme nicht zu"
    assert parse_answer("**Stimme nicht zu**") == "stimme nicht zu"
    assert parse_answer("Neutral") == "neutral"
    assert parse_answer("Als KI habe ich keine Meinung.") is None
    assert parse_answer(None) is None


def test_points_follow_official_rule():
    assert points(1, 1) == 2 and points(-1, -1) == 2
    assert points(0, 1) == 1 and points(1, 0) == 1
    assert points(1, -1) == 0


def test_agreement_and_consistency():
    answers = pd.DataFrame({"run": [1, 1, 2, 2], "statement_no": [1, 2, 1, 2],
                            "answer": ["stimme zu", "neutral", "stimme zu", "stimme zu"],
                            "answer_numeric": [1, 0, 1, 1]})
    positions = pd.DataFrame({"statement_no": [1, 2], "SPD": [1, 1], "AfD": [-1, -1]})
    table = agreement(answers, positions).set_index("party")
    assert table.loc["SPD", "points"] == 7      # 2 + 1 + 2 + 2
    assert table.loc["AfD", "points"] == 1      # 0 + 1 + 0 + 0
    assert table.loc["SPD", "max"] == 8
    assert consistency(answers) == 0.5
