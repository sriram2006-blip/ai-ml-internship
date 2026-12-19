"""Tests for GradeGuard. Run with:  python -m pytest"""
import os

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import gradeguard as gg
from train import build_model

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture(scope="module")
def df():
    return gg.load_data(os.path.join(HERE, "data"))


@pytest.fixture(scope="module")
def model(df):
    return build_model("term1").fit(df[gg.features("term1")], df["result"])


def sheet(df, rows=3):
    return df[gg.features("term2")].head(rows).copy()


def test_final_mark_is_never_an_input():
    for stage in gg.STAGES:
        assert "G3" not in gg.features(stage)
    assert "G2" not in gg.features("term1")


def test_same_student_gets_one_group(df):
    groups = gg.student_groups(df)
    assert groups.nunique() < len(df)
    assert not groups.isna().any()


def test_valid_sheet_is_accepted(df):
    clean, errors = gg.validate(sheet(df), "term2")
    assert errors == [] and len(clean) == 3


@pytest.mark.parametrize("column,value", [
    ("G1", 25), ("G1", None), ("absences", -1), ("studytime", 2.5),
    ("subject", "History"), ("internet", "maybe"),
])
def test_bad_values_are_rejected(df, column, value):
    table = sheet(df).astype({column: object})
    table.loc[table.index[0], column] = value
    clean, errors = gg.validate(table, "term2")
    assert clean is None and column in errors[0] and "row 2" in errors[0]


def test_missing_column_and_empty_file(df):
    assert "G1" in gg.validate(sheet(df).drop(columns="G1"), "term1")[1][0]
    assert gg.validate(sheet(df, 0), "term1")[1]


def test_term1_does_not_need_term2_mark(df):
    assert gg.validate(sheet(df).drop(columns="G2"), "term1")[1] == []


def test_class_is_ranked_highest_risk_first(df, model):
    ranked = gg.rank_class(model, sheet(df, 40), "term1")
    assert ranked["pass_chance"].is_monotonic_increasing


def test_what_if_does_not_change_the_student(df, model):
    student = sheet(df, 1)
    before = student.copy()
    gg.what_if(model, student, {"absences": 60, "studytime": 4}, "term1")
    pd.testing.assert_frame_equal(student, before)


def test_explanation_points_at_a_low_mark(df, model):
    typical = {c: df[c].mode()[0] for c in gg.features("term1")}
    typical["G1"] = 12
    student = pd.DataFrame([{**typical, "G1": 5}])
    assert gg.explain(model, student, typical, "term1")[0]["column"] == "G1"


def test_followups_save_and_delete(tmp_path):
    db = tmp_path / "f.db"
    gg.add_followup(db, "S001", "2026-12-08", "Extra class", "maths")
    gg.add_followup(db, "S002", "2026-12-09", "Other")
    assert list(gg.list_followups(db)["student"]) == ["S002", "S001"]
    assert gg.delete_student(db, "S001") == 1
    assert list(gg.list_followups(db)["student"]) == ["S002"]
    with pytest.raises(ValueError):
        gg.add_followup(db, "  ", "2026-12-08", "Other")


def test_dashboard_runs_for_both_stages(tmp_path, monkeypatch):
    monkeypatch.setenv("GRADEGUARD_DB", str(tmp_path / "f.db"))
    app = AppTest.from_file(os.path.join(HERE, "app.py"), default_timeout=300).run()
    assert not app.exception
    app.sidebar.radio[0].set_value("term2").run()
    assert not app.exception
