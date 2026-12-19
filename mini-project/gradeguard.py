"""
gradeguard.py - The logic behind the dashboard (no screen code here).

Used by train.py, app.py and the tests.
"""
import sqlite3
from contextlib import closing

import pandas as pd

PASS_MARK = 10  # grades are out of 20; 10 or more = pass

# The two moments when a teacher can ask for a warning
STAGES = {
    "term1": "After term 1 (earlier warning)",
    "term2": "After term 2 (more accurate)",
}

# Allowed range for every number column
NUMBER_RANGES = {
    "age": (15, 22), "Medu": (0, 4), "Fedu": (0, 4), "studytime": (1, 4),
    "failures": (0, 4), "freetime": (1, 5), "goout": (1, 5), "health": (1, 5),
    "absences": (0, 100), "G1": (0, 20), "G2": (0, 20),
}
# Allowed words for every text column
TEXT_CHOICES = {
    "subject": ["Math", "Portuguese"], "schoolsup": ["no", "yes"],
    "famsup": ["no", "yes"], "higher": ["no", "yes"], "internet": ["no", "yes"],
}
# Friendly names used on screen
LABELS = {
    "age": "Age", "Medu": "Mother's education", "Fedu": "Father's education",
    "studytime": "Weekly study time", "failures": "Past class failures",
    "freetime": "Free time", "goout": "Going out with friends", "health": "Health",
    "absences": "Absences", "G1": "Term 1 mark", "G2": "Term 2 mark",
    "subject": "Subject", "schoolsup": "Extra school support",
    "famsup": "Family support", "higher": "Wants higher education",
    "internet": "Internet at home",
}

# The same student can be in both the Math and Portuguese files. The dataset
# has no student ID, so these background columns are used to recognise them.
IDENTITY_COLS = ["school", "sex", "age", "address", "famsize", "Pstatus", "Medu",
                 "Fedu", "Mjob", "Fjob", "reason", "nursery", "internet"]


def features(stage):
    """Input columns for one stage. G3 is the answer, so it is never listed."""
    marks = ["G1"] if stage == "term1" else ["G1", "G2"]
    numbers = [c for c in NUMBER_RANGES if c not in ("G1", "G2")] + marks
    return numbers + list(TEXT_CHOICES)


def load_data(folder="data"):
    math = pd.read_csv(f"{folder}/student-mat.csv", sep=";")
    math["subject"] = "Math"
    port = pd.read_csv(f"{folder}/student-por.csv", sep=";")
    port["subject"] = "Portuguese"
    df = pd.concat([math, port], ignore_index=True)
    df["result"] = (df["G3"] >= PASS_MARK).map({True: "PASS", False: "FAIL"})
    return df


def student_groups(df):
    """One number per real student, so a student is never split across train and test."""
    return df.groupby(IDENTITY_COLS).ngroup()


def validate(table, stage):
    """Check an uploaded class sheet.

    Returns (clean_table, errors). If errors is not empty, do not predict.
    """
    needed = features(stage)
    missing = [c for c in needed if c not in table.columns]
    if missing:
        return None, [f"Missing columns: {', '.join(missing)}"]
    if table.empty:
        return None, ["The file has no students."]

    clean = table.reset_index(drop=True).copy()
    errors = []
    for col in needed:
        if col in NUMBER_RANGES:
            low, high = NUMBER_RANGES[col]
            values = pd.to_numeric(clean[col], errors="coerce")
            bad = values.isna() | (values < low) | (values > high) | (values % 1 != 0)
            rule = f"a whole number from {low} to {high}"
        else:
            choices = TEXT_CHOICES[col]
            lookup = {c.lower(): c for c in choices}
            values = clean[col].astype(str).str.strip().str.lower().map(lookup)
            bad = values.isna()
            rule = " or ".join(choices)
        if bad.any():
            rows = ", ".join(str(i + 2) for i in clean.index[bad][:5])  # +2 = spreadsheet row
            errors.append(f"{col} must be {rule} (check row {rows})")
        clean[col] = values
    if errors:
        return None, errors
    for col in needed:
        if col in NUMBER_RANGES:
            clean[col] = clean[col].astype(int)
    return clean, []


def pass_chance(model, rows, stage):
    """Chance of passing (0 to 1) for every row."""
    column = list(model.classes_).index("PASS")
    return model.predict_proba(rows[features(stage)])[:, column]


def risk_level(chance):
    if chance < 0.5:
        return "High risk"
    if chance < 0.8:
        return "Medium risk"
    return "Low risk"


def rank_class(model, table, stage):
    """Add the estimate to a class sheet, students needing help first."""
    out = table.copy()
    out.insert(0, "pass_chance", pass_chance(model, table, stage).round(3))
    out.insert(1, "risk", out["pass_chance"].apply(risk_level))
    return out.sort_values("pass_chance", kind="stable")


def explain(model, student, typical, stage, top=3):
    """Which inputs pull this student's chance down?

    Each input is swapped, one at a time, for the typical value of a passing
    student. If the chance goes up, that input is a clue (not proof of a cause).
    `student` is a one-row table, `typical` is a dict of column -> value.
    """
    base = pass_chance(model, student, stage)[0]
    clues = []
    for col in features(stage):
        if col == "subject" or student[col].iloc[0] == typical[col]:
            continue
        # Only suggest it if the student is actually worse off than typical
        if col in ("G1", "G2", "studytime") and student[col].iloc[0] > typical[col]:
            continue
        if col in ("failures", "absences") and student[col].iloc[0] < typical[col]:
            continue
        changed = student.copy()
        changed[col] = typical[col]
        gain = pass_chance(model, changed, stage)[0] - base
        if gain >= 0.05:
            clues.append({"column": col, "input": LABELS[col],
                          "student": student[col].iloc[0], "typical": typical[col],
                          "gain": float(gain)})
    return sorted(clues, key=lambda c: -c["gain"])[:top]


def what_if(model, student, changes, stage):
    """Return (chance now, chance after the changes). The input is not modified."""
    changed = student.copy()
    for col, value in changes.items():
        changed[col] = value
    return (float(pass_chance(model, student, stage)[0]),
            float(pass_chance(model, changed, stage)[0]))


# ---------------------------------------------------------------- Follow-ups
def _connect(path):
    con = sqlite3.connect(path)
    con.execute("""CREATE TABLE IF NOT EXISTS followups (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student TEXT NOT NULL, date TEXT NOT NULL,
        action TEXT NOT NULL, note TEXT NOT NULL DEFAULT '')""")
    return con


def add_followup(path, student, date, action, note=""):
    student, action = student.strip(), action.strip()
    if not student or not action:
        raise ValueError("Student reference and action are both required.")
    with closing(_connect(path)) as con, con:
        con.execute("INSERT INTO followups (student, date, action, note) VALUES (?, ?, ?, ?)",
                    (student, str(date), action, note.strip()))


def list_followups(path):
    with closing(_connect(path)) as con:
        return pd.read_sql_query("SELECT * FROM followups ORDER BY date DESC, id DESC", con)


def delete_student(path, student):
    """Remove every record for one student. Returns how many were removed."""
    with closing(_connect(path)) as con, con:
        return con.execute("DELETE FROM followups WHERE student = ?", (student,)).rowcount
