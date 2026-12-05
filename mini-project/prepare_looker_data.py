"""
prepare_looker_data.py - Make a clean, readable CSV for Looker Studio.
Takes powerbi_data.csv (made by train.py) and adds friendly labels,
grade bands and risk levels so charts are easy to read.
"""
import pandas as pd

df = pd.read_csv("powerbi_data.csv")

edu = {0: "None", 1: "Primary (4th grade)", 2: "5th-9th grade", 3: "Secondary", 4: "Higher education"}
study = {1: "Under 2 hours", 2: "2-5 hours", 3: "5-10 hours", 4: "Over 10 hours"}


def grade_band(g):
    if g >= 16: return "A (16-20)"
    if g >= 14: return "B (14-15)"
    if g >= 12: return "C (12-13)"
    if g >= 10: return "D (10-11)"
    return "F (0-9)"


def risk(p):
    if p < 0.5: return "High risk"
    if p < 0.8: return "Medium risk"
    return "Low risk"


out = pd.DataFrame({
    "Student ID": range(1, len(df) + 1),
    "Subject": df["subject"],
    "Gender": df["sex"].map({"F": "Female", "M": "Male"}),
    "Age": df["age"],
    "Weekly Study Time": df["studytime"].map(study),
    "Study Time Order": df["studytime"],
    "Past Failures": df["failures"],
    "Absences": df["absences"],
    "Term 1 Mark (G1)": df["G1"],
    "Term 2 Mark (G2)": df["G2"],
    "Final Mark (G3)": df["G3"],
    "Grade Band": df["G3"].apply(grade_band),
    "Mother Education": df["Medu"].map(edu),
    "Father Education": df["Fedu"].map(edu),
    "Internet at Home": df["internet"].map({"yes": "Yes", "no": "No"}),
    "Wants Higher Education": df["higher"].map({"yes": "Yes", "no": "No"}),
    "Actual Result": df["ActualResult"],
    "Predicted Result": df["Predicted"],
    "Pass Probability": df["PassProbability"],
    "Risk Level": df["PassProbability"].apply(risk),
    "Data Split": df["Split"].map({"Train": "Training", "Test": "Test (unseen)"}),
    "Prediction Correct": df["Correct"],
})
out.to_csv("looker_data.csv", index=False)
print(out.shape)
print(out.head(3).to_string())
print(out["Grade Band"].value_counts().to_dict())
print(out["Risk Level"].value_counts().to_dict())
