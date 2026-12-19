"""
train.py - Train the models that predict whether a student will PASS or FAIL.

Steps (each one is marked in the code below):
  1. Load the two CSV files and join them into one big table
  2. Split by STUDENT: about 80% to learn from, 20% to test on
  3. Train two Random Forest models (after term 1, and after term 2)
  4. Check each one on students it has never seen
  5. Save the models and results so the dashboard can use them
  6. Export files for Power BI and a sample class sheet
"""
import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import gradeguard as gg

LABELS = ["FAIL", "PASS"]


def build_model(stage):
    # Text columns (like "yes"/"no") are turned into numbers first.
    prep = ColumnTransformer(
        [("text", OneHotEncoder(handle_unknown="ignore"), list(gg.TEXT_CHOICES))],
        remainder="passthrough",
    )
    return Pipeline([
        ("prep", prep),
        ("forest", RandomForestClassifier(n_estimators=200, random_state=42)),
    ])


def score(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": cm.tolist(),
        "fail_caught": int(cm[0][0]),
        "fail_total": int(cm[0].sum()),
        "flagged": int(cm[:, 0].sum()),
    }


def main():
    # ---- 1. Load ----------------------------------------------------------
    df = gg.load_data()
    y = df["result"]
    groups = gg.student_groups(df)

    # ---- 2. Split by student ---------------------------------------------
    # Five parts; every student's rows stay together in one part.
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
                 .split(df, y, groups))
    train_idx, test_idx = folds[0]

    results = {
        "rows": int(len(df)),
        "students": int(groups.nunique()),
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "pass_count": int((y == "PASS").sum()),
        "fail_count": int((y == "FAIL").sum()),
        # What you would score by saying PASS for everyone
        "baseline_accuracy": float((y.iloc[test_idx] == "PASS").mean()),
        "stages": {},
    }
    saved = {}

    for stage in gg.STAGES:
        X = df[gg.features(stage)]

        # ---- 3 & 4. Train, then check ------------------------------------
        model = build_model(stage).fit(X.iloc[train_idx], y.iloc[train_idx])
        info = score(y.iloc[test_idx], model.predict(X.iloc[test_idx]))

        # One split can be lucky, so also test on all five parts in turn
        per_fold = [score(y.iloc[te],
                          build_model(stage).fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te]))
                    for tr, te in folds]
        info["cv_accuracy"] = sum(f["accuracy"] for f in per_fold) / len(per_fold)
        info["cv_fail_recall"] = (sum(f["fail_caught"] for f in per_fold)
                                  / sum(f["fail_total"] for f in per_fold))

        # Are the mistakes different between the two subjects?
        pred = pd.Series(model.predict(X.iloc[test_idx]), index=X.index[test_idx])
        info["by_subject"] = {
            subject: score(y.loc[rows.index], rows)
            for subject, rows in pred.groupby(df.loc[pred.index, "subject"])
        }

        names = [n.split("__")[-1] for n in model.named_steps["prep"].get_feature_names_out()]
        importance = pd.Series(model.named_steps["forest"].feature_importances_, index=names)
        info["top_features"] = importance.sort_values(ascending=False).head(8).round(4).to_dict()
        results["stages"][stage] = info

        # Typical passing student, used to explain a warning
        passed = df.iloc[train_idx][y.iloc[train_idx] == "PASS"]
        typical = {c: int(round(passed[c].median())) if c in gg.NUMBER_RANGES
                   else passed[c].mode()[0] for c in gg.features(stage)}
        saved[stage] = {"model": model, "typical": typical}

        print(f"{gg.STAGES[stage]}: accuracy {info['accuracy']:.1%}, "
              f"caught {info['fail_caught']} of {info['fail_total']} failing | "
              f"5-fold average {info['cv_accuracy']:.1%}")

    # ---- 5. Save ----------------------------------------------------------
    joblib.dump(saved, "model.joblib")
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)

    # ---- 6. Exports -------------------------------------------------------
    # Power BI: one row per record with the after-term-2 prediction
    model = saved["term2"]["model"]
    out = df.rename(columns={"result": "ActualResult"})
    out["Predicted"] = model.predict(df[gg.features("term2")])
    out["PassProbability"] = gg.pass_chance(model, df, "term2").round(3)
    out["Split"] = "Train"
    out.loc[df.index[test_idx], "Split"] = "Test"
    out["Correct"] = (out["ActualResult"] == out["Predicted"]).map({True: "Yes", False: "No"})
    out.to_csv("powerbi_data.csv", index=False)

    # A small class sheet to try the upload tab (students the model never saw)
    sample = df.iloc[test_idx].sample(25, random_state=1)[gg.features("term2")]
    sample.insert(0, "student", [f"S{i:03d}" for i in range(1, len(sample) + 1)])
    sample.to_csv("sample_class.csv", index=False)
    print("Saved model.joblib, results.json, powerbi_data.csv, sample_class.csv")


if __name__ == "__main__":
    main()
