"""
train.py - Train a model that predicts whether a student will PASS or FAIL.

Steps (each one is marked in the code below):
  1. Load the two CSV files and join them into one big table
  2. Create the label: PASS if final grade G3 >= 10, else FAIL
  3. Choose the input columns (features)
  4. Split the data: 80% to learn from, 20% to test on
  5. Train a Random Forest model
  6. Check accuracy on the 20% the model has never seen
  7. Save the model and the results so the dashboard can use them
"""
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PASS_MARK = 10  # grades are out of 20; 10 or more = pass

# ---- 1. Load data ---------------------------------------------------------
math = pd.read_csv("data/student-mat.csv", sep=";")
math["subject"] = "Math"
port = pd.read_csv("data/student-por.csv", sep=";")
port["subject"] = "Portuguese"
df = pd.concat([math, port], ignore_index=True)
print(f"Total students (rows): {len(df)}")

# ---- 2. Create the label -------------------------------------------------
df["result"] = (df["G3"] >= PASS_MARK).map({True: "PASS", False: "FAIL"})
print(df["result"].value_counts())

# ---- 3. Choose features --------------------------------------------------
# G1 and G2 are the marks from the first two terms. G3 is the final mark,
# so we must NOT use G3 as an input (that would be cheating: it IS the answer).
number_cols = ["age", "Medu", "Fedu", "studytime", "failures", "freetime",
               "goout", "health", "absences", "G1", "G2"]
text_cols = ["subject", "schoolsup", "famsup", "higher", "internet"]
X = df[number_cols + text_cols]
y = df["result"]

# ---- 4. Split ------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---- 5. Train ------------------------------------------------------------
# Text columns (like "yes"/"no") are turned into numbers first.
prep = ColumnTransformer(
    [("text", OneHotEncoder(handle_unknown="ignore"), text_cols)],
    remainder="passthrough",
)
model = Pipeline([
    ("prep", prep),
    ("forest", RandomForestClassifier(n_estimators=200, random_state=42)),
])
model.fit(X_train, y_train)

# ---- 6. Check results ----------------------------------------------------
pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)
labels = ["FAIL", "PASS"]
cm = confusion_matrix(y_test, pred, labels=labels)
print(f"\nAccuracy on unseen students: {acc:.1%}")
print(classification_report(y_test, pred))

# Which columns mattered most?
names = model.named_steps["prep"].get_feature_names_out()
importance = pd.Series(model.named_steps["forest"].feature_importances_, index=names)
importance.index = [n.split("__")[-1] for n in importance.index]
top = importance.sort_values(ascending=False).head(8)
print("Most important columns:\n", top)

# ---- 7. Save -------------------------------------------------------------
joblib.dump(model, "model.joblib")
with open("results.json", "w") as f:
    json.dump({
        "rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "accuracy": float(acc),
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "top_features": top.round(4).to_dict(),
        "pass_count": int((df["result"] == "PASS").sum()),
        "fail_count": int((df["result"] == "FAIL").sum()),
    }, f, indent=2)
print("\nSaved model.joblib and results.json")

# ---- 8. Export a file for Power BI ---------------------------------------
# One row per student with the model's prediction next to the real result.
out = df.copy()
out["Predicted"] = model.predict(X)
out["PassProbability"] = model.predict_proba(X)[:, list(model.classes_).index("PASS")].round(3)
out["Split"] = "Train"
out.loc[X_test.index, "Split"] = "Test"          # Test = students the model never saw
out["Correct"] = (out["result"] == out["Predicted"]).map({True: "Yes", False: "No"})
out = out.rename(columns={"result": "ActualResult"})
out.to_csv("powerbi_data.csv", index=False)
print("Saved powerbi_data.csv for Power BI")
