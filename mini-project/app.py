"""
app.py - Streamlit dashboard for the Student Pass/Fail predictor.
Run with:  streamlit run app.py
"""
import json
import os
import subprocess
import sys

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student Pass/Fail Predictor", page_icon="🎓", layout="wide")

# Always work from this file's folder (needed when hosted online)
os.chdir(os.path.dirname(os.path.abspath(__file__)))


@st.cache_resource(show_spinner="Training the model for the first time (about 20 seconds)...")
def load_model_and_results():
    """Load the saved model. If it is missing or was saved by a different
    library version, run train.py to build it again."""
    try:
        return joblib.load("model.joblib"), json.load(open("results.json"))
    except Exception:
        subprocess.run([sys.executable, "train.py"], check=True)
        return joblib.load("model.joblib"), json.load(open("results.json"))


model, results = load_model_and_results()

st.title("🎓 Student Pass / Fail Predictor")
st.caption("AI & ML Internship mini project - Random Forest trained on the UCI Student Performance dataset")

tab1, tab2, tab3 = st.tabs(["📊 Data overview", "✅ Model performance", "🔮 Predict a student"])

# ---------------------------------------------------------------- Tab 1
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Students in dataset", results["rows"])
    c2.metric("Passed", results["pass_count"])
    c3.metric("Failed", results["fail_count"])

    st.subheader("Pass vs Fail")
    st.bar_chart(pd.Series({"PASS": results["pass_count"], "FAIL": results["fail_count"]}))

    st.subheader("What the model looks at most")
    st.bar_chart(pd.Series(results["top_features"]))
    st.caption("G1 and G2 are marks from the first two terms. Earlier marks are the best clue about the final result.")

# ---------------------------------------------------------------- Tab 2
with tab2:
    c1, c2 = st.columns(2)
    c1.metric("Accuracy on unseen students", f"{results['accuracy']:.1%}")
    c2.metric("Trained on / tested on", f"{results['train_rows']} / {results['test_rows']} students")

    st.subheader("Confusion matrix")
    cm = pd.DataFrame(
        results["confusion_matrix"],
        index=[f"Actually {l}" for l in results["labels"]],
        columns=[f"Predicted {l}" for l in results["labels"]],
    )
    st.table(cm)
    st.caption("Numbers on the diagonal are correct predictions. The others are mistakes.")

# ---------------------------------------------------------------- Tab 3
with tab3:
    st.write("Enter a student's details and the model will predict the result.")
    a, b, c = st.columns(3)
    with a:
        subject = st.selectbox("Subject", ["Math", "Portuguese"])
        age = st.slider("Age", 15, 22, 17)
        studytime = st.select_slider("Weekly study time (1=<2h, 2=2-5h, 3=5-10h, 4=>10h)", [1, 2, 3, 4], value=2)
        failures = st.slider("Past class failures", 0, 3, 0)
        absences = st.slider("Absences", 0, 60, 4)
    with b:
        g1 = st.slider("Term 1 mark (G1, out of 20)", 0, 20, 10)
        g2 = st.slider("Term 2 mark (G2, out of 20)", 0, 20, 10)
        freetime = st.slider("Free time (1-5)", 1, 5, 3)
        goout = st.slider("Going out with friends (1-5)", 1, 5, 3)
        health = st.slider("Health (1-5)", 1, 5, 3)
    with c:
        medu = st.slider("Mother's education (0-4)", 0, 4, 2)
        fedu = st.slider("Father's education (0-4)", 0, 4, 2)
        schoolsup = st.selectbox("Extra school support", ["no", "yes"])
        famsup = st.selectbox("Family support", ["yes", "no"])
        higher = st.selectbox("Wants higher education", ["yes", "no"])
        internet = st.selectbox("Internet at home", ["yes", "no"])

    if st.button("Predict", type="primary"):
        row = pd.DataFrame([{
            "age": age, "Medu": medu, "Fedu": fedu, "studytime": studytime,
            "failures": failures, "freetime": freetime, "goout": goout,
            "health": health, "absences": absences, "G1": g1, "G2": g2,
            "subject": subject, "schoolsup": schoolsup, "famsup": famsup,
            "higher": higher, "internet": internet,
        }])
        answer = model.predict(row)[0]
        chance = model.predict_proba(row)[0]
        pass_chance = chance[list(model.classes_).index("PASS")]
        if answer == "PASS":
            st.success(f"Prediction: PASS  (confidence {pass_chance:.0%})")
        else:
            st.error(f"Prediction: FAIL  (chance of passing {pass_chance:.0%})")
        st.caption("This is an estimate from past data, not a guarantee.")
