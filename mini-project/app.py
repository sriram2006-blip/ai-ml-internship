"""
app.py - GradeGuard dashboard: an early warning for students who may need support.
Run with:  streamlit run app.py
"""
import datetime
import json
import os
import subprocess
import sys

import joblib
import pandas as pd
import streamlit as st

import gradeguard as gg

st.set_page_config(page_title="GradeGuard", page_icon="🎓", layout="wide")

# Always work from this file's folder (needed when hosted online)
os.chdir(os.path.dirname(os.path.abspath(__file__)))
FOLLOWUP_DB = os.environ.get("GRADEGUARD_DB", "followups.db")


def _load():
    models = joblib.load("model.joblib")
    results = json.load(open("results.json"))
    _ = models["term1"]["model"], results["stages"]["term1"]  # fails on old files
    return models, results


@st.cache_resource(show_spinner="Training the models for the first time (about a minute)...")
def load_models_and_results():
    """Load the saved models. If they are missing or old, run train.py to build them."""
    try:
        return _load()
    except Exception:
        subprocess.run([sys.executable, "train.py"], check=True)
        return _load()


models, results = load_models_and_results()

st.title("🎓 GradeGuard")
st.caption("An early warning for students who may need support. "
           "It gives an estimate from past data; the teacher decides.")

stage = st.sidebar.radio("When are you checking?", list(gg.STAGES), format_func=gg.STAGES.get)
model, typical = models[stage]["model"], models[stage]["typical"]
info = results["stages"][stage]
st.sidebar.info("Learning prototype with no sign-in. Do not enter real student names or data.")

tab_overview, tab_perf, tab_student, tab_class, tab_follow = st.tabs(
    ["📊 Overview", "✅ Model performance", "🔮 Check a student", "📋 Class upload", "📝 Follow-ups"])

# ---------------------------------------------------------------- Overview
with tab_overview:
    c1, c2, c3 = st.columns(3)
    c1.metric("Records in dataset", results["rows"])
    c2.metric("Passed", results["pass_count"])
    c3.metric("Failed", results["fail_count"])

    st.subheader("What the model looks at most")
    top = pd.Series(info["top_features"])
    top.index = [gg.LABELS.get(i, i) for i in top.index]
    st.bar_chart(top, horizontal=True)

# ---------------------------------------------------------------- Performance
with tab_perf:
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy on unseen students", f"{info['accuracy']:.1%}")
    c2.metric("Failing students caught", f"{info['fail_caught']} of {info['fail_total']}")
    c3.metric("If you guessed PASS for all", f"{results['baseline_accuracy']:.1%}")
    st.write(f"Averaged over five different test groups: accuracy **{info['cv_accuracy']:.1%}**, "
             f"failing students caught **{info['cv_fail_recall']:.0%}**.")

    st.subheader("Confusion matrix")
    st.table(pd.DataFrame(info["confusion_matrix"],
                          index=["Actually FAIL", "Actually PASS"],
                          columns=["Predicted FAIL", "Predicted PASS"]))

    st.subheader("Is it equally good for both subjects?")
    st.table(pd.DataFrame([
        {"Subject": s, "Accuracy": f"{v['accuracy']:.1%}",
         "Failing students caught": f"{v['fail_caught']} of {v['fail_total']}"}
        for s, v in info["by_subject"].items()]).set_index("Subject"))
    st.caption(f"Trained on {results['train_rows']} records, tested on {results['test_rows']}. "
               "A student who takes both subjects is never in both groups.")

# ---------------------------------------------------------------- One student
with tab_student:
    a, b, c = st.columns(3)
    with a:
        subject = st.selectbox("Subject", gg.TEXT_CHOICES["subject"])
        age = st.slider("Age", 15, 22, 17)
        studytime = st.select_slider("Weekly study time (1=<2h, 2=2-5h, 3=5-10h, 4=>10h)", [1, 2, 3, 4], value=2)
        failures = st.slider("Past class failures", 0, 4, 0)
        absences = st.slider("Absences", 0, 100, 4)
    with b:
        g1 = st.slider("Term 1 mark (out of 20)", 0, 20, 10)
        g2 = st.slider("Term 2 mark (out of 20)", 0, 20, 10) if stage == "term2" else None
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

    values = {"age": age, "Medu": medu, "Fedu": fedu, "studytime": studytime,
              "failures": failures, "freetime": freetime, "goout": goout,
              "health": health, "absences": absences, "G1": g1, "G2": g2,
              "subject": subject, "schoolsup": schoolsup, "famsup": famsup,
              "higher": higher, "internet": internet}
    student = pd.DataFrame([{k: values[k] for k in gg.features(stage)}])
    chance = gg.pass_chance(model, student, stage)[0]

    st.divider()
    message = f"Estimated chance of passing: **{chance:.0%}** ({gg.risk_level(chance)})"
    if chance < 0.5:
        st.error(message + " - may need support")
    elif chance < 0.8:
        st.warning(message + " - worth keeping an eye on")
    else:
        st.success(message)

    st.subheader("Why?")
    clues = gg.explain(model, student, typical, stage)
    if clues:
        for clue in clues:
            st.write(f"- **{clue['input']}** is {clue['student']}. With the typical passing value "
                     f"({clue['typical']}), the estimate would be {clue['gain'] * 100:.0f} points higher.")
    else:
        st.write("No single input stands out as pulling the estimate down.")
    st.caption("These are clues from patterns in the data, not proven causes.")

    st.subheader("What if?")
    x, y = st.columns(2)
    new_study = x.select_slider("Study time becomes", [1, 2, 3, 4], value=studytime)
    new_absences = y.slider("Absences become", 0, 100, absences)
    before, after = gg.what_if(model, student, {"studytime": new_study, "absences": new_absences}, stage)
    st.metric("Estimated chance of passing", f"{after:.0%}",
              delta=f"{(after - before) * 100:+.0f} points" if round((after - before) * 100) else None)
    st.caption("This does not change anything saved. The model finds patterns, "
               "so a change here does not promise the same change in real life.")

# ---------------------------------------------------------------- Class upload
with tab_class:
    st.write("Upload a CSV with one row per student. Use a reference like S001, not a name.")
    template = pd.read_csv("sample_class.csv")
    st.download_button("Download sample class sheet", template.to_csv(index=False),
                       "sample_class.csv", "text/csv")
    upload = st.file_uploader("Class sheet (CSV)", type="csv")
    if upload is not None:
        try:
            # sep=None lets pandas detect commas or semicolons
            table = pd.read_csv(upload, sep=None, engine="python")
        except Exception:
            table = None
            st.error("This file could not be read as a CSV.")
        if table is not None:
            clean, errors = gg.validate(table, stage)
            if errors:
                for e in errors:
                    st.error(e)
            else:
                ranked = gg.rank_class(model, clean, stage)
                need = int((ranked["pass_chance"] < 0.5).sum())
                st.write(f"**{need} of {len(ranked)}** students may need support. Highest risk is first.")
                # G3 (the final mark) is never used, so do not show it either
                shown = ranked.drop(columns=["G3", "result"], errors="ignore")
                if "student" in shown:
                    shown.insert(0, "student", shown.pop("student"))
                st.dataframe(shown, hide_index=True, column_config={
                    "pass_chance": st.column_config.ProgressColumn(
                        "Chance of passing", format="percent", min_value=0, max_value=1)})
                st.download_button("Download ranked list", shown.to_csv(index=False),
                                   "ranked_class.csv", "text/csv")

# ---------------------------------------------------------------- Follow-ups
with tab_follow:
    st.write("Record the help given, and review it next term.")
    with st.form("followup", clear_on_submit=True):
        ref = st.text_input("Student reference (e.g. S001)")
        when = st.date_input("Date", datetime.date.today())
        action = st.selectbox("Action", ["Talked with student", "Extra class", "Contacted family",
                                         "Peer study group", "Other"])
        note = st.text_area("Note")
        if st.form_submit_button("Save"):
            try:
                gg.add_followup(FOLLOWUP_DB, ref, when, action, note)
                st.success("Saved.")
            except ValueError as e:
                st.error(str(e))

    records = gg.list_followups(FOLLOWUP_DB)
    if records.empty:
        st.info("No follow-ups recorded yet.")
    else:
        st.dataframe(records.drop(columns="id"), hide_index=True)
        st.download_button("Export as CSV", records.to_csv(index=False), "followups.csv", "text/csv")
        with st.expander("Delete a student's records"):
            who = st.selectbox("Student", sorted(records["student"].unique()))
            sure = st.checkbox(f"Yes, permanently delete every record for {who}")
            if st.button("Delete", disabled=not sure):
                gg.delete_student(FOLLOWUP_DB, who)
                st.rerun()
