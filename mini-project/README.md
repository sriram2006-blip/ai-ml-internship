# Student Pass / Fail Predictor (AI & ML Mini Project)

A beginner machine learning project with a dashboard. It predicts whether a student will **PASS or FAIL** from study habits, past marks and background details.

## Dataset
- **UCI Student Performance dataset** (Cortez & Silva, 2008): https://archive.ics.uci.edu/dataset/320/student+performance
- Two files: Math (395 students) and Portuguese (649 students), combined into **1,044 rows**.
- Marks are out of 20. **PASS = final grade (G3) of 10 or more.**

## How it works
1. `train.py` loads and joins the data, creates the PASS/FAIL label, splits it 80% train / 20% test, and trains a **Random Forest** model.
2. It saves the model (`model.joblib`) and its results (`results.json`).
3. `app.py` is a **Streamlit** dashboard with three tabs: data overview, model performance, and a form to predict a new student.

## Results
- Accuracy on unseen students (the 20% test set): about **90%**.
- The most important inputs are the earlier term marks (G2, G1), then past failures and absences.

## Limitations
- G1 and G2 (earlier marks) make prediction much easier. Without them accuracy would be lower.
- Some students appear in both the Math and Portuguese files, so the data is not fully independent.
- The data comes from two Portuguese schools, so it may not match other places.
- The model gives an estimate from past patterns. It must not be used to judge a real student.

## Run it
```bash
cd mini-project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Files
| File | Purpose |
|---|---|
| `data/` | Dataset files |
| `train.py` | Cleans data, trains and saves the model |
| `app.py` | Streamlit dashboard |
| `requirements.txt` | Python libraries needed |
