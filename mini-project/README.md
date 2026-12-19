# GradeGuard: Student Early-Warning System (AI & ML Mini Project)

A beginner machine learning project with a dashboard. It estimates whether a student is likely to **PASS or FAIL**, so a teacher can offer help in time.

## Dataset
- **UCI Student Performance dataset** (Cortez & Silva, 2008): https://archive.ics.uci.edu/dataset/320/student+performance
- Two files: Math (395 students) and Portuguese (649 students), combined into **1,044 rows**.
- Marks are out of 20. **PASS = final grade (G3) of 10 or more.**

## What the dashboard does
- **Two warnings:** after term 1 (earlier) and after term 2 (more accurate).
- **Check a student:** chance of passing, the main clues behind it, and a what-if for study time and absences.
- **Class upload:** upload a CSV (try `sample_class.csv`) and get the class ranked by risk. Bad values are rejected.
- **Follow-ups:** record the help given, export it or delete it. Stored locally in `followups.db`.

## How it works
1. `train.py` joins the data, splits it by student (80% train / 20% test) and trains two **Random Forest** models.
2. `gradeguard.py` holds the logic: checking uploads, ranking, explaining, what-if and follow-ups.
3. `app.py` is the **Streamlit** dashboard.

## Results
209 test records, 46 of them FAIL. Guessing PASS for everyone scores 78.0%.

| Model | Accuracy | Failing students caught | 5-fold average accuracy |
|---|---|---|---|
| After term 1 | 87.1% | 29 of 46 | 87.8% |
| After term 2 | 90.9% | 35 of 46 | 92.2% |

Both are weaker for Math than for Portuguese.

## Limitations
- Earlier term marks do most of the work. The term 1 model still misses about 1 in 3 failing students.
- The dataset has no student ID, so students in both files are matched by background details. This is approximate.
- The data comes from two Portuguese schools, so it may not match other places.
- Explanations are clues from patterns, not causes.
- No sign-in. Do not enter real student data.

## Run it
```bash
cd mini-project
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```

To run the tests:
```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Files
| File | Purpose |
|---|---|
| `data/` | Dataset files |
| `train.py` | Trains and saves the two models |
| `gradeguard.py` | Dashboard logic |
| `test_gradeguard.py` | Tests |
| `sample_class.csv` | Example class sheet |
| `app.py` | Streamlit dashboard |
| `requirements.txt` | Python libraries needed |
