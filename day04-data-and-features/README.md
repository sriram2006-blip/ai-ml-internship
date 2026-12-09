# Day 4: Data & Features: Student Marks Sheet

An Excel sheet for a class of 10 students that turns raw marks into totals, grades, results and class statistics using formulas.

**File:** [student-marks.xlsx](student-marks.xlsx) (open in Excel, Google Sheets or Numbers)

## Sheet 1: Student Marks
| Column | Kind | Formula |
|---|---|---|
| NAME, ROLL NO | Identifier | typed in |
| MATHS, SCIENCE, ENGLISH | Input (feature) | typed in, out of 100 |
| TOTAL | Calculated | `SUM` |
| AVERAGE | Calculated | `AVERAGE`, `ROUND` |
| PERCENTAGE | Calculated | total divided by maximum marks |
| GRADE | Calculated | nested `IF` (A+ at 90% and above, down to F) |
| RESULT | Label | `IF` + `MIN`: Pass only if **every** subject is 35 or more |
| RANK | Calculated | `RANK` |

The side panel answers class-level questions with `COUNT`, `COUNTA`, `MAX`, `MIN`, `AVERAGE`, `COUNTIF` and `INDEX` + `MATCH` (who is the topper). A bar chart shows each student's total, and failing marks are highlighted in red.

## Sheet 2: Data Dictionary
Lists each column as an identifier, an input (feature), a calculated value or the label, and how it is filled.

## What the sheet shows
- Inputs are what you type. Everything else is **derived**, so changing one mark updates the rest.
- A result rule can matter more than an average: Sana has a 67.7% score but fails English (30), so her result is **Fail**. An average-only rule would have missed this.
- Class result: 10 students, 8 pass and 2 fail (80%). Topper is Nisha with 280 out of 300.
