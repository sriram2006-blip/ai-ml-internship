# Power BI Dashboard Guide: Student Pass / Fail Prediction

Use **Power BI Desktop on Windows**. Time needed: about 1.5 to 2 hours.
Data file: `looker_data.csv` (1,044 students, 22 columns). It has readable labels, grade bands and the model's predictions.
Layout follows the reference video: https://youtu.be/EIWsZ2TwHUE

## What the data means
| Column | Meaning |
|---|---|
| `Actual Result` | What really happened: PASS (final mark >= 10) or FAIL |
| `Predicted Result` | What the Random Forest model predicted |
| `Pass Probability` | Model's chance of PASS (0 to 1) |
| `Risk Level` | High (<50%), Medium (50-80%), Low (>80%) |
| `Data Split` | `Test (unseen)` = students the model never saw while learning. `Training` = used for learning |
| `Prediction Correct` | Yes / No |
| `Grade Band` | A (16-20), B (14-15), C (12-13), D (10-11), F (0-9) |

---

## Step 1: Load the data
Home -> Get data -> Text/CSV -> `looker_data.csv` -> **Load**.
The table will be called `looker_data`.

## Step 2: Fix the sort order
- Click column **Weekly Study Time** -> Column tools -> **Sort by column** -> `Study Time Order`.

## Step 3: Add a title (like the video)
Insert -> Text box -> type "Student Pass / Fail Prediction Dashboard". Font size 20, bold.

## Step 4: Create measures
Home -> New measure. Paste each one separately:

```
Total Students = COUNTROWS(looker_data)

Predicted Pass = CALCULATE([Total Students], looker_data[Predicted Result] = "PASS")

Predicted Fail = CALCULATE([Total Students], looker_data[Predicted Result] = "FAIL")

Pass Rate % = DIVIDE([Predicted Pass], [Total Students], 0)

Avg Final Mark = AVERAGE(looker_data[Final Mark (G3)])

High Risk Students = CALCULATE([Total Students], looker_data[Risk Level] = "High risk")

Test Accuracy % =
DIVIDE(
    CALCULATE([Total Students],
        looker_data[Data Split] = "Test (unseen)",
        looker_data[Prediction Correct] = "Yes"),
    CALCULATE([Total Students],
        looker_data[Data Split] = "Test (unseen)"),
    0
)
```
Select `Pass Rate %` and `Test Accuracy %` and set Format = Percentage.

## Step 5: Page 1, "Overview"
Rename the page "Overview".

| # | Visual | Fields |
|---|---|---|
| 1 | **Card** | Total Students |
| 2 | **Card** | Pass Rate % |
| 3 | **Card** | Test Accuracy % |
| 4 | **Card** | High Risk Students |
| 5 | **Clustered column chart** | X-axis: `Grade Band`, Y-axis: Total Students, Legend: `Predicted Result` |
| 6 | **Donut chart** | Legend: `Grade Band`, Values: Total Students |
| 7 | **Stacked bar chart** | Y-axis: `Mother Education`, X-axis: Total Students, Legend: `Predicted Result` |
| 8 | **Scatter chart** | X-axis: Average of `Term 2 Mark (G2)`, Y-axis: Average of `Final Mark (G3)`, Legend: `Grade Band`, Size: Average of `Absences` |
| 9 | **Slicer** (button style) | `Subject` |
| 10 | **Slicer** | `Gender` |
| 11 | **Slicer** | `Data Split` |

Colors (as in the video): PASS = dark blue, FAIL = orange. Chart titles: size 12, centered. Turn off chart backgrounds. Turn on data labels.

Suggested layout: four cards across the top, slicers on the left, column chart and donut in the middle, stacked bar and scatter at the bottom.

## Step 6: Page 2, "Why students fail"
| Visual | Fields |
|---|---|
| Clustered column | X: `Weekly Study Time`, Y: Total Students, Legend: `Predicted Result` |
| Clustered column | X: `Past Failures`, Y: Total Students, Legend: `Predicted Result` |
| Clustered bar | Y: `Predicted Result`, X: Average of `Absences` |
| Table | `Student ID`, `Subject`, `Term 1 Mark (G1)`, `Term 2 Mark (G2)`, `Pass Probability`, `Risk Level`. Add a visual filter: `Risk Level` = High risk |

## Step 7: Page 3, "Model check"
| Visual | Fields |
|---|---|
| **Matrix** (confusion matrix) | Rows: `Actual Result`, Columns: `Predicted Result`, Values: Total Students |
| **Card** | Test Accuracy % |
| **Slicer** | `Data Split` (select `Test (unseen)`) |
| **Table** | Students with `Prediction Correct` = No: shows where the model was wrong |

## Step 8: Save and export
- File -> Save as `student_passfail.pbix`.
- File -> Export -> PDF for a copy that opens anywhere.
- Screenshots of the 3 pages for your report.

## Step 9: Share with your mentor
Easiest: send the `.pbix` file and the PDF.
Online sharing (publish to a Power BI workspace) needs a work or school account, so a Gmail login won't work.

## What to say about the project
- Data: UCI Student Performance (Math + Portuguese), 1,044 students.
- Model: Random Forest in Python, trained on 80% of the data and tested on 20% it never saw. About 90% accuracy.
- Dashboard shows predicted PASS/FAIL, risk levels, and the factors behind them (earlier marks, past failures, absences).
- Limits: earlier marks make prediction easier, and the data is from two Portuguese schools.
