# Data Studio (Looker Studio) Dashboard Guide: Student Pass / Fail

Adapted from the Power BI "Student Performance Analysis Dashboard" video layout.
Data file: `looker_data.csv` (1,044 students, 22 columns).

## Step 1: Load the data
1. Go to https://lookerstudio.google.com and sign in.
2. Create -> Data source -> **File Upload** -> upload `looker_data.csv` -> Connect.
   (If File Upload is missing: upload the CSV to Google Sheets, then use the Google Sheets connector.)
3. Check each field type: numbers should be Number, labels Text. Click **Create report**.

## Step 2: Title
Insert -> Text box: "Student Pass / Fail Prediction Dashboard". Bold, size 24.

## Step 3: Calculated fields (Resource -> Manage added data sources -> Add a field)
| Name | Formula |
|---|---|
| Predicted Pass Rate | `SUM(CASE WHEN Predicted Result = "PASS" THEN 1 ELSE 0 END) / COUNT(Student ID)` |
| Test Accuracy | `SUM(CASE WHEN Data Split = "Test (unseen)" AND Prediction Correct = "Yes" THEN 1 ELSE 0 END) / SUM(CASE WHEN Data Split = "Test (unseen)" THEN 1 ELSE 0 END)` |
| High Risk Count | `SUM(CASE WHEN Risk Level = "High risk" THEN 1 ELSE 0 END)` |

## Step 4: Page 1, Overview (same idea as the video)
| Visual | Setup |
|---|---|
| 4 **Scorecards** | Record Count (total students), Predicted Pass Rate, Test Accuracy, High Risk Count |
| **Donut chart** | Dimension: Predicted Result, Metric: Record Count |
| **Clustered column** | Dimension: Grade Band, Breakdown: Predicted Result, Metric: Record Count |
| **Stacked bar** | Dimension: Mother Education, Breakdown: Predicted Result, Metric: Record Count |
| **Scatter chart** | X: Term 2 Mark (G2) average, Y: Final Mark (G3) average, Color: Predicted Result |
| **Drop-down filters** | Subject, Gender, Data Split |

Colors: PASS = blue, FAIL = orange (like the video).

## Step 5: Page 2, Why students fail
- Column chart: Weekly Study Time (sort by Study Time Order) by Predicted Result.
- Column chart: Past Failures by Predicted Result.
- Table: Risk Level, Student ID, Subject, G1, G2, Pass Probability, filter Risk Level = High risk.
- Bar: Average Absences by Predicted Result.

## Step 6: Page 3, Model check
- Pivot table: Rows = Actual Result, Columns = Predicted Result, Metric = Record Count (confusion matrix).
- Scorecard: Test Accuracy.
- Filter control: Data Split (default "Test (unseen)") so accuracy is honest.

## Step 7: Share (with your mentor)
Share (top right) -> Manage access -> set **"Anyone with the link: Viewer"** (or add the mentor's email as Viewer).
Copy the link. Test it in an incognito window.

## What to tell your mentor
- Data: UCI Student Performance (Math + Portuguese), 1,044 students.
- Model: Random Forest trained in Python on 80% of the data. About 90% accuracy on 20% unseen students.
- Dashboard shows predicted PASS / FAIL, risk levels, and what drives them (earlier marks, past failures, absences).
