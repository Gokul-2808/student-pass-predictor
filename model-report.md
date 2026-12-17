# Model report - Student Pass Predictor

**Workora AI & Machine Learning | Task 7 | 17 December 2026**

## 1. What the model does
It estimates the probability that a student reaches a final score of 40 or more using weekly study hours, attendance, sleep hours, practice tests taken and previous score. Its result may be used only as a learning example or a prompt to offer support. It must never determine a real student's grade, admission, opportunities or access to help.

## 2. Data used
`ml_student_scores_v1.csv` contains 400 made-up student rows. The target is pass when `final_score >= 40`, otherwise fail. The split was stratified: 320 rows for training and 80 for testing (`random_state=42`). The five input columns contain 33 missing values in total: 15 study-hours, 4 attendance and 14 sleep-hours values. Median imputation was fitted on the training subset only and kept inside the saved model pipeline.

## 3. How well it works
On the 80 held-out rows, accuracy was **90.0%**. Precision for fail was **85.7%** and recall for fail was **66.7%**. The always-predict-pass baseline was **77.5%** accuracy. The confusion matrix (actual rows; predicted columns, Fail then Pass) was `[[12, 6], [2, 60]]`.

## 4. Known weaknesses
1. It missed **6 of 18** failing test students (33.3%); these students were predicted to pass.
2. It produced **2** false alarms among **62** students who passed.
3. Only 400 synthetic records were used. Results may not transfer to real students, different schools or future cohorts.

## 5. Fairness concerns
Attendance, sleep and previous scores can reflect health, disability, caring duties, long commutes, financial pressure or unequal access to study resources. Those circumstances may be mistaken for lack of effort. The synthetic file has no demographic or school-level data, so fairness across groups could not be tested.

## 6. Safe use
Treat the estimate as a prompt for supportive human review, not a decision. Never use it to grade, rank, admit, discipline or deny a student an opportunity or support.
