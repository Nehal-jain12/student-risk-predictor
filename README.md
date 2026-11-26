# 🎓 Student Dropout Risk Predictor

An early-warning tool that predicts which students are at risk of dropping out, using only **first-semester data**. Built with XGBoost, FastAPI and Streamlit.

![Dashboard](screenshots/dashboard.png)

## What it does

A user enters a student's first-semester details (units enrolled and approved, average grade, age, fees status, scholarship, debtor status). The app returns a dropout probability and flags the student as at risk if it is 35% or higher.

## Dataset

UCI "Predict Students' Dropout and Academic Success": 4,424 students, 34 features.
Target classes: Graduate (50%), Dropout (32%), Enrolled (18%).
I turned it into a binary problem: **Dropout vs Not Dropout**.

## Results

5-fold cross-validation, default threshold 0.5:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.876 | 0.863 | 0.729 | 0.790 |
| Random Forest | 0.877 | 0.876 | 0.718 | 0.789 |
| XGBoost | 0.882 | 0.877 | 0.736 | 0.800 |

**Improving recall:** missing a student at risk is worse than a false alarm, so I lowered the decision threshold from 0.5 to 0.35. This raised recall from 0.736 to 0.807 with precision of 0.803 (F1 0.805).

**Early-warning test:** removing all semester 2 features gave precision 0.770, recall 0.783 and F1 0.776. The model loses only about 3 points while predicting a full semester earlier, so the final model uses semester 1 data only.

## Key findings (SHAP)

- Approved units and grades are the strongest predictors: passing more subjects lowers dropout risk.
- Unpaid tuition fees push the prediction strongly toward dropout.
- Scholarship holders are less likely to drop out, while debtors and older students are more likely.

## Limitations

- "Tuition fees up to date" may partly be a *result* of dropping out (students who leave stop paying), so real early use may perform worse than these numbers.
- The data comes from one Portuguese institution and may not generalize elsewhere.
- Features like gender and age should not be used to make decisions about individual students.

## Tech stack

Python, pandas, scikit-learn, XGBoost, SHAP, FastAPI, Streamlit

## How to run

```
pip install -r requirements.txt
uvicorn api.main:app --reload
streamlit run app/dashboard.py
```

Run the two commands in separate terminals, then open http://localhost:8501.

## Project structure

```
data/         raw and processed data
notebook/     EDA, baseline, model comparison, explainability
api/          FastAPI backend
app/          Streamlit dashboard
models/       trained model
```