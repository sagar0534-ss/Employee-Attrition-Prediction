# Machine Learning–Based Employee Attrition Prediction and Risk Scoring System

Final-year engineering project built with Python, scikit-learn, Pandas and Streamlit.

## 1. Abstract

Employee attrition can increase recruitment and training costs and affect organizational continuity. This project builds a machine-learning decision-support prototype that estimates the probability of employee attrition from structured HR attributes. It compares Logistic Regression and Random Forest pipelines, evaluates them on a held-out test set, and converts the predicted probability into an easy-to-read 0–100 risk score. A Streamlit dashboard supports single-employee prediction and batch CSV scoring.

**Important:** the included dataset is synthetic and is intended only for demonstration and software testing. It is not evidence of real-world predictive performance and must not be used to make decisions about actual employees.

## 2. Project objectives

- Prepare and validate HR tabular data.
- Train and compare classification algorithms.
- Evaluate performance using accuracy, precision, recall, F1-score and ROC-AUC.
- Estimate attrition probability and derive a risk band.
- Provide a dashboard and downloadable batch results.
- Demonstrate responsible handling of sensitive workforce analytics.

## 3. Folder structure

```text
employee_attrition_prediction/
├── app.py
├── generate_data.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── employee_attrition.csv       # generated demo data
├── models/
│   ├── attrition_model.joblib       # generated after training
│   └── model_metadata.json          # generated after training
└── reports/
    ├── confusion_matrix.png         # generated after training
    └── roc_curve.png                # generated after training
```

## 4. Requirements

- Python 3.10 or newer
- pip
- Internet access only to install the Python packages (not required after installation)

## 5. Installation and execution

Open a terminal in this project folder.

### Windows

```bash
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python generate_data.py
python train_model.py
streamlit run app.py
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_data.py
python train_model.py
streamlit run app.py
```

Streamlit prints a local URL, usually `http://localhost:8501`. Open it in a browser.

## 6. Dataset description

The generator creates 1,800 synthetic records. Example predictors:

| Feature | Description |
|---|---|
| Age | Employee age |
| Department | Organizational department |
| JobRole | Job role |
| MonthlyIncome | Monthly income value in dataset units |
| JobLevel | Job level |
| YearsAtCompany | Tenure |
| YearsInCurrentRole | Years in current role |
| YearsSinceLastPromotion | Time since last promotion |
| JobSatisfaction | Satisfaction rating (1–4) |
| EnvironmentSatisfaction | Work environment rating (1–4) |
| WorkLifeBalance | Work-life balance rating (1–4) |
| OverTime | Whether overtime is recorded |
| BusinessTravel | Business travel frequency |
| DistanceFromHome | Distance measure in dataset units |
| TrainingTimesLastYear | Training count |
| StockOptionLevel | Stock option level |
| PerformanceRating | Performance rating |
| Attrition | Target label: Yes or No |

The feature names are compatible with common IBM HR Analytics attrition datasets. If using another dataset, update the feature schema and ensure the target column is named `Attrition`.

## 7. Methodology

1. Load the CSV dataset.
2. Remove rows with missing target labels and validate target values.
3. Separate predictors from the target.
4. Detect numeric and categorical columns.
5. Impute missing numeric values with the median and categorical values with the most frequent value.
6. Standardize numeric features and one-hot encode categorical features.
7. Split the dataset into 80% training and 20% test data using stratification.
8. Train Logistic Regression and Random Forest.
9. Compare test ROC-AUC and save the higher-scoring pipeline.
10. Generate probability scores and a 0–100 risk score in the dashboard.

## 8. Risk scoring

The application calculates:

`Risk Score = Predicted Probability of Attrition × 100`

For example, a model probability of `0.72` becomes a risk score of `72`.

| Score | Category |
|---:|---|
| 0–30 | Low |
| 31–60 | Medium |
| 61–100 | High |

These cut-offs are demonstration thresholds, not validated HR policy thresholds. They should be selected using validation data and the costs of false positives and false negatives.

## 9. Evaluation

The training script reports:
- Accuracy: proportion of correct predictions.
- Precision: proportion of predicted leavers who are actual leavers.
- Recall: proportion of actual leavers correctly identified.
- F1-score: harmonic mean of precision and recall.
- ROC-AUC: ranking ability across classification thresholds.

The generated metrics are written to `models/model_metadata.json`. The confusion matrix and ROC curve are saved in `reports/`.

Do not report demo metrics as results on real employees. For an academic submission, state that results are from synthetic data unless you independently use and cite an authorized real dataset.

## 10. Expected output

- Model comparison in terminal output.
- Saved model pipeline in `models/attrition_model.joblib`.
- Evaluation metadata and charts.
- Streamlit form for a single employee.
- Batch CSV scoring with risk scores and risk categories.
- Downloadable CSV of scored rows.

## 11. Using another dataset

Your CSV should contain the predictors used by the trained model and a target column named `Attrition` with values `Yes`/`No` or `1`/`0`. Replace `data/employee_attrition.csv` with your authorized dataset, then run:

```bash
python train_model.py
```

The model will be retrained. For batch prediction, the uploaded file should contain all predictor columns; the target column is optional and ignored.

## 12. Responsible-use, privacy and fairness

Employee attrition prediction is a sensitive people-analytics use case. A risk score is a statistical estimate, not a judgment about an individual or proof of intent to resign. Before any real deployment:

- Use only data collected with appropriate legal basis, notice and access controls.
- Minimize personal data and remove direct identifiers.
- Exclude protected attributes and carefully assess proxy variables.
- Audit error rates and calibration across relevant employee groups where legally and ethically appropriate.
- Validate on time-separated and representative data; monitor drift.
- Provide human review, transparency, contestability and a clear retention purpose.
- Never use this prototype to discipline, deny promotion, terminate, or otherwise disadvantage an employee.
- Prefer supportive, voluntary interventions (for example, workload review or career-development conversations).

## 13. Future enhancements

- Probability calibration and threshold tuning.
- SHAP-based explanations with careful interpretation.
- Fairness and subgroup performance dashboard.
- Time-based validation and model drift monitoring.
- Role-based authentication and audit logs.
- Secure database integration and deployment.

## 14. Viva questions (sample)

1. **What is employee attrition?** Employee attrition is the reduction of an organization's workforce when employees leave.
2. **What type of ML problem is this?** Supervised binary classification.
3. **What is the target variable?** `Attrition`.
4. **Why use one-hot encoding?** To convert categorical values into numeric model inputs.
5. **Why split training and testing data?** To estimate performance on unseen records.
6. **What is precision?** The fraction of predicted leavers who are actual leavers.
7. **What is recall?** The fraction of actual leavers detected by the model.
8. **What is ROC-AUC?** A threshold-independent measure of ranking performance.
9. **What is a risk score?** The predicted probability expressed on a 0–100 scale.
10. **Why is fairness important?** A model can reproduce historical inequities and harm employees if used without safeguards.
