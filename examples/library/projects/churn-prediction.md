---
title: Telecom Churn Prediction Pipeline
summary: End-to-end ML pipeline predicting customer churn, from feature engineering to a scheduled batch scoring job.
tech: [Python, pandas, scikit-learn, XGBoost, MLflow, Apache Airflow, SHAP]
tags: [machine-learning, data-science, mlops]
start: 2024-10
end: 2025-01
---
## Data and features
Worked with a public telecom dataset (7,000 customers) extended with synthetic usage logs. Engineered 40+ features such as tenure buckets, usage trends and support-ticket frequency.

## Modelling
Compared logistic regression, random forest and XGBoost with stratified cross-validation. Tuned XGBoost with Optuna, reaching ROC-AUC 0.87. Used SHAP values to explain predictions for the business-facing report.

## MLOps
Tracked experiments and registered models in MLflow. Orchestrated weekly retraining and batch scoring with Apache Airflow, with data validation checks that stop the run on schema drift.
