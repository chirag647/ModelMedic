# ModelMedic — Intelligent ML Reliability Platform

## Overview

ModelMedic is an AI-powered machine learning reliability and diagnostic platform designed to detect, investigate and explain model failures in production environments.

## Problem Statement

Machine learning models can degrade after deployment due to data drift, concept drift, data quality issues and changing real-world conditions.

ModelMedic aims to identify these issues and provide evidence-based recommendations for corrective actions.

## Planned Features

- Data quality and schema validation
- Model performance monitoring
- Data and concept drift detection
- Automated failure simulation
- Anomaly detection
- Explainable AI
- Root cause ranking
- Intelligent retraining recommendations
- LLM-powered diagnostic reports

## Technology Stack

Python, NumPy, Pandas, Scikit-learn, PyTorch, SciPy, SHAP, FastAPI, Streamlit, Docker and GitHub Actions.

## Development Status

Under active development.

Day 1: Project initialization and baseline ML development.

## Current Features

### 1. Baseline Machine Learning Model
- Trained a Logistic Regression classifier on the UCI Bank Marketing dataset.
- Implemented preprocessing using Scikit-learn pipelines.
- Excluded `duration` to prevent data leakage.
- Evaluated using Accuracy, Precision, Recall, F1-score and ROC-AUC.
- Saved the trained model and baseline metrics.

### 2. Data Quality Monitoring
- Missing-value detection.
- Duplicate-record detection.
- Numerical range validation.
- Unexpected categorical value detection.
- Schema validation.
- Configurable warning and failure thresholds.
- Percentage-based issue reporting.
- JSON report generation.

### 3. Testing
- Automated tests using pytest.
- Four initial unit tests covering data-quality detection.

## Current Baseline Results

| Metric | Result |
|---|---:|
| Accuracy | 75.48% |
| Precision | 26.62% |
| Recall | 62.38% |
| F1-score | 37.32% |
| ROC-AUC | 0.7722 |

*Results are from a stratified 80:20 test split. The `duration` feature was excluded.*

## Upcoming Features
- Data drift detection using PSI and KS tests.
- Model performance monitoring.
- Anomaly detection.
- Explainable AI and root-cause investigation.
- Model version comparison.
- Interactive monitoring dashboard.

## Author

Chirag Jain