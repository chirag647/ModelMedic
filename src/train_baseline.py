import json
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# Load dataset
project_dir = Path(__file__).resolve().parents[1]
data_path = project_dir / "data" / "raw" / "bank-full.csv"

df = pd.read_csv(data_path, sep=";")

# Remove duration to prevent data leakage
X = df.drop(columns=["y", "duration"])
y = (df["y"] == "yes").astype(int)

# Identify numerical and categorical columns
numerical_cols = X.select_dtypes(include="number").columns.tolist()
categorical_cols = X.select_dtypes(exclude="number").columns.tolist()

# Preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_cols),
    ("categorical", categorical_pipeline, categorical_cols)
])

# Model pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=1000
    ))
])

# Split data while preserving target proportions
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

# Evaluation
print("\n--- BASELINE MODEL RESULTS ---")
print("Accuracy:", accuracy_score(y_test, predictions))
print("Precision:", precision_score(y_test, predictions))
print("Recall:", recall_score(y_test, predictions))
print("F1 Score:", f1_score(y_test, predictions))
print("ROC-AUC:", roc_auc_score(y_test, probabilities))

print("\n--- CONFUSION MATRIX ---")
print(confusion_matrix(y_test, predictions))

print("\n--- CLASSIFICATION REPORT ---")
print(classification_report(y_test, predictions))

# Save trained model
model_path = project_dir / "models" / "baseline_model.joblib"
model_path.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(model, model_path)

print("\nModel saved successfully:", model_path)
# Save baseline metrics
metrics = {
    "model": "Logistic Regression",
    "dataset": "Bank Marketing",
    "duration_excluded": True,
    "accuracy": accuracy_score(y_test, predictions),
    "precision": precision_score(y_test, predictions),
    "recall": recall_score(y_test, predictions),
    "f1_score": f1_score(y_test, predictions),
    "roc_auc": roc_auc_score(y_test, probabilities)
}

reports_dir = project_dir / "reports"
reports_dir.mkdir(exist_ok=True)

with open(reports_dir / "baseline_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\nBaseline metrics saved successfully!")