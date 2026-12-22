
from pathlib import Path
import pandas as pd
import json

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "corrupted_bank.csv"

df = pd.read_csv(DATA_PATH, sep=";")

# Configurable thresholds
THRESHOLDS = {
    "missing_warning": 1.0,
    "missing_failure": 5.0,
    "unknown_warning": 5.0,
    "unknown_failure": 20.0
}

report = {
    "dataset": DATA_PATH.name,
    "total_rows": len(df),
    "issues": []
}

# Function to record issues
def add_issue(name, count, percentage, severity):
    report["issues"].append({
        "issue": name,
        "count": int(count),
        "percentage": round(float(percentage), 2),
        "severity": severity
    })

# 1. Missing values
for col in df.columns:
    count = df[col].isnull().sum()
    percentage = count / len(df) * 100

    if percentage >= THRESHOLDS["missing_failure"]:
        add_issue(col + " missing values", count, percentage, "FAIL")
    elif percentage >= THRESHOLDS["missing_warning"]:
        add_issue(col + " missing values", count, percentage, "WARNING")

# 2. Duplicate records
duplicates = int(df.duplicated().sum())
duplicate_percentage = duplicates / len(df) * 100

if duplicates > 0:
    add_issue(
        "Duplicate records",
        duplicates,
        duplicate_percentage,
        "WARNING"
    )

# 3. Invalid ages
invalid_age = int(((df["age"] < 18) | (df["age"] > 100)).sum())
age_percentage = invalid_age / len(df) * 100

if invalid_age > 0:
    add_issue("Invalid age", invalid_age, age_percentage, "FAIL")

# 4. Unknown categorical values
categorical_cols = df.select_dtypes(include="object").columns

for col in categorical_cols:
    count = int((df[col] == "unknown").sum())
    percentage = count / len(df) * 100

    if percentage >= THRESHOLDS["unknown_failure"]:
        add_issue(col + " unknown values", count, percentage, "FAIL")
    elif percentage >= THRESHOLDS["unknown_warning"]:
        add_issue(col + " unknown values", count, percentage, "WARNING")

# 5. Unexpected job categories
expected_jobs = {
    "admin.", "blue-collar", "entrepreneur", "housemaid",
    "management", "retired", "self-employed", "services",
    "student", "technician", "unemployed", "unknown"
}

unexpected_jobs = sorted(
    set(df["job"].dropna().unique()) - expected_jobs
)

if unexpected_jobs:
    unexpected_count = int(
        df["job"].isin(unexpected_jobs).sum()
    )

    unexpected_percentage = (
        unexpected_count / len(df) * 100
    )

    add_issue(
        "Unexpected job categories: " + ", ".join(unexpected_jobs),
        unexpected_count,
        unexpected_percentage,
        "FAIL"
    )

# 6. Overall status
severities = [issue["severity"] for issue in report["issues"]]

if "FAIL" in severities:
    report["overall_status"] = "FAIL"
elif "WARNING" in severities:
    report["overall_status"] = "WARNING"
else:
    report["overall_status"] = "PASS"

# Save report
REPORT_DIR = PROJECT_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)

with open(REPORT_DIR / "severity_report.json", "w") as file:
    json.dump(report, file, indent=4)

print("\n--- MODELMEDIC QUALITY REPORT ---")
print(json.dumps(report, indent=4))
print("\nOVERALL STATUS:", report["overall_status"])
