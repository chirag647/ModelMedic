
from pathlib import Path
import pandas as pd
import json

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_DIR / "data" / "corrupted_bank.csv"

df = pd.read_csv(DATA_PATH, sep=";")

report = {}

# Expected schema
expected_columns = [
    "age", "job", "marital", "education", "default",
    "balance", "housing", "loan", "contact", "day",
    "month", "duration", "campaign", "pdays",
    "previous", "poutcome", "y"
]

# 1. Schema validation
missing_columns = list(set(expected_columns) - set(df.columns))
unexpected_columns = list(set(df.columns) - set(expected_columns))

report["schema"] = {
    "missing_columns": missing_columns,
    "unexpected_columns": unexpected_columns
}

# 2. Missing values
missing = df.isnull().sum()

report["missing_values"] = {
    col: int(count)
    for col, count in missing.items()
    if count > 0
}

# 3. Duplicate records
report["duplicate_rows"] = int(df.duplicated().sum())

# 4. Unexpected categories
expected_jobs = {
    "admin.", "blue-collar", "entrepreneur", "housemaid",
    "management", "retired", "self-employed", "services",
    "student", "technician", "unemployed", "unknown"
}

unexpected_jobs = sorted(
    set(df["job"].dropna().unique()) - expected_jobs
)

report["unexpected_categories"] = {
    "job": unexpected_jobs
}

# 5. Numerical validation
range_issues = {}

invalid_age = int(((df["age"] < 18) | (df["age"] > 100)).sum())
if invalid_age > 0:
    range_issues["age"] = invalid_age

invalid_campaign = int((df["campaign"] < 1).sum())
if invalid_campaign > 0:
    range_issues["campaign"] = invalid_campaign

report["range_issues"] = range_issues

# 6. Overall status
if (
    missing_columns
    or unexpected_columns
    or report["missing_values"]
    or report["duplicate_rows"] > 0
    or range_issues
    or any(unexpected_jobs)
):
    status = "FAIL"
else:
    status = "PASS"

report["overall_status"] = status

# Save report
REPORT_DIR = PROJECT_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)

with open(REPORT_DIR / "corrupted_data_report.json", "w") as file:
    json.dump(report, file, indent=4)

print("\n--- MODELMEDIC CORRUPTED DATA REPORT ---")
print(json.dumps(report, indent=4))
print("\nOverall Status:", status)
