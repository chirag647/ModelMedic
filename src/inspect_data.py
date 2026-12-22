
from pathlib import Path
import pandas as pd

# Locate and load the dataset
project_dir = Path(__file__).resolve().parents[1]
file_path = project_dir / "data" / "raw" / "bank-full.csv"

df = pd.read_csv(file_path, sep=";")

print("\n--- DATASET SHAPE ---")
print(df.shape)

print("\n--- FIRST 5 ROWS ---")
print(df.head())

print("\n--- COLUMN INFORMATION ---")
print(df.info())

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- DUPLICATE ROWS ---")
print(df.duplicated().sum())

print("\n--- TARGET DISTRIBUTION ---")
print(df["y"].value_counts())

print("\n--- TARGET PERCENTAGES ---")
print(df["y"].value_counts(normalize=True) * 100)

print("\n--- UNKNOWN VALUES IN CATEGORICAL COLUMNS ---")

categorical_cols = df.select_dtypes(include="object").columns

for col in categorical_cols:
    count = (df[col] == "unknown").sum()
    if count > 0:
        print(f"{col}: {count} unknown values")

print("\n--- NUMERICAL FEATURE SUMMARY ---")
print(df.describe())

print("\n--- DURATION BY TARGET ---")
print(df.groupby("y")["duration"].describe())
