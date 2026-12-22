
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_DIR / "data" / "raw" / "bank-full.csv"
OUTPUT_PATH = PROJECT_DIR / "data" / "corrupted_bank.csv"

df = pd.read_csv(DATA_PATH, sep=";")

# Introduce artificial data-quality problems
df.loc[0:99, "age"] = -10

df.loc[100:199, "balance"] = None

df.loc[200:299, "job"] = "astronaut"

df = pd.concat([df, df.iloc[0:50]], ignore_index=True)

OUTPUT_PATH.parent.mkdir(exist_ok=True)
df.to_csv(OUTPUT_PATH, sep=";", index=False)

print("Corrupted dataset created successfully!")
print("Original rows:", 45211)
print("Corrupted rows:", len(df))
