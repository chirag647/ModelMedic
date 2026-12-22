
import pandas as pd


def test_missing_value_detection():
    df = pd.DataFrame({
        "age": [25, 30, None, 40]
    })

    missing = df.isnull().sum()

    assert missing["age"] == 1


def test_duplicate_detection():
    df = pd.DataFrame({
        "age": [25, 30, 25],
        "job": ["admin", "student", "admin"]
    })

    duplicates = df.duplicated().sum()

    assert duplicates == 1


def test_invalid_age_detection():
    df = pd.DataFrame({
        "age": [25, 30, -10, 40]
    })

    invalid = ((df["age"] < 18) | (df["age"] > 100)).sum()

    assert invalid == 1


def test_unexpected_category_detection():
    df = pd.DataFrame({
        "job": ["admin.", "student", "astronaut"]
    })

    expected_jobs = {"admin.", "student", "technician"}

    unexpected = set(df["job"].unique()) - expected_jobs

    assert unexpected == {"astronaut"}
