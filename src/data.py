"""Load the raw credit scoring data, decode it and add financial ratios."""

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "CreditScoring.csv"

# Codes used in the raw file (see data/README.md)
HOME = {1: "rent", 2: "owner", 3: "private", 4: "ignore", 5: "parents", 6: "other"}
MARITAL = {1: "single", 2: "married", 3: "widow", 4: "separated", 5: "divorced"}
RECORDS = {1: "no", 2: "yes"}
JOB = {1: "fixed", 2: "part-time", 3: "freelance", 4: "others"}
MISSING_CODE = 99999999

NUMERIC = ["Seniority", "Time", "Age", "Expenses", "Income", "Assets", "Debt",
           "Amount", "Price", "LTV", "PTI", "FreeIncome", "DebtToIncome"]
CATEGORICAL = ["Home", "Marital", "Records", "Job"]


def load(path=RAW):
    df = pd.read_csv(path)

    # Status: 1 = repaid, 2 = defaulted, 0 = unknown (one row, dropped)
    df = df[df["Status"].isin([1, 2])].copy()
    df["default"] = (df["Status"] == 2).astype(int)
    df = df.drop(columns="Status")

    # 99999999 marks a missing value in Income, Assets and Debt
    for col in ["Income", "Assets", "Debt"]:
        df.loc[df[col] == MISSING_CODE, col] = np.nan

    df["Home"] = df["Home"].map(HOME).fillna("missing")
    df["Marital"] = df["Marital"].map(MARITAL).fillna("missing")
    df["Records"] = df["Records"].map(RECORDS)
    df["Job"] = df["Job"].map(JOB).fillna("missing")
    return add_ratios(df).reset_index(drop=True)


def add_ratios(df):
    """Affordability and leverage ratios of the kind a lender would look at.

    LTV           loan amount / price of the item being financed
    PTI           monthly instalment / monthly income (Amount / Time / Income)
    FreeIncome    share of income left after expenses and the new instalment
    DebtToIncome  existing debt / monthly income
    """
    instalment = df["Amount"] / df["Time"]
    df["LTV"] = df["Amount"] / df["Price"]
    df["PTI"] = instalment / df["Income"]
    df["FreeIncome"] = (df["Income"] - df["Expenses"] - instalment) / df["Income"]
    df["DebtToIncome"] = df["Debt"] / df["Income"]
    df = df.replace([np.inf, -np.inf], np.nan)
    return df
