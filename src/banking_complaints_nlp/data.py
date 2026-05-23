from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

DEFAULT_SHEET = "complaints_banking_2023"
REQUIRED_COLUMNS = [
    "Complaint ID",
    "Date Received",
    "Banking Product",
    "Department",
    "Issue ID",
    "Complaint Description",
    "State",
    "ZIP",
    "Bank Response",
]


def load_complaints(path: str | Path, sheet_name: str = DEFAULT_SHEET) -> pd.DataFrame:
    """Load the complaint dataset from CSV or Excel.

    The original project workbook stores the main table in the
    `complaints_banking_2023` sheet. A CSV input is also supported for easier
    GitHub demos and CI tests.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path, sheet_name=sheet_name)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported input file type: {path.suffix}")


def clean_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names, datatypes, ZIP handling, and blank text rows."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing = [c for c in ["Complaint Description", "Department"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for col in ["Complaint ID", "Issue ID", "Banking Product", "Department", "State", "Bank Response"]:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()

    if "ZIP" in df.columns:
        df["ZIP"] = (
            df["ZIP"]
            .astype("string")
            .str.replace(r"\.0$", "", regex=True)
            .str.strip()
        )

    if "Date Received" in df.columns:
        df["Date Received"] = pd.to_datetime(df["Date Received"], errors="coerce")

    df = df.dropna(subset=["Complaint Description", "Department"]).copy()
    df["Complaint Description"] = df["Complaint Description"].astype(str).str.strip()
    df["Department"] = df["Department"].astype(str).str.strip()
    df = df[(df["Complaint Description"] != "") & (df["Department"] != "")].copy()
    return df.reset_index(drop=True)


def dataset_profile(df: pd.DataFrame) -> dict:
    """Return a compact profile dictionary for reporting."""
    date_min = None
    date_max = None
    if "Date Received" in df.columns:
        dates = pd.to_datetime(df["Date Received"], errors="coerce")
        if dates.notna().any():
            date_min = str(dates.min().date())
            date_max = str(dates.max().date())

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "date_min": date_min,
        "date_max": date_max,
        "departments": int(df["Department"].nunique()) if "Department" in df.columns else None,
        "missing_values_total": int(df.isna().sum().sum()),
    }
