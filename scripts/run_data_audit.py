from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from banking_complaints_nlp.data import clean_schema, dataset_profile, load_complaints


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit the banking complaints dataset.")
    parser.add_argument("--input", default="data/sample/banking_complaints_sample.csv")
    parser.add_argument("--sheet-name", default="complaints_banking_2023")
    parser.add_argument("--output", default="outputs/reports/data_audit.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = clean_schema(load_complaints(args.input, sheet_name=args.sheet_name))
    profile = dataset_profile(df)
    missing = df.isna().sum().sort_values(ascending=False)
    dept_counts = df["Department"].value_counts()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "# Banking Complaints Data Audit\n\n"
        f"## Profile\n\n{pd.DataFrame([profile]).to_markdown(index=False)}\n\n"
        f"## Missing values\n\n{missing.reset_index().rename(columns={'index':'column',0:'missing'}).to_markdown(index=False)}\n\n"
        f"## Department counts\n\n{dept_counts.rename_axis('department').reset_index(name='complaints').to_markdown(index=False)}\n",
        encoding="utf-8",
    )
    print(f"Audit written to {output}")


if __name__ == "__main__":
    main()
