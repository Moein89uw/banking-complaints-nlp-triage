"""Optional transformer baseline for department routing.

This script is intentionally separate from the default pipeline because transformer
training is slower and requires extra packages (`transformers`, `datasets`, and
`torch`). Use it only after the classical TF-IDF baseline is working.
"""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Placeholder for optional DistilBERT training.")
    parser.add_argument("--input", default="data/raw/banking_complaints_2023.xlsx")
    parser.add_argument("--model-name", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    _ = parse_args()
    raise SystemExit(
        "Optional transformer training is not wired into the default repo package. "
        "Install transformers/datasets/torch and adapt this script from the archived notebook if needed."
    )


if __name__ == "__main__":
    main()
