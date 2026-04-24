"""Extract the first N emails from a large CSV dataset and save them to a new file."""

from __future__ import annotations

import argparse
import os

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract the first N rows from a large email dataset."
    )
    parser.add_argument(
        "--input_path",
        type=str,
        required=True,
        help="Path to the large CSV file",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="data/first_200_emails.csv",
        help="Path to save the smaller CSV file",
    )
    parser.add_argument(
        "--num_rows",
        type=int,
        default=200,
        help="Number of rows to extract",
    )
    args = parser.parse_args()

    print(f"Reading: {args.input_path}")
    df = pd.read_csv(args.input_path)

    small_df = df.head(args.num_rows).copy()

    output_dir = os.path.dirname(args.output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    small_df.to_csv(args.output_path, index=False)

    print(f"Saved {len(small_df)} rows to: {args.output_path}")
    print("\nColumns found in dataset:")
    for column in small_df.columns:
        print(f"- {column}")


if __name__ == "__main__":
    main()