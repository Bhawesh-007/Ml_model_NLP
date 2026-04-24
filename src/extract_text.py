"""Extract readable email text from a CSV file and save it as a new CSV."""

from __future__ import annotations

import argparse
import csv
import os
import re
from email import policy
from email.parser import Parser
from typing import Iterable, Optional


COMMON_TEXT_COLUMNS = [
    "text",
    "body",
    "message",
    "content",
    "email",
    "raw_message",
]


def clean_whitespace(text: str) -> str:
    """Normalize repeated whitespace."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def parse_raw_email(raw_email: str) -> str:
    """Extract the best text body from a raw RFC822 email string."""
    if not raw_email or not isinstance(raw_email, str):
        return ""

    try:
        message = Parser(policy=policy.default).parsestr(raw_email)
    except Exception:
        return clean_whitespace(raw_email)

    parts = []

    if message.is_multipart():
        for part in message.walk():
            content_type = part.get_content_type()
            disposition = str(part.get("Content-Disposition", ""))
            if "attachment" in disposition.lower():
                continue
            if content_type == "text/plain":
                try:
                    parts.append(part.get_content())
                except Exception:
                    continue
    else:
        try:
            parts.append(message.get_content())
        except Exception:
            parts.append(raw_email)

    extracted = "\n".join(part for part in parts if isinstance(part, str) and part.strip())
    return clean_whitespace(extracted or raw_email)


def choose_text_column(fieldnames: Iterable[str], preferred_column: Optional[str]) -> str:
    """Pick the column that likely contains email text."""
    fieldnames = list(fieldnames)

    if preferred_column:
        if preferred_column not in fieldnames:
            raise ValueError(
                f"Column '{preferred_column}' not found. Available columns: {fieldnames}"
            )
        return preferred_column

    lowered = {name.lower(): name for name in fieldnames}
    for candidate in COMMON_TEXT_COLUMNS:
        if candidate in lowered:
            return lowered[candidate]

    raise ValueError(
        "Could not automatically find an email text column. "
        f"Available columns: {fieldnames}. Use --text_column to specify one."
    )


def extract_text(row: dict, text_column: str) -> str:
    """Extract readable text from the selected source column."""
    raw_value = row.get(text_column, "")
    if not isinstance(raw_value, str):
        raw_value = "" if raw_value is None else str(raw_value)

    if "from:" in raw_value.lower() or "subject:" in raw_value.lower():
        return parse_raw_email(raw_value)

    return clean_whitespace(raw_value)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract clean email text from a CSV file."
    )
    parser.add_argument("--input_path", required=True, help="Path to the source CSV")
    parser.add_argument(
        "--output_path",
        default="data/extracted_email_text.csv",
        help="Path to save the extracted text CSV",
    )
    parser.add_argument(
        "--text_column",
        default=None,
        help="Optional name of the column containing the email text",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of rows to process",
    )
    args = parser.parse_args()

    with open(args.input_path, "r", encoding="utf-8", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if not reader.fieldnames:
            raise ValueError("Input CSV has no header row.")

        text_column = choose_text_column(reader.fieldnames, args.text_column)

        rows = []
        for index, row in enumerate(reader):
            if args.limit is not None and index >= args.limit:
                break
            rows.append(
                {
                    "text": extract_text(row, text_column),
                }
            )

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)

    with open(args.output_path, "w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=["text"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Source column used: {text_column}")
    print(f"Saved {len(rows)} extracted emails to: {args.output_path}")


if __name__ == "__main__":
    main()