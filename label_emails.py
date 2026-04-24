from __future__ import annotations

import argparse
import csv
import os
from typing import Dict, List, Set


LABEL_RULES: Dict[str, List[str]] = {
    "spam": [
        "free",
        "win",
        "winner",
        "claim",
        "prize",
        "offer",
        "click here",
        "limited time",
        "buy now",
        "reward",
        "cash prize",
        "account suspension",
    ],
    "urgent": [
        "urgent",
        "immediately",
        "asap",
        "right away",
        "time sensitive",
        "immediate action required",
        "critical",
        "as soon as possible",
    ],
    "deadline": [
        "deadline",
        "by today",
        "by tomorrow",
        "before tomorrow",
        "before noon",
        "by end of day",
        "close of business",
        "due",
        "must be",
        "no later than",
    ],
    "action": [
        "please",
        "can you",
        "could you",
        "send",
        "review",
        "complete",
        "submit",
        "call me",
        "let me know",
        "respond",
        "reply",
        "make sure",
        "plan to attend",
        "use",
        "open",
    ],
    "fyi": [
        "fyi",
        "for your information",
        "just to let you know",
        "attached",
        "for reference",
        "please note",
        "heads up",
        "enclosed",
    ],
}


def normalize_text(text: str) -> str:
    return text.lower().strip()


def label_text(text: str) -> List[str]:
    normalized = normalize_text(text)
    labels: Set[str] = set()

    for label, keywords in LABEL_RULES.items():
        for keyword in keywords:
            if keyword in normalized:
                labels.add(label)
                break

    if not labels and normalized:
        if len(normalized.split()) <= 12:
            labels.add("fyi")

    return sorted(labels)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Auto-label email texts using simple keyword rules."
    )
    parser.add_argument(
        "--input_path",
        type=str,
        required=True,
        help="Path to input CSV containing a 'text' column",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="data/labeled_emails.csv",
        help="Path to save labeled CSV",
    )
    parser.add_argument(
        "--text_column",
        type=str,
        default="text",
        help="Name of the text column in the input CSV",
    )
    args = parser.parse_args()

    with open(args.input_path, "r", encoding="utf-8", newline="") as input_file:
        reader = csv.DictReader(input_file)

        if not reader.fieldnames or args.text_column not in reader.fieldnames:
            raise ValueError(
                f"Column '{args.text_column}' not found. Available columns: {reader.fieldnames}"
            )

        rows = []
        for row in reader:
            text = row.get(args.text_column, "") or ""
            labels = label_text(text)
            rows.append(
                {
                    "text": text,
                    "label": "|".join(labels),
                }
            )

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)

    with open(args.output_path, "w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=["text", "label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved labeled emails to: {args.output_path}")
    print("Review the generated labels before training for better quality.")


if __name__ == "__main__":
    main()
