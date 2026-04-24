"""Load a saved email classifier and predict labels for new emails."""

from __future__ import annotations

import argparse
import os
import pickle
from typing import Dict, List

from src.preprocessing import clean_texts


DEFAULT_MODEL_DIR = "models"


def load_pickle(file_path: str):
    """Load a pickle file from disk."""
    with open(file_path, "rb") as file:
        return pickle.load(file)


def load_artifacts(model_dir: str):
    """Load model, vectorizer, label binarizer, and metadata."""
    model = load_pickle(os.path.join(model_dir, "model.pkl"))
    vectorizer = load_pickle(os.path.join(model_dir, "vectorizer.pkl"))
    mlb = load_pickle(os.path.join(model_dir, "label_binarizer.pkl"))
    metadata = load_pickle(os.path.join(model_dir, "metadata.pkl"))
    return model, vectorizer, mlb, metadata


def predict_labels(texts: List[str], model_dir: str = DEFAULT_MODEL_DIR) -> List[Dict[str, List[str]]]:
    """Predict one or more labels for each email text."""
    model, vectorizer, mlb, metadata = load_artifacts(model_dir)

    processed_texts = clean_texts(
        texts,
        use_lemmatization=metadata.get("use_lemmatization", False),
    )
    features = vectorizer.transform(processed_texts)
    predictions = model.predict(features)
    label_lists = mlb.inverse_transform(predictions)

    results = []
    for original_text, labels in zip(texts, label_lists):
        results.append(
            {
                "text": original_text,
                "labels": list(labels),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict labels for email text.")
    parser.add_argument(
        "--text",
        nargs="+",
        required=True,
        help="One or more email messages to classify",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default=DEFAULT_MODEL_DIR,
        help="Directory containing saved model files",
    )
    args = parser.parse_args()

    predictions = predict_labels(args.text, model_dir=args.model_dir)

    print("\nPredictions")
    print("-----------")
    for item in predictions:
        labels = ", ".join(item["labels"]) if item["labels"] else "No label predicted"
        print(f"Text   : {item['text']}")
        print(f"Labels : {labels}")
        print()


if __name__ == "__main__":
    main()
