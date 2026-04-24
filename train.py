"""Train a multi-label email classifier and save the artifacts."""

from __future__ import annotations

import argparse
import os
import pickle
from typing import List

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from src.preprocessing import clean_texts


DEFAULT_MODEL_DIR = "models"


def parse_labels(label_text: str) -> List[str]:
    """Convert a label string like 'urgent|action' into a list."""
    if not isinstance(label_text, str) or not label_text.strip():
        return []
    return [label.strip() for label in label_text.split("|") if label.strip()]


def load_dataset(data_path: str) -> pd.DataFrame:
    """Read the CSV file and validate required columns."""
    df = pd.read_csv(data_path)

    required_columns = {"text", "label"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {sorted(missing_columns)}")

    df = df.dropna(subset=["text", "label"]).copy()
    df["label_list"] = df["label"].apply(parse_labels)

    if df.empty:
        raise ValueError("Dataset is empty after removing invalid rows.")

    return df


def save_pickle(file_path: str, obj) -> None:
    """Save an object to disk using pickle."""
    with open(file_path, "wb") as file:
        pickle.dump(obj, file)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a multi-label email classifier.")
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to CSV file with columns: text, label",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default=DEFAULT_MODEL_DIR,
        help="Directory where model files will be saved",
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Fraction of the dataset used for testing",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--use_lemmatization",
        action="store_true",
        help="Apply optional lemmatization during preprocessing",
    )
    args = parser.parse_args()

    print("Loading dataset...")
    df = load_dataset(args.data_path)

    print("Preprocessing email text...")
    processed_texts = clean_texts(df["text"].tolist(), use_lemmatization=args.use_lemmatization)

    print("Encoding labels...")
    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(df["label_list"])

    print("Creating train/test split...")
    x_train_text, x_test_text, y_train, y_test = train_test_split(
        processed_texts,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        shuffle=True,
    )

    print("Extracting TF-IDF features...")
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95,
    )
    x_train = vectorizer.fit_transform(x_train_text)
    x_test = vectorizer.transform(x_test_text)

    print("Training model...")
    model = OneVsRestClassifier(
        LogisticRegression(max_iter=1000, class_weight="balanced")
    )
    model.fit(x_train, y_train)

    print("Evaluating model...")
    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="micro", zero_division=0)
    recall = recall_score(y_test, y_pred, average="micro", zero_division=0)

    print("\nEvaluation Metrics")
    print("------------------")
    print(f"Subset accuracy : {accuracy:.4f}")
    print(f"Micro precision : {precision:.4f}")
    print(f"Micro recall    : {recall:.4f}")

    print("\nDetailed Classification Report")
    print("------------------------------")
    print(classification_report(y_test, y_pred, target_names=mlb.classes_, zero_division=0))

    os.makedirs(args.model_dir, exist_ok=True)

    print("Saving model files...")
    save_pickle(os.path.join(args.model_dir, "model.pkl"), model)
    save_pickle(os.path.join(args.model_dir, "vectorizer.pkl"), vectorizer)
    save_pickle(os.path.join(args.model_dir, "label_binarizer.pkl"), mlb)

    metadata = {
        "use_lemmatization": args.use_lemmatization,
        "labels": list(mlb.classes_),
    }
    save_pickle(os.path.join(args.model_dir, "metadata.pkl"), metadata)

    print(f"\nTraining complete. Files saved to: {args.model_dir}")


if __name__ == "__main__":
    main()
