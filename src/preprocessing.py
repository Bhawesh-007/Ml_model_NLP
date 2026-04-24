"""Utilities for cleaning text before feature extraction."""

from __future__ import annotations

import re
import string
from typing import Iterable, List

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def _try_build_lemmatizer():
    """
    Create a WordNet lemmatizer if NLTK is available.

    Returns None when NLTK is not installed or resources are unavailable.
    """
    try:
        import nltk
        from nltk.stem import WordNetLemmatizer

        try:
            nltk.data.find("corpora/wordnet")
        except LookupError:
            nltk.download("wordnet", quiet=True)

        try:
            nltk.data.find("corpora/omw-1.4")
        except LookupError:
            nltk.download("omw-1.4", quiet=True)

        return WordNetLemmatizer()
    except Exception:
        return None


def clean_text(text: str, use_lemmatization: bool = False) -> str:
    """
    Clean a single email string.

    Steps:
    - lowercase
    - remove URLs, digits, and punctuation
    - remove stopwords
    - optionally lemmatize words
    """
    if not isinstance(text, str):
        text = ""

    text = text.lower().strip()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()

    tokens = [token for token in text.split() if token not in ENGLISH_STOP_WORDS]

    if use_lemmatization:
        lemmatizer = _try_build_lemmatizer()
        if lemmatizer is not None:
            tokens = [lemmatizer.lemmatize(token) for token in tokens]

    return " ".join(tokens)


def clean_texts(texts: Iterable[str], use_lemmatization: bool = False) -> List[str]:
    """Clean many email strings using the same settings."""
    return [clean_text(text, use_lemmatization=use_lemmatization) for text in texts]
