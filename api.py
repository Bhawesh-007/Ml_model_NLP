"""Optional Flask API for serving email classification predictions."""

from __future__ import annotations

from flask import Flask, jsonify, request

from predict import predict_labels


app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    """Simple health check endpoint."""
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict labels for one or more emails.

    Accepted JSON:
    - {"text": "single email"}
    - {"texts": ["email one", "email two"]}
    """
    payload = request.get_json(silent=True) or {}

    if "text" in payload and isinstance(payload["text"], str):
        texts = [payload["text"]]
    elif "texts" in payload and isinstance(payload["texts"], list):
        texts = [text for text in payload["texts"] if isinstance(text, str)]
    else:
        return jsonify({"error": "Provide either 'text' or 'texts' in JSON body."}), 400

    predictions = predict_labels(texts)
    return jsonify({"predictions": predictions})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
