# Machine Learning Email Classifier

This project trains a simple multi-label email classifier using:

- Python
- scikit-learn
- TF-IDF features
- Logistic Regression

It predicts one or more labels for an email, such as:

- `spam`
- `urgent`
- `deadline`
- `action`
- `fyi`

## Project Structure

```text
New project/
|-- data/
|   `-- sample_emails.csv
|-- models/
|   `-- (created after training)
|-- src/
|   |-- __init__.py
|   `-- preprocessing.py
|-- api.py
|-- predict.py
|-- requirements.txt
|-- train.py
`-- README.md
```

## Dataset Format

Use a CSV file with these columns:

- `text`: email content
- `label`: one or more labels separated by `|`

Example:

```csv
text,label
"Win a free vacation now by clicking this link","spam"
"Please send the updated sales report before 5 PM today","urgent|action|deadline"
"FYI: The client meeting has been moved to next Monday","fyi"
```

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Train the Model

Run:

```bash
python train.py --data_path data/sample_emails.csv
```

Optional arguments:

```bash
python train.py --data_path data/sample_emails.csv --test_size 0.2 --use_lemmatization
```

After training, the following files will be saved inside `models/`:

- `model.pkl`
- `vectorizer.pkl`
- `label_binarizer.pkl`

## Predict on New Emails

Example:

```bash
python predict.py --text "Reminder: please review the contract and reply before tomorrow noon."
```

You can also pass multiple emails:

```bash
python predict.py --text "Claim your free reward now!" "FYI: office will remain closed on Friday."
```

## Run the Optional Flask API

Start the server:

```bash
python api.py
```

Then send a request:

```bash
curl -X POST http://127.0.0.1:5000/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"text\":\"Please submit the final draft by tonight.\"}"
```

Expected response:

```json
{
  "predictions": [
    {
      "text": "Please submit the final draft by tonight.",
      "labels": ["deadline", "action", "urgent"]
    }
  ]
}
```

## Notes

- The project supports multi-label classification.
- Stopword removal is enabled.
- Lemmatization is optional and uses NLTK when requested.
- If NLTK resources are missing, the code downloads them automatically.

