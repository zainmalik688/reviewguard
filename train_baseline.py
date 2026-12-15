"""Step 2: train the baseline model (TF-IDF + Logistic Regression) and test it.

Run:   python train_baseline.py      (after prepare_data.py)

Makes:
    models/baseline.joblib           the trained model, used by the website
    results/baseline_results.json    the measured scores
"""

import json
from datetime import date
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline

FOLDER = Path(__file__).parent
DATA_FOLDER = FOLDER / "data"
MODEL_FILE = FOLDER / "models" / "baseline.joblib"
RESULTS_FILE = FOLDER / "results" / "baseline_results.json"


def build_model(c):
    """TF-IDF turns text into word scores; Logistic Regression learns which words mean "fake".

    c controls how closely the model fits the training data (bigger = closer fit).
    """
    return make_pipeline(
        TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(C=c, max_iter=2000),
    )


def train(train_data, val_data):
    """Try a few values of c and keep the one with the best F1 on the validation data.

    The test data is never used here, so the final test stays fair.
    """
    best_model, best_f1 = None, -1
    for c in [0.1, 1, 10, 100]:
        model = build_model(c).fit(train_data["text"], train_data["label"])
        f1 = f1_score(val_data["label"], model.predict(val_data["text"]))
        print(f"c = {c}: validation F1 = {f1:.4f}")
        if f1 > best_f1:
            best_model, best_f1 = model, f1
    return best_model


def measure(true_labels, fake_probabilities):
    """All the scores from the proposal. A probability of 0.5 or more counts as "fake"."""
    predicted = [1 if p >= 0.5 else 0 for p in fake_probabilities]
    return {
        "reviews": len(true_labels),
        "accuracy": round(accuracy_score(true_labels, predicted), 4),
        "precision": round(precision_score(true_labels, predicted, zero_division=0), 4),
        "recall": round(recall_score(true_labels, predicted, zero_division=0), 4),
        "f1": round(f1_score(true_labels, predicted, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(true_labels, fake_probabilities), 4),
        # [[genuine called genuine, genuine called fake], [fake called genuine, fake called fake]]
        "confusion_matrix": confusion_matrix(true_labels, predicted, labels=[0, 1]).tolist(),
    }


def main():
    train_data = pd.read_csv(DATA_FOLDER / "train.csv")
    val_data = pd.read_csv(DATA_FOLDER / "val.csv")
    model = train(train_data, val_data)

    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_FILE)

    results = {"measured_on": str(date.today()), "model": "TF-IDF + Logistic Regression",
               "c": model[-1].C}
    for name in ["test", "hotel_test"]:
        data = pd.read_csv(DATA_FOLDER / f"{name}.csv")
        results[name] = measure(data["label"], model.predict_proba(data["text"])[:, 1])
        print(f"{name}: accuracy {results[name]['accuracy']}, F1 {results[name]['f1']}, "
              f"ROC-AUC {results[name]['roc_auc']}")

    RESULTS_FILE.parent.mkdir(exist_ok=True)
    RESULTS_FILE.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
