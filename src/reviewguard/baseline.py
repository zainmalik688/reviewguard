"""Baseline: TF-IDF + Logistic Regression. This is the minimum score the transformer must beat.

Run: python -m reviewguard.baseline  (after preprocess)
"""

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline

from reviewguard import config
from reviewguard.evaluate import metrics, save_report

MODEL_PATH = config.MODELS_DIR / "baseline.joblib"


def build(c: float):
    return make_pipeline(
        TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(C=c, max_iter=2000, random_state=config.SEED),
    )


def train(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """Pick C on the validation set (never the test set), then return the best pipeline."""
    best, best_f1 = None, -1.0
    for c in (0.1, 1.0, 10.0):
        model = build(c).fit(train_df["text"], train_df["label"])
        f1 = f1_score(val_df["label"], model.predict(val_df["text"]))
        print(f"C={c}: validation F1 {f1:.4f}")
        if f1 > best_f1:
            best, best_f1 = model, f1
    return best


def main():
    read = lambda name: pd.read_csv(config.PROCESSED_DIR / f"{name}.csv")
    model = train(read("train"), read("val"))
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    for name in ("test", "hotel_test"):
        path = config.PROCESSED_DIR / f"{name}.csv"
        if path.exists():
            df = pd.read_csv(path)
            save_report(f"baseline_{name}", metrics(df["label"], model.predict_proba(df["text"])[:, 1]))


if __name__ == "__main__":
    main()
