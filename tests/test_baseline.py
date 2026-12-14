"""End-to-end check of the baseline on a small made-up dataset (not real reviews, not a result)."""

import random

import pandas as pd

from reviewguard.baseline import train
from reviewguard.evaluate import metrics
from reviewguard.preprocess import deduplicate, split

GENUINE = ["arrived late but works", "battery lasts two days", "strap broke after a month",
           "colour is darker than the photo", "returned it, too small for me"]
FAKE = ["best product ever highly recommend", "amazing quality love it so much",
        "perfect perfect perfect buy now", "five stars excellent seller wow",
        "absolutely the greatest item amazing"]


def make_reviews(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        label = i % 2
        words = (FAKE if label else GENUINE)
        rows.append({"text": f"{rng.choice(words)} {rng.choice(words)} item {i}", "label": label})
    return pd.DataFrame(rows)


def test_baseline_learns_a_clear_pattern_end_to_end():
    train_df, val_df, test_df = split(deduplicate(make_reviews()))
    model = train(train_df, val_df)
    result = metrics(test_df["label"], model.predict_proba(test_df["text"])[:, 1])
    assert result["n"] == len(test_df)
    assert result["f1"] > 0.9          # the made-up classes share no words, so this must be easy
