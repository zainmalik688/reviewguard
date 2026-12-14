"""Profile test (proposal §5): on the Yelp data, does text + profile beat text only?

Run: python -m reviewguard.profile_eval  (needs data/raw/yelp.csv, see data/README.md)
Writes reports/profile_test.json with three rows: text only, text + profile rule (the demo's
provisional shift) and text + profile learned (logistic regression on the text score and signals).

The split is grouped by reviewer, so no reviewer appears in two splits.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, cross_val_predict

from reviewguard import config
from reviewguard.baseline import train
from reviewguard.evaluate import metrics, save_report
from reviewguard.preprocess import clean_text
from reviewguard.profile import REASONS, signals
from reviewguard.verdict import combine

SIGNALS = list(REASONS)        # new_account, burst, extreme_ratings, copied_text
HISTORY_LIMIT = 20             # the copied-text check compares at most this many recent reviews


def load_yelp() -> pd.DataFrame:
    spec = config.COLUMN_MAP["yelp"]
    raw = pd.read_csv(config.RAW_DIR / spec["file"])
    df = pd.DataFrame({
        "user_id": raw["user_id"].astype(str),
        "date": pd.to_datetime(raw["date"]),
        "rating": raw["rating"],
        "text": raw[spec["text"]].map(clean_text),
        "label": raw[spec["label"]].map(spec["labels"]),
    })
    return df[df["text"] != ""].dropna(subset=["label"]).astype({"label": int}).reset_index(drop=True)


def add_signals(df: pd.DataFrame) -> pd.DataFrame:
    """For each review, the reviewer's signals using only their reviews up to that one."""
    df = df.sort_values(["user_id", "date"]).reset_index(drop=True)
    rows = []
    for _, group in df.groupby("user_id", sort=False):
        for i in range(len(group)):
            history = group.iloc[max(0, i + 1 - HISTORY_LIMIT):i + 1]
            # Account age counts from the reviewer's very first review, not the limited window.
            found = signals(history, group["date"].iloc[i])
            found["new_account"] = (group["date"].iloc[i] - group["date"].iloc[0]).days < config.NEW_ACCOUNT_DAYS
            rows.append({key: int(found[key]) for key in SIGNALS})
    return pd.concat([df, pd.DataFrame(rows)], axis=1)


def level(row) -> str:
    count = sum(row[key] for key in SIGNALS)
    return "Low" if count == 0 else "Medium" if count == 1 else "High"


def grouped_split(df: pd.DataFrame, seed: int = config.SEED):
    """70/15/15 by reviewer."""
    outer = GroupShuffleSplit(n_splits=1, test_size=config.VAL_SHARE + config.TEST_SHARE, random_state=seed)
    train_idx, rest_idx = next(outer.split(df, groups=df["user_id"]))
    rest = df.iloc[rest_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=config.TEST_SHARE / (config.VAL_SHARE + config.TEST_SHARE),
                              random_state=seed)
    val_idx, test_idx = next(inner.split(rest, groups=rest["user_id"]))
    return df.iloc[train_idx], rest.iloc[val_idx], rest.iloc[test_idx]


def evaluate(df: pd.DataFrame) -> dict:
    df = add_signals(df)
    train_df, val_df, test_df = grouped_split(df)
    text_model = train(train_df, val_df)
    test_prob = text_model.predict_proba(test_df["text"])[:, 1]

    # The learned combiner is trained on out-of-fold text scores, so it never sees a score the
    # text model made on its own training reviews.
    train_prob = cross_val_predict(text_model, train_df["text"], train_df["label"], cv=5,
                                   method="predict_proba")[:, 1]
    features = lambda prob, part: np.column_stack([prob, part[SIGNALS].to_numpy()])
    combiner = LogisticRegression(max_iter=1000, random_state=config.SEED)
    combiner.fit(features(train_prob, train_df), train_df["label"])

    rule_prob = [combine(p, level(row)).prob_fake for p, (_, row) in zip(test_prob, test_df.iterrows())]
    return {
        "text_only": metrics(test_df["label"], test_prob),
        "text_plus_profile_rule": metrics(test_df["label"], rule_prob),
        "text_plus_profile_learned": metrics(
            test_df["label"], combiner.predict_proba(features(test_prob, test_df))[:, 1]),
        "signal_weights": dict(zip(["text_score", *SIGNALS], np.round(combiner.coef_[0], 4).tolist())),
        "reviewers": {"train": int(train_df["user_id"].nunique()), "test": int(test_df["user_id"].nunique())},
    }


def main():
    result = evaluate(load_yelp())
    for name in ("text_only", "text_plus_profile_rule", "text_plus_profile_learned"):
        save_report(f"profile_{name}_yelp_test", result[name])
    save_report("profile_details", {k: result[k] for k in ("signal_weights", "reviewers")})


if __name__ == "__main__":
    main()
