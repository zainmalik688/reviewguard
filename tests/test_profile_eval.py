"""Runs the Yelp profile test on made-up reviewers (not real data, not a result)."""

import random

import pandas as pd

from reviewguard.profile_eval import SIGNALS, add_signals, evaluate, grouped_split


def make_yelp(users: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for u in range(users):
        fake = u % 2 == 1
        start = pd.Timestamp("2023-01-01") + pd.Timedelta(days=rng.randint(0, 300))
        for k in range(4):
            gap = pd.Timedelta(hours=2 * k) if fake else pd.Timedelta(days=40 * k)
            text = ("amazing best place wow must visit" if fake
                    else rng.choice(["slow service but tasty", "noisy room, kind staff", "parking was hard"]))
            rows.append({"user_id": f"u{u}", "date": start + gap, "rating": 5 if fake else rng.choice([2, 3, 4]),
                         "text": f"{text} {u} {k}", "label": int(fake)})
    return pd.DataFrame(rows)


def test_signals_use_only_earlier_reviews():
    df = add_signals(make_yelp(users=2))
    first_fake = df[(df["user_id"] == "u1")].iloc[0]
    assert first_fake["burst"] == 0          # nothing before the first review
    last_fake = df[(df["user_id"] == "u1")].iloc[-1]
    assert last_fake["burst"] == 1 and last_fake["extreme_ratings"] == 1


def test_split_keeps_each_reviewer_in_one_part():
    train, val, test = grouped_split(make_yelp())
    users = [set(part["user_id"]) for part in (train, val, test)]
    assert not (users[0] & users[1] or users[0] & users[2] or users[1] & users[2])


def test_evaluate_returns_all_three_comparisons():
    result = evaluate(make_yelp())
    for name in ("text_only", "text_plus_profile_rule", "text_plus_profile_learned"):
        assert 0 <= result[name]["f1"] <= 1
    assert set(result["signal_weights"]) == {"text_score", *SIGNALS}
