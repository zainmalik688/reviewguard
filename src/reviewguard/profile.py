"""Reviewer profile risk score from public review history (proposal §9).

Signals: account age, review bursts, rating pattern, copied text.
The Yelp data has no account creation date, so account age is estimated from the reviewer's
first review. The risk level does not prove a review is fake; a human makes the final decision.
"""

import re
from dataclasses import dataclass, field

import pandas as pd

from reviewguard import config


@dataclass
class ProfileRisk:
    level: str                         # "Low", "Medium" or "High"
    reasons: list = field(default_factory=list)


def _words(text: str) -> set:
    return set(re.findall(r"[a-z0-9']+", str(text).lower()))


def _similar(a: set, b: set) -> bool:
    if not a or not b:
        return False
    return len(a & b) / len(a | b) >= config.COPY_SIMILARITY


def signals(history: pd.DataFrame, review_date) -> dict:
    """Compute the four signals for one reviewer.

    `history`: that reviewer's reviews up to and including the checked one,
    with columns `date`, `rating`, `text`. `review_date`: date of the checked review.
    """
    history = history.assign(date=pd.to_datetime(history["date"])).sort_values("date")
    review_date = pd.to_datetime(review_date)

    account_age_days = (review_date - history["date"].iloc[0]).days

    times = history["date"].tolist()
    window = pd.Timedelta(hours=config.BURST_WINDOW_HOURS)
    max_in_window = max(sum(1 for t in times[i:] if t - start <= window)
                        for i, start in enumerate(times))

    ratings = history["rating"]
    all_extreme = (len(ratings) >= config.EXTREME_MIN_REVIEWS
                   and (ratings.eq(5).all() or ratings.eq(1).all()))

    word_sets = [_words(t) for t in history["text"]]
    copied = any(_similar(word_sets[i], word_sets[j])
                 for i in range(len(word_sets)) for j in range(i + 1, len(word_sets)))

    return {
        "new_account": account_age_days < config.NEW_ACCOUNT_DAYS,
        "burst": max_in_window >= config.BURST_COUNT,
        "extreme_ratings": bool(all_extreme),
        "copied_text": copied,
        "account_age_days": account_age_days,
        "max_reviews_in_window": max_in_window,
    }


REASONS = {
    "new_account": "Account is new (first review less than {} days earlier)".format(config.NEW_ACCOUNT_DAYS),
    "burst": "Many reviews posted within {} hours".format(config.BURST_WINDOW_HOURS),
    "extreme_ratings": "Always gives 5 stars or always 1 star",
    "copied_text": "Same wording used in more than one review",
}


def risk(history: pd.DataFrame, review_date) -> ProfileRisk:
    """0 signals = Low, 1 = Medium, 2 or more = High (provisional rule)."""
    found = signals(history, review_date)
    reasons = [text for key, text in REASONS.items() if found[key]]
    level = "Low" if not reasons else "Medium" if len(reasons) == 1 else "High"
    return ProfileRisk(level, reasons)
