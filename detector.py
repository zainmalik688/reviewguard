"""Judges one review: fake probability, highlighted words, reviewer profile risk, final verdict.

The website (app.py) calls analyse(). Everything here is plain Python so it is easy to follow.
"""

import re
from pathlib import Path

import joblib
from lime.lime_text import LimeTextExplainer

MODEL_FILE = Path(__file__).parent / "models" / "baseline.joblib"

# A fake probability between these two numbers is shown as "Uncertain".
UNCERTAIN_LOW = 0.40
UNCERTAIN_HIGH = 0.60

# How much a risky reviewer profile raises the fake probability.
PROFILE_SHIFT = {"Low": 0.0, "Medium": 0.05, "High": 0.10, "Not checked": 0.0}

# Profile rules (from the proposal; the numbers were chosen for this project).
NEW_ACCOUNT_DAYS = 30      # younger accounts are suspicious
BURST_COUNT = 3            # this many reviews in 24 hours is a burst
COPY_SIMILARITY = 0.8      # 80% of the same words = copied text

model = None  # loaded the first time it is needed


def load_model():
    global model
    if model is None:
        if not MODEL_FILE.exists():
            raise FileNotFoundError("No model found. Run: python prepare_data.py, then python train_baseline.py")
        model = joblib.load(MODEL_FILE)
    return model


def fake_probability(text):
    """A number from 0 (surely genuine) to 1 (surely fake)."""
    return float(load_model().predict_proba([text])[0][1])


def explain_words(text, how_many=8):
    """LIME: which words pushed the decision. Positive weight = pushes towards fake."""
    explainer = LimeTextExplainer(class_names=["genuine", "fake"], random_state=42)
    explanation = explainer.explain_instance(text, load_model().predict_proba,
                                             num_features=how_many, num_samples=500)
    return dict(explanation.as_list())


def highlight(text, word_weights):
    """Split the review into pieces and mark each important word as "fake" or "genuine"."""
    pieces = []
    for piece in re.split(r"(\W+)", text):  # keeps spaces and punctuation as their own pieces
        if piece in word_weights:
            pieces.append((piece, "fake" if word_weights[piece] > 0 else "genuine"))
        elif piece:
            pieces.append((piece, ""))
    return pieces


def word_similarity(text_a, text_b):
    """Share of words the two texts have in common (0 = none, 1 = the same words)."""
    words_a = set(re.findall(r"[a-z0-9']+", text_a.lower()))
    words_b = set(re.findall(r"[a-z0-9']+", text_b.lower()))
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


def profile_risk(review, account_age_days=None, reviews_last_24h=None,
                 extreme_ratings=False, other_review=""):
    """Check the reviewer's public profile. Returns (level, reasons).

    Only the information the user filled in is checked. Nothing filled in = "Not checked".
    """
    if account_age_days is None and reviews_last_24h is None and not extreme_ratings and not other_review:
        return "Not checked", []

    reasons = []
    if account_age_days is not None and account_age_days < NEW_ACCOUNT_DAYS:
        reasons.append(f"The account is new (less than {NEW_ACCOUNT_DAYS} days old)")
    if reviews_last_24h is not None and reviews_last_24h >= BURST_COUNT:
        reasons.append(f"{reviews_last_24h} reviews posted in 24 hours")
    if extreme_ratings:
        reasons.append("Always gives 5 stars or always 1 star")
    if other_review and word_similarity(review, other_review) >= COPY_SIMILARITY:
        reasons.append("Uses the same wording as another of their reviews")

    if len(reasons) == 0:
        return "Low", reasons
    if len(reasons) == 1:
        return "Medium", reasons
    return "High", reasons


def final_verdict(probability, profile_level):
    """Combine the text score with the profile. Returns (label, fake probability)."""
    probability = probability + PROFILE_SHIFT[profile_level]
    probability = min(1.0, max(0.0, probability))  # keep it between 0 and 1
    if probability >= UNCERTAIN_HIGH:
        return "Likely fake", probability
    if probability <= UNCERTAIN_LOW:
        return "Likely genuine", probability
    return "Uncertain", probability


def percent(number):
    """Turn 0-1 into a percentage from 1 to 99. A model is never 0% or 100% sure."""
    return min(99, max(1, round(number * 100)))


def analyse(review, **profile):
    """Everything the website shows for one review."""
    text_probability = fake_probability(review)
    level, reasons = profile_risk(review, **profile)
    label, probability = final_verdict(text_probability, level)
    # Confidence = how sure the model is of the label shown.
    confidence = probability if label == "Likely fake" else 1 - probability
    return {
        "label": label,
        "text_probability": percent(text_probability),
        "confidence": percent(confidence),
        "pieces": highlight(review, explain_words(review)),
        "profile_level": level,
        "profile_reasons": reasons,
    }
