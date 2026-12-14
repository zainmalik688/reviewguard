"""Gradio web demo: label, confidence, highlighted words and profile risk.

Run: python -m reviewguard.app
Uses the fine-tuned RoBERTa model if it exists, otherwise the baseline.
The profile check looks a reviewer ID up in the downloaded Yelp file (no scraping).
"""

import re

import gradio as gr
import joblib
import pandas as pd

from reviewguard import config
from reviewguard.explain import explain
from reviewguard.preprocess import clean_text
from reviewguard.profile import risk
from reviewguard.verdict import combine


def load_classifier():
    """Return (name, predict_proba). predict_proba: list of texts -> [P(genuine), P(fake)]."""
    for name in (config.MAIN_MODEL, config.BACKUP_MODEL):
        path = config.MODELS_DIR / name.replace("/", "_")
        if (path / "config.json").exists():
            from reviewguard.transformer import TextClassifier
            return name, TextClassifier(path).predict_proba
    baseline = config.MODELS_DIR / "baseline.joblib"
    if baseline.exists():
        model = joblib.load(baseline)
        return "TF-IDF baseline", lambda texts: model.predict_proba(list(texts))
    raise FileNotFoundError("No trained model in models/. Run the baseline or transformer first.")


def load_yelp():
    path = config.RAW_DIR / config.COLUMN_MAP["yelp"]["file"]
    return pd.read_csv(path) if path.exists() else None


MODEL_NAME, PREDICT = load_classifier()
YELP = load_yelp()


def profile_check(reviewer_id: str):
    reviewer_id = reviewer_id.strip()
    if not reviewer_id:
        return None, "Not checked (no reviewer ID given)."
    if YELP is None:
        return None, "Not checked (Yelp data not available)."
    history = YELP[YELP["user_id"].astype(str) == reviewer_id]
    if history.empty:
        return None, "Not checked (reviewer ID not found in the Yelp data)."
    latest = pd.to_datetime(history["date"]).max()
    result = risk(history, latest)
    reasons = "\n".join(f"- {r}" for r in result.reasons) or "- No warning signs found"
    return result.level, f"**{result.level} risk**\n{reasons}"


def analyse(review: str, reviewer_id: str):
    text = clean_text(review)
    if not text:
        return "Please enter a review.", None, ""
    prob_fake = float(PREDICT([text])[0][1])
    level, profile_text = profile_check(reviewer_id)
    verdict = combine(prob_fake, level)
    words = dict(explain(text, PREDICT))
    # LIME splits words on non-word characters, so split the same way (keeping the separators).
    highlighted = [(token, "fake" if words.get(token, 0) > 0 else "genuine" if token in words else None)
                   for token in re.split(r"(\W+)", text) if token]
    summary = (f"## {verdict.label}\n"
               f"Text score (probability fake): {prob_fake:.2f}  \n"
               f"Confidence: {verdict.confidence:.0%}  \n"
               f"Model: {MODEL_NAME}  \n"
               "_This is an estimate, not proof. A person should make the final decision._")
    return summary, highlighted, profile_text


demo = gr.Interface(
    fn=analyse,
    inputs=[gr.Textbox(label="Review", lines=6),
            gr.Textbox(label="Reviewer ID (optional, from the Yelp data)")],
    outputs=[gr.Markdown(label="Result"),
             gr.HighlightedText(label="Words behind the decision",
                                color_map={"fake": "red", "genuine": "green"}),
             gr.Markdown(label="Reviewer profile")],
    title="ReviewGuard",
    description="Checks whether a review looks genuine or fake, and why.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
