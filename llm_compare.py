"""Step 4: compare a few-shot LLM (Google Gemini) with the baseline on the same reviews.

Before running:
    1. Get a free key at https://aistudio.google.com/apikey
    2. Make a file called .env in this folder with one line:   GEMINI_API_KEY=your-key
       (.env is in .gitignore, so the key is never put on GitHub)

Run:   python llm_compare.py
Makes: results/llm_results.json

"Few-shot" means the LLM is shown a few labelled examples in the prompt, then ask about a new review.
The LLM is not trained on this data at all.
"""

import json
import os
import time
import urllib.error
import urllib.request
from datetime import date

import joblib
import pandas as pd

from train_baseline import DATA_FOLDER, FOLDER, MODEL_FILE, measure

MODEL = "gemini-3.1-flash-lite"   # a fast model on Google's free plan
REVIEWS_PER_TEST_SET = 100        # 100 product + 100 hotel reviews = 200 requests
PAUSE_SECONDS = 5                 # the free plan allows about 15 requests per minute
SEED = 42
RESULTS_FILE = FOLDER / "results" / "llm_results.json"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"


def read_api_key():
    """Read the key from the GEMINI_API_KEY setting or from the .env file. Never print it."""
    key = os.environ.get("GEMINI_API_KEY", "")
    env_file = FOLDER / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("GEMINI_API_KEY="):
                key = line.split("=", 1)[1].strip()
    if not key:
        raise SystemExit("No API key found. Put GEMINI_API_KEY=your-key in a file called .env")
    return key


def build_prompt(examples, review):
    """The question sent to the LLM: a short instruction, 4 labelled examples, then the new review."""
    lines = ["Decide if each online review is GENUINE (written by a real customer) or FAKE.",
             "Answer with one word only: GENUINE or FAKE.", ""]
    for _, example in examples.iterrows():
        answer = "FAKE" if example["label"] == 1 else "GENUINE"
        lines += [f"Review: {example['text']}", f"Answer: {answer}", ""]
    lines += [f"Review: {review}", "Answer:"]
    return "\n".join(lines)


def ask_gemini(prompt, key):
    """Send one prompt to Gemini and return its text answer."""
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 5}}
    request = urllib.request.Request(
        URL, data=json.dumps(body).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", "x-goog-api-key": key})  # key in a header, not the URL

    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                reply = json.loads(response.read())
            return reply["candidates"][0]["content"]["parts"][0]["text"]
        except urllib.error.HTTPError as error:
            if error.code == 429:  # too many requests: wait and try again
                print("  Free-plan limit reached, waiting 60 seconds...")
                time.sleep(60)
            else:
                raise SystemExit(f"Gemini refused the request (HTTP {error.code}). Check the key and the model name.")
        except (KeyError, IndexError):
            return ""  # no usable answer (for example, blocked by Google's safety filter)
    return ""


def answer_to_label(answer):
    """FAKE -> 1, GENUINE -> 0, anything else -> None (counted as "unclear")."""
    answer = answer.strip().upper()
    if answer.startswith("FAKE"):
        return 1
    if answer.startswith("GENUINE"):
        return 0
    return None


def test_one_set(name, examples, key, baseline):
    """Ask Gemini about a sample of one test set and score it next to the baseline."""
    data = pd.read_csv(DATA_FOLDER / f"{name}.csv")
    sample = data.groupby("label").sample(REVIEWS_PER_TEST_SET // 2, random_state=SEED)  # half fake, half genuine

    llm_labels = []
    for number, review in enumerate(sample["text"], start=1):
        label = answer_to_label(ask_gemini(build_prompt(examples, review), key))
        llm_labels.append(label)
        print(f"  {name}: {number}/{len(sample)}")
        time.sleep(PAUSE_SECONDS)

    # An unclear answer is counted as wrong, so the LLM gets no free points.
    true_labels = sample["label"].tolist()
    llm_guesses = [guess if guess is not None else 1 - truth for guess, truth in zip(llm_labels, true_labels)]

    return {
        "llm": {**measure(true_labels, llm_guesses), "unclear_answers": llm_labels.count(None)},
        "baseline": measure(true_labels, baseline.predict_proba(sample["text"])[:, 1]),
    }


def main():
    key = read_api_key()
    baseline = joblib.load(MODEL_FILE)

    # 4 examples from the training set (2 fake, 2 genuine), short ones to keep the prompt small.
    train = pd.read_csv(DATA_FOLDER / "train.csv")
    train = train[train["text"].str.split().str.len().between(20, 60)]
    examples = train.groupby("label").sample(2, random_state=SEED).sample(frac=1, random_state=SEED)

    results = {"measured_on": str(date.today()), "llm_model": MODEL, "shots": len(examples),
               "note": "Same reviews for both models. The LLM gives yes/no answers, so its ROC-AUC uses those."}
    for name in ["test", "hotel_test"]:
        results[name] = test_one_set(name, examples, key, baseline)
        print(f"{name}: LLM F1 {results[name]['llm']['f1']:.3f}, baseline F1 {results[name]['baseline']['f1']:.3f}")

    RESULTS_FILE.write_text(json.dumps(results, indent=2))
    print(f"Saved {RESULTS_FILE}")


if __name__ == "__main__":
    main()
