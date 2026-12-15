"""Step 3: the ReviewGuard website.

Run:   python app.py      then open http://127.0.0.1:5000
"""

from flask import Flask, render_template, request

import detector

app = Flask(__name__)

MAX_REVIEW_LENGTH = 5000  # very long text is refused
SHORT_REVIEW_WORDS = 10   # shorter reviews give weak results
HISTORY_SIZE = 5          # how many recent checks to show

# Ready-made examples so you can try the site with one click.
# They come from the test set, so the model never saw them while training.
EXAMPLES = {
    "fake": {
        "review": "These clippers are probably the best ones I've ever used. I also have a large one "
                  "and a small one. I have a 32lb dog and a 36lb dog. I have had no issues with the "
                  "clippers on the dogs",
        "account_age_days": "3",
        "reviews_last_24h": "5",
    },
    "genuine": {
        "review": "Love my Henley's! Long sleeves, loose enough to be comfortable, still holding up "
                  "nicely. When I couldn't find flannel shirts that I liked or fit, I bought a bunch "
                  "of these! Would buy again!",
        "account_age_days": "900",
        "reviews_last_24h": "1",
    },
    "uncertain": {
        "review": "My dog likes this nylabone but the points on it are very sharp now that it is a "
                  "little chewed.",
    },
}

history = []  # the last few checks, newest first (kept in memory, lost on restart)


def to_number(text):
    """Turn the text from a number box into a whole number. Empty box = None."""
    text = text.strip()
    if text.isdigit():
        return int(text)
    return None


def words_of_kind(pieces, kind):
    """The highlighted words of one kind ("fake" or "genuine"), each listed once."""
    words = []
    for word, word_kind in pieces:
        if word_kind == kind and word.lower() not in words:
            words.append(word.lower())
    return words


@app.route("/", methods=["GET", "POST"])
def home():
    # What is in the form boxes. Starts empty, or filled with an example.
    form = {"review": "", "account_age_days": "", "reviews_last_24h": "",
            "extreme_ratings": False, "other_review": ""}
    example = request.args.get("example")
    if example in EXAMPLES:
        form.update(EXAMPLES[example])

    result = None
    error = None

    if request.method == "POST":  # the user pressed "Check review"
        form = {
            "review": request.form.get("review", "").strip(),
            "account_age_days": request.form.get("account_age_days", ""),
            "reviews_last_24h": request.form.get("reviews_last_24h", ""),
            "extreme_ratings": request.form.get("extreme_ratings") == "yes",
            "other_review": request.form.get("other_review", "").strip(),
        }

        if form["review"] == "":
            error = "Please paste a review first."
        elif len(form["review"]) > MAX_REVIEW_LENGTH:
            error = "The review is too long (at most 5000 characters)."
        else:
            result = detector.analyse(
                form["review"],
                account_age_days=to_number(form["account_age_days"]),
                reviews_last_24h=to_number(form["reviews_last_24h"]),
                extreme_ratings=form["extreme_ratings"],
                other_review=form["other_review"],
            )
            result["fake_words"] = words_of_kind(result["pieces"], "fake")
            result["genuine_words"] = words_of_kind(result["pieces"], "genuine")
            result["is_short"] = len(form["review"].split()) < SHORT_REVIEW_WORDS

            history.insert(0, {"label": result["label"], "score": result["text_probability"],
                               "review": form["review"][:70]})
            del history[HISTORY_SIZE:]

    profile_filled = (form["account_age_days"] or form["reviews_last_24h"]
                      or form["extreme_ratings"] or form["other_review"])
    return render_template("home.html", form=form, result=result, error=error,
                           history=history, profile_filled=profile_filled)


if __name__ == "__main__":
    app.run(debug=False)  # keep debug off: the debug page lets visitors run code
