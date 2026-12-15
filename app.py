"""Step 3: the ReviewGuard website.

Run:   python app.py      then open http://127.0.0.1:5000
"""

from flask import Flask, render_template, request

import detector

app = Flask(__name__)

MAX_REVIEW_LENGTH = 5000  # very long text is refused


def read_number(field_name):
    """Read a whole number from the form. Returns None if the box was left empty."""
    value = request.form.get(field_name, "").strip()
    if value.isdigit():
        return int(value)
    return None


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    error = None
    review = ""

    if request.method == "POST":  # the user pressed "Check review"
        review = request.form.get("review", "").strip()

        if review == "":
            error = "Please paste a review."
        elif len(review) > MAX_REVIEW_LENGTH:
            error = "The review is too long (at most 5000 characters)."
        else:
            result = detector.analyse(
                review,
                account_age_days=read_number("account_age_days"),
                reviews_last_24h=read_number("reviews_last_24h"),
                extreme_ratings=request.form.get("extreme_ratings") == "yes",
                other_review=request.form.get("other_review", "").strip(),
            )

    return render_template("home.html", result=result, error=error, review=review)


if __name__ == "__main__":
    app.run(debug=False)  # keep debug off: the debug page lets visitors run code
