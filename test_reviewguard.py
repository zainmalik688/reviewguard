"""All tests in one file. Run: python -m pytest

The reviews here are made up for testing; they are not results.
"""

import zipfile

import pandas as pd
import pytest

import app as website
import detector
import llm_compare
import prepare_data
import train_baseline


# ---------- Step 1: preparing data ----------

def test_clean_text_removes_tags_and_extra_spaces():
    assert prepare_data.clean_text("  Great <br/>product&amp;fast   delivery ") == "Great product&fast delivery"
    assert prepare_data.clean_text(None) == ""


def test_remove_duplicates_drops_repeats_and_conflicting_labels():
    reviews = pd.DataFrame({"text": ["Good", "good", "Bad", "", "Mixed", "mixed"],
                            "label": [0, 0, 1, 0, 0, 1]})
    kept = prepare_data.remove_duplicates(reviews)
    assert sorted(kept["text"].str.lower()) == ["bad", "good"]


def test_split_is_70_15_15_with_no_review_in_two_parts():
    reviews = pd.DataFrame({"text": [f"review {i}" for i in range(1000)], "label": [i % 2 for i in range(1000)]})
    train, val, test = prepare_data.split_data(reviews)
    assert (len(train), len(val), len(test)) == (700, 150, 150)
    assert set(train["text"]).isdisjoint(val["text"])
    assert set(train["text"]).isdisjoint(test["text"])


def test_hotel_labels_come_from_folder_names(tmp_path, monkeypatch):
    with zipfile.ZipFile(tmp_path / "op_spam_v1.4.zip", "w") as archive:
        archive.writestr("op_spam_v1.4/LICENSE", "licence")
        archive.writestr("op_spam_v1.4/negative_polarity/deceptive_from_MTurk/fold1/d_a_1.txt", "Bad stay.")
        archive.writestr("op_spam_v1.4/positive_polarity/truthful_from_TripAdvisor/fold2/t_b_1.txt", "Lovely.")
    monkeypatch.setattr(prepare_data, "DATA_FOLDER", tmp_path)
    hotels = prepare_data.load_hotel_reviews().set_index("text")
    assert hotels.loc["Bad stay.", "label"] == 1
    assert hotels.loc["Lovely.", "label"] == 0


# ---------- Step 2: the baseline ----------

def test_baseline_learns_a_clear_pattern():
    genuine = ["arrived late but works", "battery lasts two days", "strap broke after a month"]
    fake = ["best product ever wow", "amazing quality love it", "perfect buy now five stars"]
    rows = [{"text": f"{(fake if i % 2 else genuine)[i % 3]} item {i}", "label": i % 2} for i in range(300)]
    train, val, test = prepare_data.split_data(pd.DataFrame(rows))
    model = train_baseline.train(train, val)
    scores = train_baseline.measure(test["label"], model.predict_proba(test["text"])[:, 1])
    assert scores["f1"] > 0.9


def test_measure_on_a_small_example():
    scores = train_baseline.measure([0, 0, 1, 1], [0.1, 0.6, 0.8, 0.4])
    assert scores["accuracy"] == 0.5
    assert scores["confusion_matrix"] == [[1, 1], [1, 1]]


# ---------- The detector ----------

def test_profile_levels():
    assert detector.profile_risk("text") == ("Not checked", [])
    assert detector.profile_risk("text", account_age_days=400)[0] == "Low"
    assert detector.profile_risk("text", account_age_days=5)[0] == "Medium"
    level, reasons = detector.profile_risk("same words here", account_age_days=5, reviews_last_24h=4,
                                           extreme_ratings=True, other_review="same words here")
    assert level == "High" and len(reasons) == 4


def test_final_verdict_and_uncertain_band():
    assert detector.final_verdict(0.9, "Not checked")[0] == "Likely fake"
    assert detector.final_verdict(0.1, "Not checked")[0] == "Likely genuine"
    assert detector.final_verdict(0.5, "Not checked")[0] == "Uncertain"
    assert detector.final_verdict(0.55, "High")[0] == "Likely fake"   # a risky profile tips it
    assert detector.final_verdict(0.99, "High")[1] == 1.0             # never above 1


def test_highlight_marks_only_important_words():
    pieces = detector.highlight("Great, great product", {"Great": 0.3, "product": -0.2})
    assert ("Great", "fake") in pieces and ("product", "genuine") in pieces and ("great", "") in pieces


# ---------- The website ----------

def fake_analyse(review, **profile):
    """Stands in for the real detector, so the website tests do not need a trained model."""
    return {"label": "Likely fake", "text_probability": 90, "confidence": 90,
            "pieces": [(review, "")], "profile_level": "Not checked", "profile_reasons": []}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(detector, "analyse", fake_analyse)
    website.history.clear()  # start every test with no recent checks
    return website.app.test_client()


def test_home_page_opens(client):
    page = client.get("/")
    assert page.status_code == 200
    assert b"Check a review" in page.data


def test_checking_a_review_shows_the_result(client):
    page = client.post("/", data={"review": "Best product ever!"})
    assert b"Likely fake" in page.data


def test_empty_review_shows_an_error(client):
    page = client.post("/", data={"review": "   "})
    assert b"Please paste a review first." in page.data


def test_too_long_review_shows_an_error(client):
    page = client.post("/", data={"review": "a" * 5001})
    assert b"too long" in page.data


def test_example_button_fills_the_form(client):
    page = client.get("/?example=fake")
    assert b"These clippers are probably" in page.data


def test_form_keeps_what_the_user_typed(client):
    page = client.post("/", data={"review": "Nice shoes, very comfy.", "account_age_days": "12"})
    assert b"Nice shoes, very comfy." in page.data
    assert b'value="12"' in page.data


def test_recent_checks_keep_only_the_last_five(client):
    for number in range(7):
        client.post("/", data={"review": f"review number {number}"})
    assert len(website.history) == 5
    assert website.history[0]["review"] == "review number 6"


def test_words_of_kind_lists_each_word_once():
    pieces = [("Great", "fake"), (" ", ""), ("great", "fake"), (" ", ""), ("box", "genuine")]
    assert website.words_of_kind(pieces, "fake") == ["great"]
    assert website.words_of_kind(pieces, "genuine") == ["box"]


def test_percent_is_never_0_or_100():
    assert detector.percent(0.0) == 1
    assert detector.percent(0.999) == 99
    assert detector.percent(0.5) == 50


# ---------- The LLM comparison (no internet needed) ----------

def test_llm_answer_is_read_as_a_label():
    assert llm_compare.answer_to_label("FAKE") == 1
    assert llm_compare.answer_to_label(" genuine.\n") == 0
    assert llm_compare.answer_to_label("I am not sure") is None


def test_prompt_has_the_examples_and_the_new_review():
    examples = pd.DataFrame({"text": ["Great!", "Bad item."], "label": [1, 0]})
    prompt = llm_compare.build_prompt(examples, "Nice shoes.")
    assert "Review: Great!\nAnswer: FAKE" in prompt
    assert "Review: Bad item.\nAnswer: GENUINE" in prompt
    assert prompt.endswith("Review: Nice shoes.\nAnswer:")
