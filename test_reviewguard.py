"""All tests in one file. Run: python -m pytest

The reviews here are made up for testing; they are not results.
"""

import zipfile

import pandas as pd
import pytest

import app as website
import detector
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


# ---------- The website and its security ----------

@pytest.fixture
def client(tmp_path, monkeypatch):
    website.app.config["DATABASE"] = tmp_path / "users.db"
    website.create_users_table()
    website.failed_logins.clear()
    monkeypatch.setattr(detector, "analyse", lambda review, **profile: {
        "label": "Likely fake", "text_probability": 90, "confidence": 90, "pieces": [(review, "")],
        "profile_level": "Not checked", "profile_reasons": []})
    return website.app.test_client()


def token(client):
    client.get("/login")  # visiting a page creates the token
    with client.session_transaction() as session:
        return session["csrf_token"]


def register(client, username="zain", password="secret123"):
    return client.post("/register", data={"username": username, "password": password,
                                          "confirm": password, "csrf_token": token(client)})


def login(client, username="zain", password="secret123"):
    return client.post("/login", data={"username": username, "password": password, "csrf_token": token(client)})


def test_home_needs_login(client):
    response = client.get("/")
    assert response.status_code == 302 and "/login" in response.location


def test_register_login_check_and_logout(client):
    register(client)
    assert login(client).status_code == 302
    page = client.post("/", data={"review": "Best ever!", "csrf_token": token(client)})
    assert b"Likely fake" in page.data
    client.post("/logout", data={"csrf_token": token(client)})
    assert client.get("/").status_code == 302


def test_password_is_stored_only_as_a_hash(client):
    register(client)
    stored = website.run_sql("SELECT password_hash FROM users WHERE username = 'zain'")[0]
    assert "secret123" not in stored


def test_wrong_password_and_unknown_user_get_the_same_message(client):
    register(client)
    wrong_password = login(client, password="wrongpass1").data
    unknown_user = login(client, username="nobody").data
    assert b"Wrong username or password." in wrong_password
    assert b"Wrong username or password." in unknown_user


def test_five_wrong_passwords_lock_login(client):
    register(client)
    for _ in range(5):
        login(client, password="wrongpass1")
    assert login(client).status_code == 429  # even the right password is refused now


def test_forms_without_the_csrf_token_are_refused(client):
    response = client.post("/login", data={"username": "zain", "password": "secret123"})
    assert response.status_code == 400


def test_weak_password_and_duplicate_username_are_refused(client):
    assert b"8 to 128 characters" in register(client, password="short").data
    register(client)
    assert b"That username is taken." in register(client).data


def test_security_headers_are_sent(client):
    headers = client.get("/login").headers
    assert headers["X-Frame-Options"] == "DENY"
    assert headers["Content-Security-Policy"] == "default-src 'self'"
