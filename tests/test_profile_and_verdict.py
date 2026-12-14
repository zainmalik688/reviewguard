import pandas as pd

from reviewguard.profile import risk, signals
from reviewguard.verdict import combine


def history(dates, ratings, texts):
    return pd.DataFrame({"date": dates, "rating": ratings, "text": texts})


def test_normal_reviewer_is_low_risk():
    h = history(["2024-01-01", "2024-03-10", "2024-06-20"], [4, 2, 5],
                ["Nice pasta, slow service.", "Cold coffee and rude staff.", "Lovely brunch spot."])
    result = risk(h, "2024-06-20")
    assert result.level == "Low" and result.reasons == []


def test_burst_of_identical_five_star_reviews_is_high_risk():
    text = "Best place ever amazing food amazing staff must visit"
    h = history(["2024-05-01 10:00", "2024-05-01 12:00", "2024-05-01 15:00"], [5, 5, 5], [text] * 3)
    found = signals(h, "2024-05-01 15:00")
    assert found["new_account"] and found["burst"] and found["extreme_ratings"] and found["copied_text"]
    assert risk(h, "2024-05-01 15:00").level == "High"


def test_one_signal_is_medium_risk():
    h = history(["2024-05-01"], [3], ["Okay food."])
    result = risk(h, "2024-05-05")
    assert result.level == "Medium" and len(result.reasons) == 1   # only the new-account signal


def test_verdict_labels_and_uncertain_band():
    assert combine(0.9).label == "Likely fake"
    assert combine(0.1).label == "Likely genuine"
    assert combine(0.5).label == "Uncertain"


def test_profile_risk_can_move_a_borderline_score():
    assert combine(0.55, "Low").label == "Uncertain"
    assert combine(0.55, "High").label == "Likely fake"
    assert combine(0.99, "High").prob_fake == 1.0
