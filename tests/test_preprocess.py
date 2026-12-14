import pandas as pd

from reviewguard.preprocess import clean_text, deduplicate, split


def test_clean_text_removes_tags_and_extra_spaces():
    assert clean_text("  Great <br/>product&amp;fast   delivery ") == "Great product&fast delivery"


def test_clean_text_handles_missing_values():
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""


def test_deduplicate_drops_empty_repeats_and_conflicting_labels():
    df = pd.DataFrame({
        "text": ["Good", "good", "Bad", "Bad", "", "Mixed", "mixed"],
        "label": [0, 0, 1, 1, 0, 0, 1],
    })
    out = deduplicate(df)
    assert sorted(out["text"].str.lower()) == ["bad", "good"]


def test_split_is_70_15_15_stratified_and_disjoint():
    df = pd.DataFrame({"text": [f"review {i}" for i in range(1000)], "label": [i % 2 for i in range(1000)]})
    train, val, test = split(df)
    assert (len(train), len(val), len(test)) == (700, 150, 150)
    for part in (train, val, test):
        assert part["label"].mean() == 0.5
    texts = [set(p["text"]) for p in (train, val, test)]
    assert not (texts[0] & texts[1] or texts[0] & texts[2] or texts[1] & texts[2])
