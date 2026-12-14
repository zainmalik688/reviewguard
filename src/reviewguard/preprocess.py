"""Clean review text, remove duplicates, and make the 70/15/15 split.

Run: python -m reviewguard.preprocess
Writes data/processed/{train,val,test}.csv (product reviews) and hotel_test.csv (hotel reviews).
"""

import html
import re

import pandas as pd
from sklearn.model_selection import train_test_split

from reviewguard import config

TAG = re.compile(r"<[^>]+>")
SPACES = re.compile(r"\s+")


def clean_text(text) -> str:
    """Remove HTML tags and extra spaces. Case and punctuation are kept (the transformer uses them)."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = TAG.sub(" ", text)
    return SPACES.sub(" ", text).strip()


def load(name: str) -> pd.DataFrame:
    """Read one raw dataset and return it with the common columns `text` and `label`."""
    spec = config.COLUMN_MAP[name]
    path = config.RAW_DIR / spec["file"]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See data/README.md.")
    raw = pd.read_csv(path)
    df = pd.DataFrame({
        "text": raw[spec["text"]].map(clean_text),
        "label": raw[spec["label"]].map(spec["labels"]),
    })
    unknown = df["label"].isna().sum()
    if unknown:
        raise ValueError(f"{name}: {unknown} rows have a label not in COLUMN_MAP.")
    df["label"] = df["label"].astype(int)
    return df


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Drop empty texts and duplicates. A text that appears with both labels is dropped entirely."""
    df = df[df["text"] != ""].copy()
    key = df["text"].str.lower()
    labels_per_text = df.groupby(key)["label"].transform("nunique")
    df = df[labels_per_text == 1]
    df = df.loc[~df["text"].str.lower().duplicated()]
    return df.reset_index(drop=True)


def split(df: pd.DataFrame, seed: int = config.SEED):
    """Stratified 70/15/15 split. Must run after deduplicate, so no text is in two splits."""
    train, rest = train_test_split(
        df, test_size=config.VAL_SHARE + config.TEST_SHARE, stratify=df["label"], random_state=seed)
    test_part = config.TEST_SHARE / (config.VAL_SHARE + config.TEST_SHARE)
    val, test = train_test_split(rest, test_size=test_part, stratify=rest["label"], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def main():
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    products = load("fake_reviews")
    before = len(products)
    products = deduplicate(products)
    print(f"Product reviews: {before} rows, {len(products)} after cleaning and de-duplication")
    for part, frame in zip(["train", "val", "test"], split(products)):
        frame.to_csv(config.PROCESSED_DIR / f"{part}.csv", index=False)
        print(f"  {part}: {len(frame)} rows, fake share {frame['label'].mean():.3f}")

    try:
        hotels = deduplicate(load("op_spam"))
    except FileNotFoundError as error:
        print(f"Hotel test set skipped: {error}")
        return
    # The hotel reviews are never used for training: the whole set is the out-of-domain test.
    hotels.to_csv(config.PROCESSED_DIR / "hotel_test.csv", index=False)
    print(f"Hotel reviews (out-of-domain test): {len(hotels)} rows")


if __name__ == "__main__":
    main()
