"""Step 1: clean the reviews and split them into train / validation / test.

Run:   python prepare_data.py

Needs (downloaded automatically the first time, see README "Datasets"):
    data/fake_reviews.csv     product reviews (OR = genuine, CG = fake)
    data/op_spam_v1.4.zip     hotel reviews (truthful / deceptive)

Makes:
    data/train.csv, data/val.csv, data/test.csv   (70% / 15% / 15% of product reviews)
    data/hotel_test.csv                            (all hotel reviews, only for testing)

In every file: column "text" is the review, column "label" is 0 = genuine, 1 = fake.
"""

import html
import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_FOLDER = Path(__file__).parent / "data"
SEED = 42  # the same random split every time

# Where each dataset comes from (both are free to use for study).
DOWNLOADS = {
    "fake_reviews.csv": "https://osf.io/download/3vds7/",
    "op_spam_v1.4.zip": "https://myleott.com/op_spam_v1.4.zip",
}


def download_missing_files():
    """Download a dataset only if it is not in the data folder yet."""
    DATA_FOLDER.mkdir(exist_ok=True)
    for file_name, url in DOWNLOADS.items():
        target = DATA_FOLDER / file_name
        if not target.exists():
            print(f"Downloading {file_name} ...")
            # Some sites refuse requests without a browser name, so one is sent.
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request) as response:
                target.write_bytes(response.read())


def clean_text(text):
    """Remove HTML tags and extra spaces from one review."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)              # "&amp;" -> "&"
    text = re.sub(r"<[^>]+>", " ", text)    # remove tags like <br/>
    text = re.sub(r"\s+", " ", text)        # many spaces -> one space
    return text.strip()


def load_product_reviews():
    raw = pd.read_csv(DATA_FOLDER / "fake_reviews.csv")
    labels = raw["label"].map({"OR": 0, "CG": 1})
    return pd.DataFrame({"text": raw["text_"].map(clean_text), "label": labels})


def load_hotel_reviews():
    """The hotel reviews are text files inside a zip. The folder name says if a review is fake.

    Example path: op_spam_v1.4/negative_polarity/deceptive_from_MTurk/fold1/d_hilton_1.txt
    """
    rows = []
    with zipfile.ZipFile(DATA_FOLDER / "op_spam_v1.4.zip") as archive:
        for name in archive.namelist():
            parts = name.split("/")
            if len(parts) != 5 or not name.endswith(".txt"):
                continue  # skip folders and the LICENSE file
            is_fake = parts[2].startswith("deceptive")
            text = archive.read(name).decode("utf-8", errors="replace")
            rows.append({"text": clean_text(text), "label": 1 if is_fake else 0})
    return pd.DataFrame(rows)


def remove_duplicates(reviews):
    """Drop empty reviews and repeated reviews.

    If the same text appears once as genuine and once as fake, neither label can be trusted,
    so all copies of it are dropped.
    """
    reviews = reviews[reviews["text"] != ""].copy()
    reviews["key"] = reviews["text"].str.lower()
    labels_per_text = reviews.groupby("key")["label"].nunique()
    trusted = labels_per_text[labels_per_text == 1].index
    reviews = reviews[reviews["key"].isin(trusted)]
    reviews = reviews.drop_duplicates(subset="key")
    return reviews.drop(columns="key").reset_index(drop=True)


def split_data(reviews):
    """70% train, 15% validation, 15% test. "stratify" keeps the same fake share in each part."""
    train, rest = train_test_split(reviews, test_size=0.30, stratify=reviews["label"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=SEED)
    return train, val, test


def main():
    download_missing_files()
    products = load_product_reviews()
    print(f"Product reviews: {len(products)}")
    products = remove_duplicates(products)
    print(f"After removing duplicates: {len(products)}")

    train, val, test = split_data(products)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(DATA_FOLDER / f"{name}.csv", index=False)
        print(f"  {name}: {len(part)} reviews, {part['label'].mean():.0%} fake")

    hotels = remove_duplicates(load_hotel_reviews())
    hotels.to_csv(DATA_FOLDER / "hotel_test.csv", index=False)
    print(f"Hotel reviews (test only): {len(hotels)}")


if __name__ == "__main__":
    main()
