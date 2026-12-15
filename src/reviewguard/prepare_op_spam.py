"""Turn the Deceptive Opinion Spam v1.4 zip (folders of .txt files) into data/raw/op_spam.csv.

Run: python -m reviewguard.prepare_op_spam  (needs data/raw/op_spam_v1.4.zip)
The zip is read directly; nothing is extracted to disk.
Licence of the corpus: CC BY-NC-SA 3.0 (non-commercial use, cite Ott et al. 2011).
"""

import zipfile
from pathlib import Path

import pandas as pd

from reviewguard import config

ZIP_NAME = "op_spam_v1.4.zip"


def read_zip(path: Path) -> pd.DataFrame:
    """One row per review: text, deceptive (truthful/deceptive), polarity, hotel, fold."""
    rows = []
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            # op_spam_v1.4/<polarity>_polarity/<truthful|deceptive>_from_<source>/fold<k>/<file>.txt
            parts = name.split("/")
            if len(parts) != 5 or not name.endswith(".txt"):
                continue
            _, polarity, origin, fold, filename = parts
            rows.append({
                "text": archive.read(name).decode("utf-8", errors="replace").strip(),
                "deceptive": origin.split("_")[0],
                "polarity": polarity.replace("_polarity", ""),
                "hotel": filename.split("_")[1],
                "fold": int(fold.replace("fold", "")),
            })
    return pd.DataFrame(rows)


def main():
    df = read_zip(config.RAW_DIR / ZIP_NAME)
    out = config.RAW_DIR / config.COLUMN_MAP["op_spam"]["file"]
    df.to_csv(out, index=False)
    print(f"Wrote {out.name}: {len(df)} reviews")
    print(df.groupby(["polarity", "deceptive"]).size().to_string())


if __name__ == "__main__":
    main()
