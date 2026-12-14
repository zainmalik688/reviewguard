# Data

Raw files go in `data/raw/`; generated splits go in `data/processed/`. Neither is committed.

## Expected files and columns

`preprocess.py` reads each file and renames its columns to `text` and `label`
(label: `0` = genuine, `1` = fake). Adjust `COLUMN_MAP` in `src/reviewguard/config.py`
if your download uses other column names.

| File | Source | Original columns (usual) |
|---|---|---|
| `fake_reviews.csv` | Fake Reviews Dataset (Salminen et al., 2022) | `text_`, `label` (`OR` = original/genuine, `CG` = computer-generated/fake) |
| `op_spam.csv` | Deceptive Opinion Spam v1.4 (Ott et al., 2011) | `text`, `deceptive` (`truthful` / `deceptive`) |
| `yelp.csv` | YelpChi / YelpNYC (Rayana and Akoglu, 2015) | `user_id`, `date`, `rating`, `text`, `label` (`-1` = fake, `1` = genuine) |

Check each dataset's licence before use, and cite it in the report.
