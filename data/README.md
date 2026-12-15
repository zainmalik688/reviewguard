# Data

Raw files go in `data/raw/`; generated splits go in `data/processed/`. Neither is committed.

## Where each dataset comes from

| Dataset | Download | Size | SHA-256 (as downloaded 2026-12-15) | Licence |
|---|---|---|---|---|
| Fake Reviews Dataset (Salminen et al., 2022) | https://osf.io/download/3vds7/ (OSF project `tyue9`), save as `data/raw/fake_reviews.csv` | 15,324,616 bytes | `ea034229…5e1e1a` | CC BY 4.0 |
| Deceptive Opinion Spam v1.4 (Ott et al., 2011) | https://myleott.com/op_spam_v1.4.zip, save as `data/raw/op_spam_v1.4.zip` | 1,172,634 bytes | `e3a61b37…6724fa` | CC BY-NC-SA 3.0 (non-commercial; LICENSE file in the zip) |
| YelpChi (Rayana and Akoglu, 2015) | By email request only (see the ODDS YelpChi page) | – | – | Research use, on request |

Then convert the hotel zip and preprocess:

```powershell
python -m reviewguard.prepare_op_spam   # zip -> data/raw/op_spam.csv (1,600 reviews)
python -m reviewguard.preprocess        # -> data/processed/{train,val,test,hotel_test}.csv
```

## Expected files and columns

`preprocess.py` reads each file and renames its columns to `text` and `label`
(label: `0` = genuine, `1` = fake). Adjust `COLUMN_MAP` in `src/reviewguard/config.py`
if your download uses other column names.

| File | Columns used |
|---|---|
| `fake_reviews.csv` | `text_`, `label` (`OR` = original/genuine, `CG` = computer-generated/fake); also `category`, `rating` |
| `op_spam.csv` | `text`, `deceptive` (`truthful` / `deceptive`); also `polarity`, `hotel`, `fold` |
| `yelp.csv` | `user_id`, `date`, `rating`, `text`, `label` (`-1` = fake, `1` = genuine) |

## Known property of the Fake Reviews Dataset

The computer-generated (fake) reviews were made with GPT-2 and often stop mid-sentence: in the
training split only 35.2% of fake reviews end with `.`, `!`, `?` or `)`, against 90.5% of genuine
ones (median length 34 vs 42 words). A model can learn these generator traces instead of deception.
See `docs/progress-report.md` §2.3.
