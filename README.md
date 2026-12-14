# ReviewGuard

Fake review detection and explanation using transformer models.
Bahria University H11-Campus project.

ReviewGuard reads a review and decides whether it looks **genuine** or **fake**. It shows a
confidence score, highlights the words behind the decision (LIME), and checks the reviewer's
public profile for suspicious behaviour. Low-confidence results are shown as "uncertain".

## Status

| Part | Status |
|---|---|
| Project structure | done |
| Text cleaning, de-duplication, 70/15/15 split (`preprocess.py`) | written, not run on real data |
| Baseline: TF-IDF + Logistic Regression (`baseline.py`) | written, not run on real data |
| Metrics: accuracy, precision, recall, F1, ROC-AUC, confusion matrix (`evaluate.py`) | written |
| Main model: RoBERTa-base fine-tuning (`transformer.py`) | written, not trained |
| LLM comparison, few-shot (`llm_compare.py`) | prompt and parser written; LLM provider not chosen |
| LIME explanations (`explain.py`) | written, not run |
| Reviewer profile risk score (`profile.py`) | written; thresholds provisional |
| Gradio web demo (`app.py`) | written, needs a trained model |
| Cross-dataset test (product → hotel) | planned |
| Profile test on Yelp (text vs text + profile) | planned |

No result in this repository is real until it appears in `reports/`.

## Datasets

| Dataset | Use | Put the file in |
|---|---|---|
| Fake Reviews Dataset (Salminen et al., 2022), ~40k product reviews | train / validation / test | `data/raw/fake_reviews.csv` |
| Deceptive Opinion Spam (Ott et al., 2011), 1,600 hotel reviews | out-of-domain test | `data/raw/op_spam.csv` |
| Yelp reviews with reviewer IDs, ratings, dates, labels (Rayana and Akoglu, 2015) | profile analysis | `data/raw/yelp.csv` |

See `data/README.md` for the expected columns. Raw data is not committed to Git.

## Project layout

```
reviewguard/
  data/                 raw and processed data (not in Git)
  models/               saved models (not in Git)
  notebooks/            Colab notebook guide for training RoBERTa
  reports/              results: metrics JSON, confusion matrices
  src/reviewguard/
    config.py           paths, labels, thresholds
    preprocess.py       clean text, remove duplicates, split 70/15/15
    baseline.py         TF-IDF + Logistic Regression
    transformer.py      RoBERTa-base fine-tuning (DistilBERT backup)
    llm_compare.py      few-shot LLM comparison on a test sample
    evaluate.py         metrics
    explain.py          LIME word highlighting
    profile.py          reviewer profile risk score
    verdict.py          combines text score and profile risk
    app.py              Gradio web demo
  tests/                unit tests
```

## Setup

```powershell
cd C:\dev\reviewguard
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Training RoBERTa needs a GPU: use Google Colab (see `notebooks/README.md`).

## How to run

```powershell
python -m reviewguard.preprocess        # needs data/raw/fake_reviews.csv
python -m reviewguard.baseline          # trains and tests the baseline
python -m reviewguard.transformer       # fine-tunes RoBERTa (GPU)
python -m reviewguard.app               # starts the Gradio demo
python -m pytest tests
```

Run these with `src` on the path: `$env:PYTHONPATH="src"`.

## Scope

We do: genuine vs fake detection, a comparison of 3 methods, LIME highlighting, a public-profile
check, and a simple web demo.

We do not: Urdu or Roman Urdu reviews, mass-scraping Amazon or Daraz, private profile data, or
claim that a review is fake for certain. A human makes the final decision.
