# ReviewGuard: Progress Report

**Project:** ReviewGuard: Fake Review Detection and Explanation using Transformer Models
**University:** Bahria University H11-Campus, Islamabad
**By:** Muhammad Zain ul Abidin (09-169262-003)
**Last updated:** 15 December 2026

Status labels: ✅ done and tested · 🟡 written, not run yet · ⬜ not done

---

## 1. Summary

| Proposal item | Status | Evidence |
|---|:---:|---|
| Data collection (product + hotel reviews) | ✅ | Downloaded automatically by `prepare_data.py` |
| Cleaning, duplicate removal, 70/15/15 split | ✅ | 40,432 → 40,393 product reviews; 1,596 hotel reviews |
| Baseline: TF-IDF + Logistic Regression | ✅ | `results/baseline_results.json` |
| Cross-dataset test (product → hotel) | ✅ | Done for the baseline |
| Word explanations (LIME) | ✅ | Shown on the website |
| "Uncertain" result (0.40–0.60) | ✅ | `detector.final_verdict` |
| Reviewer profile risk (Low / Medium / High) | ✅ | 4 rules, from details the user types in |
| Demo website | ✅ | Flask, one open page |
| Automated tests | ✅ | 20 tests, run on every push by GitHub Actions |
| RoBERTa fine-tuning | 🟡 | `train_roberta.py` ready for Google Colab, with a quick CPU mode (DistilBERT); not trained yet |
| Few-shot LLM comparison | 🟡 | `llm_compare.py` works (GPT-OSS 120B on Groq's free API, 4 examples in the prompt, 50 product + 50 hotel reviews); connection tested and partial runs answered, but the free rate limit stopped a full run in time |
| Yelp test (text only vs text + profile) | ⬜ | YelpChi is shared only by email request |

---

## 2. Work done, step by step

### Step 1: Data (`prepare_data.py`)
- **Fake Reviews Dataset** (Salminen et al., 2022): 40,432 product reviews; `OR` = written by people (genuine), `CG` = written by GPT-2 (fake).
- **Deceptive Opinion Spam v1.4** (Ott et al., 2011): 1,600 hotel reviews; the folder name says truthful or deceptive.
- Cleaning: HTML tags and extra spaces removed. Duplicates removed; a text that appears with both labels is dropped completely, because its label cannot be trusted.
- Split: 70% train (28,275), 15% validation (6,059), 15% test (6,059), each 50% fake. The hotel reviews (1,596) are used **only for testing**.

### Step 2: Baseline model (`train_baseline.py`)
- TF-IDF on single words and word pairs, then Logistic Regression.
- The setting `c` was chosen on the validation set from 0.1, 1, 10 and 100. 100 was best (validation F1 0.9467).

### Step 3: Detector and website (`detector.py`, `app.py`)
- Text score = the model's chance that the review is fake.
- LIME finds the 8 words that pushed the decision most; they are highlighted red (fake) or green (genuine).
- Reviewer profile rules: account younger than 30 days; 3 or more reviews in 24 hours; always 5 or always 1 star; 80% of the same words as another of their reviews. 0 warnings = Low, 1 = Medium, 2 or more = High.
- Final verdict: the profile adds 0 / 0.05 / 0.10 to the text score. 0.60 or more = Likely fake, 0.40 or less = Likely genuine, in between = Uncertain.
- Website: one-click examples, score bar, plain-English "Why?" list, remembered inputs, recent checks. Solid colours only.

---

## 3. Results (measured 15 December 2026)

| Test set | Reviews | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Product (same kind as training) | 6,059 | 0.944 | 0.947 | 0.941 | 0.944 | 0.987 |
| Hotel (different kind) | 1,596 | 0.499 | 1.000 | 0.001 | 0.003 | 0.501 |

**Finding:** the model does well on product reviews but is at chance level on hotel reviews. The product fakes were made by GPT-2 and often stop mid-sentence (only 35% end with `.`, `!`, `?` or `)`, against 90% of genuine reviews), while the hotel fakes were written by people and end normally (97%). So the model has most likely learned **traces of the generator, not deception**. This is the "model learns dataset tricks" risk named in the proposal.

---

## 4. Difficulties faced

| Problem | Cause | Fix |
|---|---|---|
| Hotel reviews are folders of text files | That is how the corpus is shared | Read straight from the zip; label from the folder name |
| Hotel site refused automatic downloads (HTTP 403) | It blocks requests without a browser name | The download sends a browser name (`User-Agent`) |
| Hotel corpus web page is gone | Author's site changed | The zip link still works; licence read from the zip |
| YelpChi cannot be downloaded | Shared only by email request | Requested; the profile check uses typed-in details meanwhile |
| Model fails on hotel reviews | Learned GPT-2 traces | Reported honestly as a finding |
| Best `c` was the largest value tried | Search too narrow | Widened the search to 100 |
| Gemini API key rejected (HTTP 401) | Google now issues "AQ." keys, which fail for some accounts | Switched to Groq's free API (GPT-OSS 120B, the model the free key allows) |
| Groq returned HTTP 403 (error 1010) | Python's default User-Agent is blocked | The script sends its own User-Agent |
| Network drops stopped the run | Unstable connection | The script now retries after a network error |
| Free rate limit too slow | Long few-shot prompts hit the per-minute limit | Sample reduced; full run left for later |
| Grok (xAI) API needs paid credits | No free plan | Not used; Groq chosen instead |
| No GPU | RoBERTa needs one to train in time | Script prepared for Google Colab's free GPU, plus a quick CPU mode with DistilBERT |
| Docker Desktop stopped responding during training | The PC ran out of resources | Training to be re-run after a Docker restart |
| Windows blocked pip and scikit-learn on the development PC | Windows Smart App Control | Ran everything in Docker; the README gives the Docker command |
| Result said "100% sure" | Rounding | Percentages are kept between 1% and 99% |

---

## 5. Changes from the proposal

- **Flask instead of Gradio** for the demo: simple to learn and full control of the design.
- **Reviewer profile from typed-in details**, because the Yelp data with real profiles is not available yet.

---

## 6. What is left

1. Train RoBERTa on Google Colab with `train_roberta.py` and add its results.
2. Let `python llm_compare.py` finish (30–60 minutes on the free plan) and add its results here.
3. When YelpChi arrives, compare text only against text + profile.
