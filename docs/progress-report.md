# ReviewGuard progress report

A running record of what has been built and tested. Only verified work is added here.
Results on real data appear only after they are measured and saved in `reports/`.

## 1. Status at a glance (2026-12-14)

| Part | State |
|---|---|
| Project structure, configuration, dataset guide | Done |
| Text cleaning, de-duplication, 70/15/15 stratified split | Done, unit-tested |
| Metrics (accuracy, precision, recall, F1, ROC-AUC, confusion matrix) | Done, unit-tested |
| Baseline TF-IDF + Logistic Regression | Done, tested end to end on made-up data only |
| RoBERTa / DistilBERT fine-tuning script | Written, not trained (needs Colab GPU) |
| LLM few-shot comparison | Prompt and parser unit-tested; LLM provider not chosen |
| LIME explanations | Written, not run |
| Reviewer profile risk (4 signals → Low / Medium / High) | Done, unit-tested; thresholds provisional |
| Final verdict (text score + profile, "uncertain" band) | Done, unit-tested; values provisional |
| Yelp profile test (text only vs text + profile) | Written, tested on made-up reviewers only |
| Comparison table of all saved results | Done, unit-tested |
| Gradio web demo | Written, needs a trained model |
| Datasets | Not downloaded yet |

## 2. Work log

### 2.1 Project set-up (2026-12-14)
- Created the package `src/reviewguard/` with one module per part of the proposal.
- Raw data, processed data and models are kept out of Git (`.gitignore`).
- Unit tests: 13 passing (cleaning, de-duplication, split, profile, verdict, metrics, LLM parser).

### 2.2 Evaluation tools (2026-12-14)
- `profile_eval.py`: the proposal's profile test. Splits Yelp reviews **by reviewer** (no reviewer
  in two splits), computes each review's signals from that reviewer's **earlier** reviews only,
  and compares three versions on the same test set: text only, text + the demo's profile rule,
  and text + a learned combination (trained on out-of-fold text scores).
- `compare.py`: one table (`reports/comparison.md`) built only from saved results.
- `test_baseline.py`: runs clean → split → train → test on a small made-up dataset.
- Unit tests: 19 passing (run in a Python 3.14 container with pandas and scikit-learn).
- Continuous integration: GitHub Actions runs the unit tests on every push (`requirements-test.txt`).

## 3. Difficulties faced

| # | Problem | Cause | Fix |
|---|---|---|---|
| 1 | pandas and scikit-learn could not be used directly on the development PC | They are not installed in the PC's Python | Tests run in a throwaway Docker container (`python:3.14-slim`) |
| 2 | scikit-learn 1.10 warns that Logistic Regression's `C` setting is deprecated | The setting is renamed to `alpha` and removed in 1.14 | Requirements keep scikit-learn below 1.14 for now |
| 3 | Profile signals could leak future information | A reviewer's later reviews were available when scoring an earlier one | Signals are computed from reviews up to and including the scored one only |

## 4. Next steps
1. Download the three datasets (see `data/README.md`) and run `preprocess`.
2. Train and test the baseline; save its results.
3. Fine-tune RoBERTa on Colab; run the cross-dataset (hotel) test.
4. Choose an LLM for the comparison and run it on a test sample.
5. Run the Yelp profile test; then tune the "uncertain" band and profile values on validation data.
6. Final report.
