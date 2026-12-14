# Training RoBERTa on Google Colab

The transformer needs a GPU, so train it on Colab (Runtime → Change runtime type → T4 GPU).

1. On your PC, run `python -m reviewguard.preprocess`, then zip the `reviewguard` folder
   (without `.venv`) as `reviewguard.zip`. It must contain `data/processed/*.csv`.
2. Upload `reviewguard.zip` to Colab (Files panel), then in a Colab cell:

   ```python
   !unzip -q reviewguard.zip
   %cd reviewguard
   !pip install -q -r requirements.txt
   !PYTHONPATH=src python -m reviewguard.transformer
   ```

   If RoBERTa runs out of GPU time or memory, use the backup:
   `!PYTHONPATH=src python -m reviewguard.transformer --model distilbert-base-uncased`

3. Download `models/roberta-base/` (or save it to Google Drive) and the `reports/*.json` files.
   Checkpoints are saved every epoch, so a Colab disconnect does not lose all the work.
