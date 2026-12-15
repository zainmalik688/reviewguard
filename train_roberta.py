"""Optional step: fine-tune RoBERTa on Google Colab (needs a GPU).

On Colab (Runtime -> Change runtime type -> T4 GPU):
    1. Upload the reviewguard folder as a zip, with data/train.csv, val.csv, test.csv, hotel_test.csv
    2. !unzip -q reviewguard.zip && cd reviewguard
    3. !pip install -q transformers datasets accelerate scikit-learn pandas
    4. !python train_roberta.py

Makes results/roberta_results.json (download it, and the models/roberta folder if you want it).

Quick run without a GPU (smaller model, part of the data, 1 epoch):
    QUICK_CPU_RUN=1 python train_roberta.py      makes results/distilbert_cpu_results.json
"""

import json
import os
from datetime import date

import pandas as pd
import torch
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          EarlyStoppingCallback, Trainer, TrainingArguments)

from train_baseline import DATA_FOLDER, FOLDER, measure

QUICK = os.environ.get("QUICK_CPU_RUN") == "1"

if QUICK:  # small enough to train on a normal laptop CPU
    MODEL_NAME = "distilbert-base-uncased"
    TRAIN_REVIEWS, VAL_REVIEWS, EPOCHS, MAX_WORDS = 3000, 1000, 1, 128
    RESULTS_NAME = "distilbert_cpu_results.json"
else:      # the full run, on a GPU
    MODEL_NAME = "roberta-base"  # if Colab runs out of memory, use "distilbert-base-uncased"
    TRAIN_REVIEWS, VAL_REVIEWS, EPOCHS, MAX_WORDS = None, None, 3, 256
    RESULTS_NAME = "roberta_results.json"
SAVE_FOLDER = FOLDER / "models" / MODEL_NAME

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def to_dataset(name, limit=None):
    data = pd.read_csv(DATA_FOLDER / f"{name}.csv")
    if limit:  # take a random part with the same fake share
        data = data.groupby("label").sample(limit // 2, random_state=42)
    dataset = Dataset.from_pandas(data.rename(columns={"label": "labels"}))
    return dataset.map(lambda batch: tokenizer(batch["text"], truncation=True, max_length=MAX_WORDS),
                       batched=True, remove_columns=["text"])


def fake_probabilities(trainer, dataset):
    logits = trainer.predict(dataset).predictions
    return torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()


def main():
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    settings = TrainingArguments(
        output_dir=str(SAVE_FOLDER / "checkpoints"),
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,              # against overfitting
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,    # keep the epoch with the lowest validation loss
        fp16=torch.cuda.is_available(), # faster on a GPU
        report_to="none",
    )
    trainer = Trainer(model=model, args=settings, train_dataset=to_dataset("train", TRAIN_REVIEWS),
                      eval_dataset=to_dataset("val", VAL_REVIEWS), data_collator=DataCollatorWithPadding(tokenizer),
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=1)])
    trainer.train()
    trainer.save_model(str(SAVE_FOLDER))

    results = {"measured_on": str(date.today()), "model": MODEL_NAME,
               "train_reviews": TRAIN_REVIEWS or "all", "epochs": EPOCHS}
    for name in ["test", "hotel_test"]:
        labels = pd.read_csv(DATA_FOLDER / f"{name}.csv")["label"]
        results[name] = measure(labels, fake_probabilities(trainer, to_dataset(name)))
        print(name, results[name])
    (FOLDER / "results").mkdir(exist_ok=True)
    (FOLDER / "results" / RESULTS_NAME).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
