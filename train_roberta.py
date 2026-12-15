"""Optional step: fine-tune RoBERTa on Google Colab (needs a GPU).

On Colab (Runtime -> Change runtime type -> T4 GPU):
    1. Upload the reviewguard folder as a zip, with data/train.csv, val.csv, test.csv, hotel_test.csv
    2. !unzip -q reviewguard.zip && cd reviewguard
    3. !pip install -q transformers datasets accelerate scikit-learn pandas
    4. !python train_roberta.py

Makes results/roberta_results.json (download it, and the models/roberta folder if you want it).
"""

import json
from datetime import date

import pandas as pd
import torch
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          EarlyStoppingCallback, Trainer, TrainingArguments)

from train_baseline import DATA_FOLDER, FOLDER, measure

MODEL_NAME = "roberta-base"  # if Colab runs out of memory, use "distilbert-base-uncased"
SAVE_FOLDER = FOLDER / "models" / "roberta"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def to_dataset(name):
    data = pd.read_csv(DATA_FOLDER / f"{name}.csv")
    dataset = Dataset.from_pandas(data.rename(columns={"label": "labels"}))
    return dataset.map(lambda batch: tokenizer(batch["text"], truncation=True, max_length=256),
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
        num_train_epochs=3,
        weight_decay=0.01,              # against overfitting
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,    # keep the epoch with the lowest validation loss
        fp16=torch.cuda.is_available(), # faster on a GPU
        report_to="none",
    )
    trainer = Trainer(model=model, args=settings, train_dataset=to_dataset("train"),
                      eval_dataset=to_dataset("val"), data_collator=DataCollatorWithPadding(tokenizer),
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=1)])
    trainer.train()
    trainer.save_model(str(SAVE_FOLDER))

    results = {"measured_on": str(date.today()), "model": MODEL_NAME}
    for name in ["test", "hotel_test"]:
        labels = pd.read_csv(DATA_FOLDER / f"{name}.csv")["label"]
        results[name] = measure(labels, fake_probabilities(trainer, to_dataset(name)))
        print(name, results[name])
    (FOLDER / "results").mkdir(exist_ok=True)
    (FOLDER / "results" / "roberta_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
