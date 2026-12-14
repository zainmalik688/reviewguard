"""Main model: fine-tune RoBERTa-base (DistilBERT as backup) on the product reviews.

Run on a GPU (Google Colab): python -m reviewguard.transformer [--model distilbert-base-uncased]
Saves the best checkpoint (by validation F1) to models/<model name>/.
"""

import argparse

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, EarlyStoppingCallback, Trainer,
                          TrainingArguments)

from reviewguard import config
from reviewguard.evaluate import metrics, save_report


def model_dir(model_name: str):
    return config.MODELS_DIR / model_name.replace("/", "_")


class TextClassifier:
    """Loads a fine-tuned model and returns [P(genuine), P(fake)] for a list of texts."""

    def __init__(self, path):
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

    @torch.no_grad()
    def predict_proba(self, texts, batch_size: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            batch = self.tokenizer(list(texts[i:i + batch_size]), truncation=True,
                                   max_length=config.MAX_LENGTH, padding=True,
                                   return_tensors="pt").to(self.device)
            out.append(torch.softmax(self.model(**batch).logits, dim=-1).cpu().numpy())
        return np.concatenate(out)


def to_dataset(df: pd.DataFrame, tokenizer) -> Dataset:
    ds = Dataset.from_pandas(df[["text", "label"]].rename(columns={"label": "labels"}))
    return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=config.MAX_LENGTH),
                  batched=True, remove_columns=["text"])


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    prob_fake = torch.softmax(torch.tensor(logits), dim=-1)[:, 1].numpy()
    return metrics(labels, prob_fake)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=config.MAIN_MODEL)
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()

    read = lambda name: pd.read_csv(config.PROCESSED_DIR / f"{name}.csv")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, id2label=dict(enumerate(config.LABEL_NAMES)),
        label2id={n: i for i, n in enumerate(config.LABEL_NAMES)})
    out_dir = model_dir(args.model)

    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=args.epochs,
        weight_decay=0.01,                      # against overfitting (proposal §6)
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,                     # saved checkpoints survive a Colab disconnect
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        fp16=torch.cuda.is_available(),         # mixed precision saves free GPU time
        seed=config.SEED,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=to_dataset(read("train"), tokenizer),
        eval_dataset=to_dataset(read("val"), tokenizer),
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    classifier = TextClassifier(out_dir)
    for name in ("test", "hotel_test"):
        path = config.PROCESSED_DIR / f"{name}.csv"
        if path.exists():
            df = pd.read_csv(path)
            prob_fake = classifier.predict_proba(df["text"].tolist())[:, 1]
            save_report(f"{out_dir.name}_{name}", metrics(df["label"], prob_fake))


if __name__ == "__main__":
    main()
