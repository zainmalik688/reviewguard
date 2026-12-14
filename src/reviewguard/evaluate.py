"""Metrics from the proposal: accuracy, precision, recall, F1, ROC-AUC and a confusion matrix."""

import json
from datetime import datetime, timezone

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

from reviewguard import config


def metrics(y_true, prob_fake, threshold: float = 0.5) -> dict:
    """Score predictions. `prob_fake` is the predicted probability that each review is fake."""
    y_true = np.asarray(y_true)
    prob_fake = np.asarray(prob_fake)
    y_pred = (prob_fake >= threshold).astype(int)
    result = {
        "n": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        # ROC-AUC is undefined when the set has only one class.
        "roc_auc": roc_auc_score(y_true, prob_fake) if len(set(y_true)) == 2 else None,
        # Rows = true genuine/fake, columns = predicted genuine/fake.
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in result.items()}


def save_report(name: str, result: dict) -> None:
    """Write a result to reports/<name>.json with the time it was measured."""
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    result = {"measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **result}
    path = config.REPORTS_DIR / f"{name}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    shown = [f"{k}={result[k]}" for k in ("n", "accuracy", "f1", "roc_auc") if k in result]
    print(f"{name}: " + (", ".join(shown) or f"saved to {path.name}"))
