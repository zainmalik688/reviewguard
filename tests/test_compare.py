import json

from reviewguard.compare import table


def test_table_lists_only_metric_reports(tmp_path):
    (tmp_path / "baseline_test.json").write_text(json.dumps(
        {"measured_at": "2026-12-14T10:00:00+00:00", "n": 10, "accuracy": 0.9, "precision": 0.8,
         "recall": 1.0, "f1": 0.89, "roc_auc": None}))
    (tmp_path / "profile_details.json").write_text(json.dumps({"signal_weights": {}}))
    out = table(tmp_path)
    assert "| baseline_test | 10 | 0.9 | 0.8 | 1.0 | 0.89 | - |" in out
    assert "profile_details" not in out


def test_table_says_when_nothing_is_measured(tmp_path):
    assert table(tmp_path).startswith("No results yet")
