import pandas as pd

from reviewguard.evaluate import metrics
from reviewguard.llm_compare import build_prompt, parse_answer


def test_metrics_on_a_small_example():
    result = metrics([0, 0, 1, 1], [0.1, 0.6, 0.8, 0.4])
    assert result["accuracy"] == 0.5
    assert result["confusion_matrix"] == [[1, 1], [1, 1]]
    assert result["roc_auc"] == 0.75


def test_roc_auc_is_none_with_one_class():
    assert metrics([1, 1], [0.9, 0.2])["roc_auc"] is None


def test_parse_answer():
    assert parse_answer("FAKE") == 1
    assert parse_answer("Answer: genuine.") == 0
    assert parse_answer("It could be fake or genuine") is None
    assert parse_answer("I am not sure") is None


def test_prompt_ends_with_the_review_to_judge():
    examples = pd.DataFrame({"text": ["Real one", "Fake one"], "label": [0, 1]})
    prompt = build_prompt(examples, "Check me")
    assert "Answer: GENUINE" in prompt and "Answer: FAKE" in prompt
    assert prompt.endswith("Review: Check me\nAnswer:")
