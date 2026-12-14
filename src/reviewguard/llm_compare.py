"""LLM comparison: a large language model prompted with a few examples, no training.

Runs on a test sample only (proposal §4). The LLM provider is not chosen yet, so `run` takes
an `ask` function: it receives the prompt text and returns the model's reply text. Plug in
any provider (an API client or a local model) by writing that one function.
"""

import re

import pandas as pd

from reviewguard import config
from reviewguard.evaluate import metrics

INSTRUCTION = (
    "You decide whether an online product review is GENUINE (written by a real customer) "
    "or FAKE (computer-generated or written to deceive). Answer with one word: GENUINE or FAKE."
)


def pick_examples(train_df: pd.DataFrame, per_class: int = 2, seed: int = config.SEED):
    """A few labelled examples from the TRAIN split only (never from the test sample)."""
    parts = [train_df[train_df["label"] == lab].sample(per_class, random_state=seed) for lab in (0, 1)]
    return pd.concat(parts).sample(frac=1, random_state=seed)


def build_prompt(examples: pd.DataFrame, review: str) -> str:
    lines = [INSTRUCTION, ""]
    for text, label in zip(examples["text"], examples["label"]):
        lines += [f"Review: {text}", f"Answer: {config.LABEL_NAMES[label].upper()}", ""]
    lines += [f"Review: {review}", "Answer:"]
    return "\n".join(lines)


def parse_answer(reply: str):
    """Return 1 for FAKE, 0 for GENUINE, or None if the reply is not a clear answer."""
    words = set(re.findall(r"[a-z]+", reply.lower()))
    if ("fake" in words) == ("genuine" in words):
        return None
    return 1 if "fake" in words else 0


def run(ask, train_df: pd.DataFrame, test_df: pd.DataFrame, sample_size: int = 200) -> dict:
    """Ask the LLM about a stratified test sample. Unclear replies are counted, not guessed."""
    sample = test_df.groupby("label", group_keys=False).apply(
        lambda g: g.sample(min(len(g), sample_size // 2), random_state=config.SEED))
    examples = pick_examples(train_df)
    answers = [parse_answer(ask(build_prompt(examples, text))) for text in sample["text"]]
    answered = [(y, a) for y, a in zip(sample["label"], answers) if a is not None]
    if not answered:
        raise RuntimeError("The LLM gave no clear answer for any review.")
    result = metrics([y for y, _ in answered], [a for _, a in answered])
    # The LLM gives a hard answer, not a probability, so ROC-AUC here is from 0/1 scores only.
    result["unclear_replies"] = answers.count(None)
    result["sample_size"] = len(sample)
    return result
