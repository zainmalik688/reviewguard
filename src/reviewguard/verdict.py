"""Combine the text score and the profile risk into one final verdict.

The profile shift values in config are provisional. The Yelp profile test decides whether
text + profile actually beats text only; until then the demo labels the combination as such.
"""

from dataclasses import dataclass

from reviewguard import config


@dataclass
class Verdict:
    label: str           # "Likely fake", "Likely genuine" or "Uncertain"
    prob_fake: float     # after the profile shift
    confidence: float    # probability of the shown label (for "Uncertain": distance from 0.5)


def combine(text_prob_fake: float, profile_level: str | None = None) -> Verdict:
    prob = text_prob_fake + config.PROFILE_SHIFT.get(profile_level, 0.0)
    prob = min(1.0, max(0.0, prob))
    if config.UNCERTAIN_LOW < prob < config.UNCERTAIN_HIGH:
        return Verdict("Uncertain", prob, abs(prob - 0.5) * 2)
    if prob >= config.UNCERTAIN_HIGH:
        return Verdict("Likely fake", prob, prob)
    return Verdict("Likely genuine", prob, 1 - prob)
