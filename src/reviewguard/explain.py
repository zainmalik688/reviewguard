"""LIME word highlighting: which words pushed a prediction towards genuine or fake."""

from lime.lime_text import LimeTextExplainer

from reviewguard import config

explainer = LimeTextExplainer(class_names=config.LABEL_NAMES, random_state=config.SEED)


def explain(text: str, predict_proba, num_features: int = 10, num_samples: int = 500):
    """Return [(word, weight)], largest effect first. A positive weight pushes towards "fake".

    `predict_proba` takes a list of texts and returns an array of [P(genuine), P(fake)].
    More `num_samples` gives a steadier explanation but is slower.
    """
    result = explainer.explain_instance(text, predict_proba, labels=(1,),
                                        num_features=num_features, num_samples=num_samples)
    return result.as_list(label=1)
