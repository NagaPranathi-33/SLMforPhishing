import numpy as np
from lime.lime_text import LimeTextExplainer
from models.llm_ensemble import predict_all_models

class_names = ["Not Phishing", "Phishing"]

explainer = LimeTextExplainer(class_names=class_names)


def ensemble_predict_proba(texts):
    """
    LIME expects a function that returns probability for each class.
    texts: list[str]
    returns: np.array of shape (n_samples, 2)
    """
    results = []

    for text in texts:
        probs = predict_all_models(text)
        avg_prob = np.mean(probs)
        results.append([1 - avg_prob, avg_prob])

    return np.array(results)


def explain_text(text):
    explanation = explainer.explain_instance(
        text,
        ensemble_predict_proba,
        num_features=10
    )

    colored_exp = []
    for word, score in explanation.as_list():
        if score > 0:
            colored_exp.append((word, score, "red"))     # Phishing
        else:
            colored_exp.append((word, score, "green"))   # Legitimate

    return colored_exp

# def explain_text(text):
#     explanation = explainer.explain_instance(
#         text,
#         ensemble_predict_proba,
#         num_features=10
#     )
#     return explanation.as_list()

def explain_text_html(text):
    explanation = explainer.explain_instance(
        text,
        ensemble_predict_proba,
        num_features=10
    )
    return explanation.as_html()

