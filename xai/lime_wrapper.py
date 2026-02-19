import numpy as np
from lime.lime_text import LimeTextExplainer
from models.llm_ensemble import predict_all_models

# Class labels
class_names = ["Not Phishing", "Phishing"]

# Initialize LIME explainer
explainer = LimeTextExplainer(class_names=class_names)


def ensemble_predict_proba(texts):
    """
    LIME-compatible prediction function.
    Input: list of strings
    Output: numpy array of shape (n_samples, 2)
    """
    results = []

    for text in texts:
        # Get phishing probability from all models
        probs = predict_all_models(text)   # list of probabilities
        avg_prob = np.mean(probs)

        # LIME expects: [P(class0), P(class1)]
        results.append([1 - avg_prob, avg_prob])

    return np.array(results)


def get_lime_outputs(text, num_features=8, num_samples=300):
    """
    Returns:
        - HTML explanation
        - list of (word, importance)
    """

    explanation = explainer.explain_instance(
        text,
        ensemble_predict_proba,
        num_features=num_features,
        num_samples=num_samples
    )

    # HTML version (for gr.HTML)
    html = explanation.as_html()

    # Word-weight list (for bar plot)
    word_list = explanation.as_list()

    return html, word_list





# # import numpy as np
# # from lime.lime_text import LimeTextExplainer
# # from models.llm_ensemble import predict_all_models

# # class_names = ["Not Phishing", "Phishing"]
# # explainer = LimeTextExplainer(class_names=class_names)

# # def ensemble_predict_proba(texts):
# #     results = []
# #     for text in texts:
# #         probs = predict_all_models(text)
# #         avg_prob = np.mean(probs)
# #         results.append([1 - avg_prob, avg_prob])
# #     return np.array(results)

# # def get_lime_outputs(text, num_features=8, num_samples=300):
# #     explanation = explainer.explain_instance(
# #         text,
# #         ensemble_predict_proba,
# #         num_features=num_features,
# #         num_samples=num_samples
# #     )
# #     return explanation.as_html(), explanation.as_list()


# import numpy as np
# from lime.lime_text import LimeTextExplainer
# from models.llm_ensemble import predict_all_models

# # Class labels (for display)
# class_names = ["Not Phishing", "Phishing"]

# # Initialize explainer
# explainer = LimeTextExplainer(class_names=class_names)


# def ensemble_predict_proba(texts):
#     """
#     LIME-compatible prediction function.
#     Input: list of strings
#     Output: numpy array of shape (n_samples, 2)
#     """
#     results = []

#     for text in texts:
#         probs = predict_all_models(text)   # list of phishing probabilities
#         avg_prob = np.mean(probs)

#         # [P(not phishing), P(phishing)]
#         results.append([1 - avg_prob, avg_prob])

#     return np.array(results)


# def get_lime_explanation(text, num_features=8):
#     explanation = explainer.explain_instance(
#         text,
#         ensemble_predict_proba,
#         num_features=num_features,
#         num_samples=100   # 🔥 critical for speed
#     )
#     return explanation
