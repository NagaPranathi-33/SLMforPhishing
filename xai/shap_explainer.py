import shap
import numpy as np
import matplotlib.pyplot as plt
import os

from models.llm_ensemble import predict_all_models


# ------------------------------
# Ensemble Prediction Wrapper
# ------------------------------
def shap_predict_proba(texts):
    """
    Input: list of strings
    Output: numpy array (n_samples, 2)
            [P(not phishing), P(phishing)]
    """
    results = []

    for text in texts:
        probs = predict_all_models(text)
        avg_prob = np.mean(probs)
        results.append([1 - avg_prob, avg_prob])

    return np.array(results)


# ------------------------------
# Create SHAP Explainer (global)
# ------------------------------
masker = shap.maskers.Text()
explainer = shap.Explainer(shap_predict_proba, masker)


# ------------------------------
# Old-style SHAP output function
# ------------------------------
def get_shap_outputs(text, save_dir="outputs"):
    """
    Returns:
        path to saved shap bar plot image
    """

    os.makedirs(save_dir, exist_ok=True)

    shap_values = explainer([text])

    # Plot for phishing class (index 1)
    plt.figure()
    shap.plots.bar(shap_values[0, :, 1], show=False)

    save_path = os.path.join(save_dir, "shap_plot.png")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()

    return save_path





# # """
# # SHAP Explainer Module
# # --------------------
# # Model-agnostic SHAP explanations for ensemble LLM phishing detection.
# # Uses official SHAP Text masker (recommended for NLP).
# # """

# import shap
# import numpy as np
# import matplotlib.pyplot as plt
# import os

# from models.llm_ensemble import predict_all_models


# # ------------------------------
# # Ensemble prediction wrapper
# # ------------------------------
# def shap_predict_proba(texts):
#     """
#     SHAP-compatible prediction function.

#     Input:
#         texts : list[str]

#     Output:
#         np.array of shape (n_samples, 2)
#         [P(not phishing), P(phishing)]
#     """
#     outputs = []
#     for text in texts:
#         probs = predict_all_models(text)
#         avg_prob = np.mean(probs)
#         outputs.append([1 - avg_prob, avg_prob])
#     return np.array(outputs)


# # ------------------------------
# # Create SHAP explainer (cached)
# # ------------------------------
# _masker = shap.maskers.Text()
# _explainer = shap.Explainer(shap_predict_proba, _masker)


# # ------------------------------
# # Public SHAP explanation API
# # ------------------------------
# def explain_text_shap(text, save_dir="outputs/shap_plots"):
#     """
#     Generates SHAP bar plot for phishing class.

#     Returns:
#         path to saved SHAP image
#     """
#     os.makedirs(save_dir, exist_ok=True)

#     shap_values = _explainer([text])

#     # Create bar plot for PHISHING class (index 1)
#     plt.figure(figsize=(8, 4))
#     shap.plots.bar(
#         shap_values[0, :, 1],
#         show=False
#     )

#     save_path = os.path.join(save_dir, "shap_explanation.png")
#     plt.tight_layout()
#     plt.savefig(save_path, bbox_inches="tight")
#     plt.close()

#     return save_path 





