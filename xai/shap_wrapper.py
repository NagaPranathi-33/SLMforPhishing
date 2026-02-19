import numpy as np

def shap_predict_proba(texts):
    """
    Accepts list of raw text. Returns shap interface style
    array: [P(not phishing), P(phishing)] for each input.
    """
    results = []
    for t in texts:
        probs = predict_all_models(t)
        avg = np.mean(probs)
        results.append([1 - avg, avg])
    return np.array(results)
