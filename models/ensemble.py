import numpy as np

def ensemble_predict(probs_list):
    """
    Takes a list of probabilities (one from each model) and
    returns a single label and the average probability.
    """
    # Ensure probs_list is a numpy array for robust mean calculation
    probs_array = np.array(probs_list)
    avg_prob = np.mean(probs_array)
    label = "PHISHING" if avg_prob >= 0.5 else "LEGITIMATE"
    return label, avg_prob
