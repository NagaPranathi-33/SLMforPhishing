import numpy as np

def majority_voting_ensemble(probs_list, threshold=0.5):
    votes = [1 if p >= threshold else 0 for p in probs_list]
    label = "PHISHING" if sum(votes) > len(votes)/2 else "LEGITIMATE"
    confidence = sum(votes) / len(votes)
    return label, confidence
