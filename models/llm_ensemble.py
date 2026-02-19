import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

print("🚀 Loading ensemble models...")

MODEL_PATHS = [
    "/content/drive/MyDrive/SLM-for-phishing/finetuned_models/albert-phish-model",
    "/content/drive/MyDrive/SLM-for-phishing/finetuned_models/distilbert-phish-model",
    "/content/drive/MyDrive/SLM-for-phishing/finetuned_models/electra-phish-model",
    "/content/drive/MyDrive/SLM-for-phishing/finetuned_models/minilm-phish-model",
    "/content/drive/MyDrive/SLM-for-phishing/finetuned_models/tinybert-phish-model",
    "/content/drive/MyDrive/SLM-for-phishing/finetuned_models/gpt2-phish-model",
]

tokenizers = []
models = []

for path in MODEL_PATHS:
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ Model path not found: {path}")

    print(f"Loading model from: {path}")
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    model.eval()

    tokenizers.append(tokenizer)
    models.append(model)

print(f"✅ Total models loaded: {len(models)}")


def predict_all_models(text: str):
    """
    Runs inference on all fine-tuned models and returns
    a list of phishing probabilities.
    """
    probabilities = []

    for tokenizer, model in zip(tokenizers, models):
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512
        )

        with torch.no_grad():
            logits = model(**inputs).logits
            prob = torch.softmax(logits, dim=1)[0][1].item()

        probabilities.append(prob)

    return probabilities
