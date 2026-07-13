import json
import re
import unicodedata
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

INPUT_FILE = Path("data/processed/subjects_data.json")
OUTPUT_FILE = Path(
    "results/baseline_annotations/" "cardiffnlp-twitter-xlm-roberta-base-sentiment.json"
)

MODEL_NAME = "cardiffnlp/twitter-xlm-roberta-base-sentiment"

LABEL_MAP = {
    0: "negative",
    1: "neutral",
    2: "positive",
}

MAX_LENGTH = 512

SUPPORT_PATTERNS = [
    "anim",
    "fuerz",
    "adelant",
    "pued",
    "contig",
    "solo\\b",
    "tod.*bien",
    "entend",
    "cuid",
    "abraz",
    "apoy",
    "ayud",
    "saldr",
    "conf",
    "resist",
    "mejor",
    "no estas mal",
    "es normal",
    "no pasa nada",
    "poco a poco",
    "aqui estoy",
    "te acompa",
    "no te rind",
    "sigue\\s",
    "vales",
    "importas",
]


def load_sentiment_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    return tokenizer, model, device


def normalize_text(text):
    text = text.lower()
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")

    return text


def classify_support(text):
    text = normalize_text(text)

    for pattern in SUPPORT_PATTERNS:
        if re.search(pattern, text):
            return 1

    return 0


def classify_text(tokenizer, model, device, text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    scores = outputs.logits.softmax(dim=1)[0].cpu().numpy()
    sentiment_label = LABEL_MAP[scores.argmax()]

    return 1 if sentiment_label == "positive" else 0


def main():
    with INPUT_FILE.open() as file:
        subjects = json.load(file)

    tokenizer, model, device = load_sentiment_model()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    results = []

    for subject in subjects:
        messages = []

        for text in subject["messages"]:
            hs_sentiment = classify_text(tokenizer, model, device, text)
            hs_support = classify_support(text)

            messages.append(
                {
                    "hs_sentiment": hs_sentiment,
                    "hs_support": hs_support,
                    "text": text,
                }
            )

        results.append(
            {
                "file_name": f"{subject['subject_id']}.json",
                "diagnosis": subject["diagnosis"],
                "bsa": subject["bsa"],
                "bsf": subject["bsf"],
                "bso": subject["bso"],
                "hs_sentiment_count": sum(
                    message["hs_sentiment"] for message in messages
                ),
                "hs_support_count": sum(message["hs_support"] for message in messages),
                "messages": messages,
            }
        )

        with OUTPUT_FILE.open("w") as file:
            json.dump(results, file)

    total_messages = sum(len(subject["messages"]) for subject in results)

    print(f"Saved to: {OUTPUT_FILE}")
    print(f"Subjects: {len(results)}")
    print(f"Messages: {total_messages}")


if __name__ == "__main__":
    main()
