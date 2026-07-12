import json
import re
from pathlib import Path

import pandas as pd


CORPUS_PATH = Path("data/raw/corpusMentalRiskES")
MESSAGES_PATH = CORPUS_PATH / "processed" / "Depress" / "data"
GOLD_LABELS_PATH = (
    CORPUS_PATH / "processed" / "Depress" / "gold" / "gold_label.csv"
)

OUTPUT_PATH = Path("data/processed/subjects_data.json")

MIN_MESSAGE_LENGTH = 5


def load_gold_labels():
    """Load subject-level depression and coping labels."""
    return pd.read_csv(GOLD_LABELS_PATH, sep="\t")


def load_subjects(gold_labels):
    """Load subjects and retain messages longer than the minimum length."""

    subjects = []

    for file_path in sorted(MESSAGES_PATH.glob("*.json")):
        with file_path.open(encoding="utf-8") as file:
            messages = json.load(file)

        subject_id = file_path.stem

        subject_labels = gold_labels.loc[
            gold_labels["nick"] == subject_id
        ]

        if subject_labels.empty:
            raise ValueError(f"No gold labels found for subject '{subject_id}'.")

        retained_messages = [
            message["message"]
            for message in messages
            if len(re.findall(r"\w+", message["message"])) > MIN_MESSAGE_LENGTH
        ]

        subjects.append(
            {
                "subject_id": subject_id,
                "diagnosis": (
                    "depression"
                    if int(subject_labels["bs"].iloc[0])
                    else "healthy"
                ),
                "bsa": int(subject_labels["bsa"].iloc[0]),
                "bsf": int(subject_labels["bsf"].iloc[0]),
                "bso": int(subject_labels["bso"].iloc[0]),
                "messages": retained_messages,
            }
        )

    return subjects


def save_subjects(subjects):
    """Save the processed dataset used by subsequent experiments."""

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(subjects, file, ensure_ascii=False, indent=2)


def main():
    gold_labels = load_gold_labels()
    subjects = load_subjects(gold_labels)
    save_subjects(subjects)

    total_messages = sum(len(subject["messages"]) for subject in subjects)

    print(f"Subjects: {len(subjects)}")
    print(f"Retained messages: {total_messages}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
    