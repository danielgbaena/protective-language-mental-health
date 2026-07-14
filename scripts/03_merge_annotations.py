import json
from pathlib import Path

import pandas as pd

INPUT_DIR = Path("results/llm_annotations")
OUTPUT_FILE = Path("results/message_level_annotations.csv")

MODEL_FILES = {
    "hs_deepseek_chat": INPUT_DIR / "deepseek-chat.json",
    "hs_gpt_5_mini": INPUT_DIR / "gpt-5-mini.json",
    "hs_mistral_small_2506": INPUT_DIR / "mistral-small-2506.json",
}

SUBJECTS_FILE = Path("data/processed/subjects_data.json")


def load_model_annotations(file_path, prediction_column):
    with file_path.open(encoding="utf-8") as file:
        subjects = json.load(file)

    rows = []

    for subject in subjects:
        if "subject_id" in subject:
            subject_id = str(subject["subject_id"])
        elif "file_name" in subject:
            subject_id = Path(subject["file_name"]).stem
        else:
            raise ValueError(
                f"Annotation record in {file_path} has neither "
                "'subject_id' nor 'file_name'."
            )

        for message_index, message in enumerate(subject["messages"]):
            rows.append(
                {
                    "subject_id": subject_id,
                    "message_index": message_index,
                    "text": message["text"],
                    prediction_column: message["hs"],
                }
            )

    return pd.DataFrame(rows)


def load_subject_metadata(file_path):
    with file_path.open(encoding="utf-8") as file:
        subjects = json.load(file)

    rows = []

    for subject in subjects:
        rows.append(
            {
                "subject_id": subject["subject_id"],
                "diagnosis": subject["diagnosis"],
                "bsa": subject["bsa"],
                "bsf": subject["bsf"],
                "bso": subject["bso"],
            }
        )

    return pd.DataFrame(rows)


def main():
    merged = None

    for prediction_column, file_path in MODEL_FILES.items():
        annotations = load_model_annotations(file_path, prediction_column)

        if merged is None:
            merged = annotations
        else:
            merged = merged.merge(
                annotations,
                on=["subject_id", "message_index", "text"],
                how="inner",
                validate="one_to_one",
            )

    expected_rows = len(
        load_model_annotations(
            next(iter(MODEL_FILES.values())),
            "prediction",
        )
    )

    if len(merged) != expected_rows:
        raise ValueError(
            f"Incomplete merge: expected {expected_rows} rows, "
            f"but got {len(merged)}."
        )

    prediction_columns = list(MODEL_FILES.keys())

    merged["hs_llms_consensus"] = merged[prediction_columns].mode(axis=1)[0].astype(int)

    if merged[prediction_columns].isna().any().any():
        raise ValueError("Missing predictions found after merging annotations.")

    for column in prediction_columns:
        if not merged[column].isin([0, 1]).all():
            raise ValueError(f"Non-binary predictions found in {column}.")

    subject_metadata = load_subject_metadata(SUBJECTS_FILE)

    merged = merged.merge(
        subject_metadata,
        on="subject_id",
        how="left",
        validate="many_to_one",
    )

    metadata_columns = [
        "diagnosis",
        "bsa",
        "bsf",
        "bso",
    ]

    if merged[metadata_columns].isna().any().any():
        raise ValueError("Missing subject metadata found after merging.")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUTPUT_FILE, index=False)

    print(f"Merged rows: {len(merged)}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
