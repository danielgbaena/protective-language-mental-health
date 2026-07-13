import json
from pathlib import Path

import pandas as pd

ANNOTATIONS_FILE = Path("results/message_level_annotations.csv")
BASELINES_FILE = Path(
    "results/baseline_annotations/" "cardiffnlp-twitter-xlm-roberta-base-sentiment.json"
)
OUTPUT_FILE = Path("results/message_level_analysis.csv")


def load_baseline_predictions():
    with BASELINES_FILE.open() as file:
        results = json.load(file)

    rows = []

    for subject in results:
        subject_id = Path(subject["file_name"]).stem

        for message_index, message in enumerate(subject["messages"]):
            rows.append(
                {
                    "subject_id": subject_id,
                    "message_index": message_index,
                    "text": message["text"],
                    "hs_cardiffnlp_sentiment": message["hs_sentiment"],
                    "hs_support_lexicon": message["hs_support"],
                }
            )

    return pd.DataFrame(rows)


def main():
    annotations = pd.read_csv(ANNOTATIONS_FILE)
    baseline_data = load_baseline_predictions()

    merged = annotations.merge(
        baseline_data,
        on=["subject_id", "message_index"],
        how="inner",
        validate="one_to_one",
        suffixes=("_annotations", "_baselines"),
    )

    text_mismatches = (merged["text_annotations"] != merged["text_baselines"]).sum()

    assert len(merged) == len(annotations)
    assert len(merged) == len(baseline_data)

    print(f"Text mismatches: {text_mismatches}")

    assert text_mismatches == 0

    merged = merged.drop(columns=["text_baselines"])
    merged = merged.rename(columns={"text_annotations": "text"})

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUTPUT_FILE, index=False)

    print(f"Saved to: {OUTPUT_FILE}")

    print(f"Annotation rows: {len(annotations)}")
    print(f"Baseline rows: {len(baseline_data)}")
    print(f"Merged rows: {len(merged)}")
    print(f"Columns: {merged.columns.tolist()}")


if __name__ == "__main__":
    main()
