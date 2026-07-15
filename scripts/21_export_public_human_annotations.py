"""
Export the manually annotated evaluation sample without redistributing
MentalRiskES texts.

The script reconstructs the message identifiers by matching the manually
annotated texts against the original MentalRiskES corpus, then exports
only:

    message_id,
    anonymized annotator labels (annotator_1, annotator_2, annotator_3),
    consensus

The exported file is sorted by message_id to guarantee deterministic
reproducibility across executions.

No original MentalRiskES text is redistributed.
"""

from pathlib import Path

import pandas as pd

from utils.corpus_matching import (
    load_corpus_messages,
    reconstruct_message_ids,
)

ROOT = Path(__file__).resolve().parents[1]

ANNOTATIONS_FILE = ROOT / "data" / "human_agreement.csv"

CORPUS_DIR = (
    ROOT / "data" / "raw" / "corpusMentalRiskES" / "processed" / "Depress" / "data"
)

OUTPUT_DIR = ROOT / "data" / "public"

OUTPUT_FILE = OUTPUT_DIR / "human_annotations.csv"


def main():
    print("Loading manual annotations...")

    df = pd.read_csv(ANNOTATIONS_FILE)

    print(f"Loaded {len(df)} manually annotated messages.\n")

    expected_columns = [
        "text",
        "annotator_1",
        "annotator_2",
        "annotator_3",
        "differences_count",
        "consensus",
    ]

    if list(df.columns) != expected_columns:
        raise ValueError(f"Unexpected columns:\n{df.columns.tolist()}")

    print("\nColumn validation OK.")

    lookup = load_corpus_messages()

    print(f"Lookup size: {len(lookup):,}")

    public_df = reconstruct_message_ids(df, lookup)

    expected_rows = len(df)

    if len(public_df) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} matched annotations but got {len(public_df)}."
        )

    public_df = public_df[
        [
            "message_id",
            "annotator_1",
            "annotator_2",
            "annotator_3",
            "consensus",
        ]
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    public_df = public_df.sort_values("message_id").reset_index(drop=True)

    if public_df["message_id"].duplicated().any():
        raise RuntimeError("Duplicate message_id detected.")

    public_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print()
    print(f"Exported {len(public_df)} annotations.")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
