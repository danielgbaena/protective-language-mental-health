"""
Export a public version of the system evaluation sample without redistributing MentalRiskES texts.

This script reconstructs message identifiers for the system evaluation sample
by matching the text field to the original MentalRiskES corpus. It exports only
the following columns:
    - message_id
    - human_label
    - hs_deepseek_chat
    - hs_gpt_5_mini
    - hs_mistral_small_2506
    - hs_cardiffnlp_sentiment
    - hs_support_lexicon

No original MentalRiskES text is redistributed.
"""

import pathlib
import pandas as pd
import sys

from utils.corpus_matching import (
    load_corpus_messages,
    reconstruct_message_ids,
)

INPUT_PATH = pathlib.Path("data/system_evaluation.csv")
OUTPUT_PATH = pathlib.Path("data/public/system_evaluation.csv")

EXPECTED_COLUMNS = [
    "text",
    "label",
    "hs_deepseek_chat",
    "hs_gpt_5_mini",
    "hs_mistral_small_2506",
    "errors count",
    "error type",
    "hs_cardiffnlp_sentiment",
    "hs_support_lexicon",
]

EXPORT_COLUMNS = [
    "message_id",
    "human_label",
    "hs_deepseek_chat",
    "hs_gpt_5_mini",
    "hs_mistral_small_2506",
    "hs_cardiffnlp_sentiment",
    "hs_support_lexicon",
]


def main():
    print(f"Loading system evaluation sample from: {INPUT_PATH}")
    df = pd.read_csv(INPUT_PATH)
    print(f"Loaded {len(df)} rows.")

    # Validate columns
    cols = list(df.columns)
    if cols != EXPECTED_COLUMNS:
        print(
            f"ERROR: Unexpected columns in input CSV.\nExpected: {EXPECTED_COLUMNS}\nFound:    {cols}"
        )
        sys.exit(1)

    # Load MentalRiskES corpus
    print("Loading MentalRiskES corpus for message_id lookup...")
    corpus = load_corpus_messages()

    # Reconstruct message_id for each row by matching text
    print("Reconstructing message_id for evaluation rows...")
    df = reconstruct_message_ids(df, corpus)
    # Rename the manual reference label to make the exported artifact self-explanatory.
    df = df.rename(columns={"label": "human_label"})

    # Export only required columns
    df_export = df[EXPORT_COLUMNS].copy()

    if df_export["message_id"].isna().any():
        print("ERROR: Missing message_id values in export. Aborting.")
        sys.exit(1)

    df_export = df_export.sort_values("message_id").reset_index(drop=True)

    # Check for duplicate message_ids
    n_dupes = df_export["message_id"].duplicated().sum()
    if n_dupes > 0:
        print(f"ERROR: Found {n_dupes} duplicated message_id(s) in export. Aborting.")
        sys.exit(1)

    # Ensure output directory exists
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Save CSV
    df_export.to_csv(OUTPUT_PATH, index=False)
    print(f"Exported {len(df_export)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
