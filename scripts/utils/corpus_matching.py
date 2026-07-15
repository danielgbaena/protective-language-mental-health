from pathlib import Path
import json
import re
import unicodedata

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

CORPUS_DIR = (
    ROOT / "data" / "raw" / "corpusMentalRiskES" / "processed" / "Depress" / "data"
)


def normalize(text: str) -> str:
    """Normalize text before matching."""
    text = unicodedata.normalize("NFKC", text)
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def load_corpus_messages():
    """
    Build a lookup table:

        normalized_text -> message_id
    """

    lookup = {}

    json_files = sorted(CORPUS_DIR.glob("*.json"))

    print(f"Found {len(json_files)} subject files.")

    for json_file in json_files:

        with open(json_file, encoding="utf-8") as f:
            messages = json.load(f)

        for message in messages:

            key = normalize(message["message"])

            if key in lookup:
                raise ValueError(
                    f"Duplicated normalized message detected:\n\n{message['message']}"
                )

            lookup[key] = message["id_message"]

    print(f"Loaded {len(lookup):,} unique messages.\n")

    return lookup


def reconstruct_message_ids(df: pd.DataFrame, lookup: dict) -> pd.DataFrame:
    """
    Replace the 'text' column by a 'message_id' column.

    The input DataFrame must contain a column named 'text'.
    """

    if "text" not in df.columns:
        raise ValueError("Expected a 'text' column.")

    rows = []

    unmatched = []

    for _, row in df.iterrows():

        key = normalize(row["text"])

        if key not in lookup:
            unmatched.append(row["text"])
            continue

        new_row = row.drop(labels=["text"]).to_dict()

        new_row["message_id"] = lookup[key]

        rows.append(new_row)

    print(f"Matched {len(rows)} / {len(df)} messages.")

    if unmatched:

        print("\nUnmatched messages:\n")

        for text in unmatched:
            print(text)
            print("-" * 80)

        raise RuntimeError(f"{len(unmatched)} messages could not be matched.")

    output = pd.DataFrame(rows)

    cols = ["message_id"] + [c for c in output.columns if c != "message_id"]

    return output[cols]
