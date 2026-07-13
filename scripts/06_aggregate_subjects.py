from pathlib import Path

import pandas as pd

INPUT_FILE = Path("results/message_level_analysis.csv")
OUTPUT_FILE = Path("results/subject_level_analysis.csv")

PREDICTION_COLUMNS = [
    "hs_deepseek_chat",
    "hs_gpt_5_mini",
    "hs_mistral_small_2506",
    "hs_llms_consensus",
    "hs_cardiffnlp_sentiment",
    "hs_support_lexicon",
]


def main():
    data = pd.read_csv(INPUT_FILE)

    metadata_columns = ["diagnosis", "bsa", "bsf", "bso"]

    metadata_counts = data.groupby("subject_id")[metadata_columns].nunique()

    assert (metadata_counts == 1).all().all()

    subject_data = (
        data.groupby("subject_id")
        .agg(
            {
                "diagnosis": "first",
                "bsa": "first",
                "bsf": "first",
                "bso": "first",
                "message_index": "count",
                **{column: "mean" for column in PREDICTION_COLUMNS},
            }
        )
        .reset_index()
    )

    subject_data = subject_data.rename(columns={"message_index": "message_count"})

    assert len(subject_data) == data["subject_id"].nunique()
    assert subject_data["subject_id"].is_unique
    assert subject_data["message_count"].sum() == len(data)

    assert len(data) == 12862
    assert len(subject_data) == 499

    for column in PREDICTION_COLUMNS:
        assert subject_data[column].between(0, 1).all()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    subject_data.to_csv(OUTPUT_FILE, index=False)

    print(f"Saved to: {OUTPUT_FILE}")

    print(f"Aggregated subjects: {len(subject_data)}")

    print(f"Rows: {len(data)}")
    print(f"Unique subjects: {data['subject_id'].nunique()}")


if __name__ == "__main__":
    main()
