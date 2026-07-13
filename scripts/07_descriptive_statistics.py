from pathlib import Path

import pandas as pd
from scipy.stats import mannwhitneyu

INPUT_FILE = Path("results/message_level_analysis.csv")
OUTPUT_FILE = Path("results/descriptive_statistics.csv")

LLM_COLUMNS = [
    "hs_deepseek_chat",
    "hs_gpt_5_mini",
    "hs_mistral_small_2506",
]


def analyze_hs_messages(data, diagnosis_column, prediction_column):
    grouped_stats = data.groupby(diagnosis_column)[prediction_column].agg(
        ["sum", "mean", "std", "count"]
    )

    healthy_messages = data[data[diagnosis_column] == "healthy"][prediction_column]
    depression_messages = data[data[diagnosis_column] == "depression"][
        prediction_column
    ]

    statistic, p_value = mannwhitneyu(
        healthy_messages,
        depression_messages,
        alternative="two-sided",
    )

    return {
        "total_hs": grouped_stats["sum"],
        "mean_hs": grouped_stats["mean"],
        "std_hs": grouped_stats["std"],
        "num_messages": grouped_stats["count"],
        "p_value": p_value,
        "test_statistic": statistic,
    }


def main():
    data = pd.read_csv(INPUT_FILE)

    output_rows = []

    for prediction_column in LLM_COLUMNS:
        results = analyze_hs_messages(
            data,
            "diagnosis",
            prediction_column,
        )

        for diagnosis in ["depression", "healthy"]:
            output_rows.append(
                {
                    "method": prediction_column,
                    "diagnosis": diagnosis,
                    "total_hs": results["total_hs"][diagnosis],
                    "mean_hs": results["mean_hs"][diagnosis],
                    "std_hs": results["std_hs"][diagnosis],
                    "num_messages": results["num_messages"][diagnosis],
                    "mannwhitney_u": results["test_statistic"],
                    "p_value": results["p_value"],
                }
            )

        print(f"\n{prediction_column}")

        for diagnosis in ["depression", "healthy"]:
            print(f"  {diagnosis}:")
            print(f"    total_hs: {results['total_hs'][diagnosis]}")
            print(f"    mean_hs: {results['mean_hs'][diagnosis]}")
            print(f"    std_hs: {results['std_hs'][diagnosis]}")
            print(f"    num_messages: {results['num_messages'][diagnosis]}")

        print(f"  test_statistic: {results['test_statistic']}")
        print(f"  p_value: {results['p_value']}")

    print(f"Rows: {len(data)}")

    output_data = pd.DataFrame(output_rows)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    output_data.to_csv(OUTPUT_FILE, index=False)

    print(f"\nSaved to: {OUTPUT_FILE}")

    print(f"Unique subjects: {data['subject_id'].nunique()}")


if __name__ == "__main__":
    main()
