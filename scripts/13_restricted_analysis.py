from pathlib import Path

import pandas as pd
from scipy.stats import mannwhitneyu


INPUT_FILE = Path("results/subject_level_analysis.csv")
OUTPUT_FILE = Path("results/restricted_group_comparisons.csv")

METHOD_COLUMNS = [
    "hs_deepseek_chat",
    "hs_gpt_5_mini",
    "hs_mistral_small_2506",
    "hs_llms_consensus",
]

EXPECTED_CONTROL_SUBJECTS = 166
EXPECTED_RESTRICTED_DEPRESSION_SUBJECTS = 253
EXPECTED_EXCLUDED_BSA_SUBJECTS = 80


def construct_restricted_sample(data):
    control = data[data["diagnosis"] == "healthy"].copy()

    excluded_bsa = data[
        (data["diagnosis"] == "depression")
        & (data["bsa"] == 1)
    ].copy()

    restricted_depression = data[
        (data["diagnosis"] == "depression")
        & (data["bsa"] == 0)
        & ((data["bsf"] == 1) | (data["bso"] == 1))
    ].copy()

    return control, restricted_depression, excluded_bsa


def validate_restricted_sample(
    data,
    control,
    restricted_depression,
    excluded_bsa,
):
    if len(control) != EXPECTED_CONTROL_SUBJECTS:
        raise ValueError(
            f"Expected {EXPECTED_CONTROL_SUBJECTS} control subjects, "
            f"found {len(control)}."
        )

    if len(restricted_depression) != EXPECTED_RESTRICTED_DEPRESSION_SUBJECTS:
        raise ValueError(
            "Expected "
            f"{EXPECTED_RESTRICTED_DEPRESSION_SUBJECTS} restricted "
            f"depression subjects, found {len(restricted_depression)}."
        )

    if len(excluded_bsa) != EXPECTED_EXCLUDED_BSA_SUBJECTS:
        raise ValueError(
            f"Expected {EXPECTED_EXCLUDED_BSA_SUBJECTS} excluded "
            f"Suffer+Against subjects, found {len(excluded_bsa)}."
        )

    depression = data[data["diagnosis"] == "depression"]

    if len(restricted_depression) + len(excluded_bsa) != len(depression):
        raise ValueError(
            "Restricted and excluded depression groups do not partition "
            "all depression subjects."
        )

    if (restricted_depression["bsa"] != 0).any():
        raise ValueError(
            "Restricted depression group contains Suffer+Against subjects."
        )

    if not (
        (restricted_depression["bsf"] == 1)
        | (restricted_depression["bso"] == 1)
    ).all():
        raise ValueError(
            "Restricted depression group contains subjects outside "
            "Suffer+In favour and Suffer+Other."
        )


def calculate_restricted_comparisons(
    control,
    restricted_depression,
):
    output_rows = []

    for method_column in METHOD_COLUMNS:
        control_values = control[method_column]
        restricted_values = restricted_depression[method_column]

        statistic, p_value = mannwhitneyu(
            control_values,
            restricted_values,
        )

        control_mean = control_values.mean()
        restricted_mean = restricted_values.mean()

        output_rows.append(
            {
                "method": method_column,
                "control_n": len(control_values),
                "restricted_depression_n": len(restricted_values),
                "control_mean": control_mean,
                "restricted_depression_mean": restricted_mean,
                "mean_difference": restricted_mean - control_mean,
                "mannwhitney_u": statistic,
                "p_value": p_value,
            }
        )

    return pd.DataFrame(output_rows)


def main():
    data = pd.read_csv(INPUT_FILE)

    required_columns = [
        "subject_id",
        "diagnosis",
        "bsa",
        "bsf",
        "bso",
        *METHOD_COLUMNS,
    ]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if data[required_columns].isna().any().any():
        raise ValueError("Missing values found in required columns.")

    control, restricted_depression, excluded_bsa = (
        construct_restricted_sample(data)
    )

    validate_restricted_sample(
        data,
        control,
        restricted_depression,
        excluded_bsa,
    )

    print("RESTRICTED ANALYSIS SAMPLE")
    print(f"  all subjects:                   {len(data)}")
    print(f"  control subjects:               {len(control)}")
    print(
        "  restricted depression subjects: "
        f"{len(restricted_depression)}"
    )
    print(f"  excluded Suffer+Against:        {len(excluded_bsa)}")

    results = calculate_restricted_comparisons(
        control,
        restricted_depression,
    )

    print("\nRESTRICTED CONTROL VS DEPRESSION ANALYSIS")

    for _, row in results.iterrows():
        print(f"\n{row['method']}")
        print(f"  control n:                  {int(row['control_n'])}")
        print(
            "  restricted depression n:    "
            f"{int(row['restricted_depression_n'])}"
        )
        print(f"  control mean:               {row['control_mean']:.12f}")
        print(
            "  restricted depression mean: "
            f"{row['restricted_depression_mean']:.12f}"
        )
        print(f"  mean difference:            {row['mean_difference']:.12f}")
        print(f"  Mann-Whitney U:             {row['mannwhitney_u']:.12f}")
        print(f"  p-value:                    {row['p_value']:.12e}")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_FILE, index=False)

    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
