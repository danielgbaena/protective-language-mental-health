from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


INPUT_FILE = Path("results/message_level_analysis.csv")

COVERAGE_OUTPUT = Path("results/unanimous_coverage.csv")
COMPARISONS_OUTPUT = Path("results/unanimous_group_comparisons.csv")


LLM_COLUMNS = [
    "hs_deepseek_chat",
    "hs_gpt_5_mini",
    "hs_mistral_small_2506",
]

BOOTSTRAP_ITERATIONS = 10000
RANDOM_SEED = 42


def assign_group(row):
    if row["diagnosis"] == "healthy":
        return "control"
    if row["bsa"] == 1:
        return "bsa"
    if row["bsf"] == 1:
        return "bsf"
    if row["bso"] == 1:
        return "bso"

    return "unknown"


def rank_biserial_from_u(u_statistic, n_control, n_comparison):
    """
    Positive values indicate higher ranks in the control group.

    scipy.stats.mannwhitneyu(control, comparison) returns U
    corresponding to the control sample.
    """
    return (
        2 * u_statistic / (n_control * n_comparison)
        - 1
    )


def bootstrap_rank_biserial(
    control_values,
    comparison_values,
    iterations=BOOTSTRAP_ITERATIONS,
    seed=RANDOM_SEED,
):
    rng = np.random.default_rng(seed)

    control_values = np.asarray(control_values, dtype=float)
    comparison_values = np.asarray(comparison_values, dtype=float)

    bootstrap_effects = np.empty(iterations)

    for index in range(iterations):
        control_sample = rng.choice(
            control_values,
            size=len(control_values),
            replace=True,
        )

        comparison_sample = rng.choice(
            comparison_values,
            size=len(comparison_values),
            replace=True,
        )

        u_statistic, _ = mannwhitneyu(
            control_sample,
            comparison_sample,
            alternative="two-sided",
        )

        bootstrap_effects[index] = rank_biserial_from_u(
            u_statistic,
            len(control_sample),
            len(comparison_sample),
        )

    ci_lower, ci_upper = np.percentile(
        bootstrap_effects,
        [2.5, 97.5],
    )

    return ci_lower, ci_upper


def prepare_data(data):
    data = data.copy()

    data["group_fine"] = data.apply(assign_group, axis=1)

    data["unanimous"] = (
        data[LLM_COLUMNS].nunique(axis=1) == 1
    )

    unanimous = data[data["unanimous"]].copy()

    unanimous["hs_unanimous"] = unanimous[
        "hs_deepseek_chat"
    ].astype(int)

    return data, unanimous


def calculate_coverage(data):
    rows = []

    overall_unanimous = int(data["unanimous"].sum())

    rows.append(
        {
            "group": "overall",
            "total_messages": len(data),
            "unanimous_messages": overall_unanimous,
            "message_coverage": overall_unanimous / len(data),
            "total_subjects": data["subject_id"].nunique(),
            "retained_subjects": data.loc[
                data["unanimous"],
                "subject_id",
            ].nunique(),
        }
    )

    for group in ["control", "bsa", "bsf", "bso"]:
        group_data = data[data["group_fine"] == group]

        unanimous_messages = int(
            group_data["unanimous"].sum()
        )

        rows.append(
            {
                "group": group,
                "total_messages": len(group_data),
                "unanimous_messages": unanimous_messages,
                "message_coverage": (
                    unanimous_messages / len(group_data)
                ),
                "total_subjects": (
                    group_data["subject_id"].nunique()
                ),
                "retained_subjects": (
                    group_data.loc[
                        group_data["unanimous"],
                        "subject_id",
                    ].nunique()
                ),
            }
        )

    return pd.DataFrame(rows)


def aggregate_subjects(unanimous):
    subject_data = (
        unanimous.groupby("subject_id", sort=False)
        .agg(
            diagnosis=("diagnosis", "first"),
            bsa=("bsa", "first"),
            bsf=("bsf", "first"),
            bso=("bso", "first"),
            unanimous_message_count=("hs_unanimous", "size"),
            unanimous_hs_count=("hs_unanimous", "sum"),
        )
        .reset_index()
    )

    subject_data["group_fine"] = subject_data.apply(
        assign_group,
        axis=1,
    )

    subject_data["hs_unanimous_ratio"] = (
        subject_data["unanimous_hs_count"]
        / subject_data["unanimous_message_count"]
    )

    return subject_data


def compare_groups(
    subject_data,
    comparison_name,
    comparison_values,
    seed,
):
    control_values = subject_data.loc[
        subject_data["group_fine"] == "control",
        "hs_unanimous_ratio",
    ].to_numpy()

    comparison_values = np.asarray(
        comparison_values,
        dtype=float,
    )

    u_statistic, p_value = mannwhitneyu(
        control_values,
        comparison_values,
        alternative="two-sided",
    )

    rank_biserial = rank_biserial_from_u(
        u_statistic,
        len(control_values),
        len(comparison_values),
    )

    ci_lower, ci_upper = bootstrap_rank_biserial(
        control_values,
        comparison_values,
        seed=seed,
    )

    return {
        "comparison": comparison_name,
        "control_n": len(control_values),
        "comparison_n": len(comparison_values),
        "control_mean": control_values.mean(),
        "comparison_mean": comparison_values.mean(),
        "mean_difference": (
            comparison_values.mean()
            - control_values.mean()
        ),
        "mannwhitney_u": u_statistic,
        "p_value": p_value,
        "rank_biserial": rank_biserial,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
    }


def calculate_comparisons(subject_data):
    comparisons = [
        (
            "control_vs_all_depression",
            subject_data.loc[
                subject_data["diagnosis"] == "depression",
                "hs_unanimous_ratio",
            ].to_numpy(),
        ),
        (
            "control_vs_bsa",
            subject_data.loc[
                subject_data["group_fine"] == "bsa",
                "hs_unanimous_ratio",
            ].to_numpy(),
        ),
        (
            "control_vs_bsf",
            subject_data.loc[
                subject_data["group_fine"] == "bsf",
                "hs_unanimous_ratio",
            ].to_numpy(),
        ),
        (
            "control_vs_bso",
            subject_data.loc[
                subject_data["group_fine"] == "bso",
                "hs_unanimous_ratio",
            ].to_numpy(),
        ),
    ]

    rows = []

    for index, (comparison_name, comparison_values) in enumerate(
        comparisons
    ):
        rows.append(
            compare_groups(
                subject_data,
                comparison_name,
                comparison_values,
                seed=RANDOM_SEED + index,
            )
        )

    return pd.DataFrame(rows)


def main():
    data = pd.read_csv(INPUT_FILE)

    data, unanimous = prepare_data(data)

    print("=== UNANIMOUS-LABEL SENSITIVITY ANALYSIS ===")
    print(f"messages:                  {len(data)}")
    print(f"unanimous messages:        {len(unanimous)}")
    print(f"unanimous coverage:        {len(unanimous) / len(data):.6f}")
    print(f"subjects:                  {data['subject_id'].nunique()}")
    print(
        "subjects retained:         "
        f"{unanimous['subject_id'].nunique()}"
    )

    coverage_data = calculate_coverage(data)

    print("\n=== COVERAGE ===")
    print(coverage_data.to_string(index=False))

    subject_data = aggregate_subjects(unanimous)

    comparison_data = calculate_comparisons(subject_data)

    print("\n=== USER-LEVEL COMPARISONS ===")

    for _, row in comparison_data.iterrows():
        print(f"\n{row['comparison']}")
        print(f"  control n:          {int(row['control_n'])}")
        print(f"  comparison n:       {int(row['comparison_n'])}")
        print(f"  control mean:        {row['control_mean']:.12f}")
        print(f"  comparison mean:     {row['comparison_mean']:.12f}")
        print(f"  mean difference:     {row['mean_difference']:.12f}")
        print(f"  Mann-Whitney U:      {row['mannwhitney_u']:.12f}")
        print(f"  p-value:             {row['p_value']:.12e}")
        print(f"  rank-biserial:       {row['rank_biserial']:.12f}")
        print(
            f"  95% bootstrap CI:    "
            f"[{row['ci_lower']:.12f}, "
            f"{row['ci_upper']:.12f}]"
        )

    assert len(data) == 12862
    assert data["subject_id"].nunique() == 499

    assert len(unanimous) == 10355
    assert unanimous["subject_id"].nunique() == 499

    assert (
        unanimous[LLM_COLUMNS]
        .nunique(axis=1)
        .eq(1)
        .all()
    )

    assert len(coverage_data) == 5
    assert len(comparison_data) == 4

    assert (
        coverage_data["retained_subjects"]
        == coverage_data["total_subjects"]
    ).all()

    assert comparison_data["rank_biserial"].notna().all()
    assert comparison_data["ci_lower"].notna().all()
    assert comparison_data["ci_upper"].notna().all()

    # Expected substantive directions.
    binary = comparison_data.loc[
        comparison_data["comparison"]
        == "control_vs_all_depression"
    ].iloc[0]

    bsa = comparison_data.loc[
        comparison_data["comparison"]
        == "control_vs_bsa"
    ].iloc[0]

    bsf = comparison_data.loc[
        comparison_data["comparison"]
        == "control_vs_bsf"
    ].iloc[0]

    bso = comparison_data.loc[
        comparison_data["comparison"]
        == "control_vs_bso"
    ].iloc[0]

    assert binary["mean_difference"] < 0
    assert bsa["mean_difference"] > 0
    assert bsf["mean_difference"] < 0
    assert bso["mean_difference"] < 0

    COVERAGE_OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    coverage_data.to_csv(
        COVERAGE_OUTPUT,
        index=False,
    )

    comparison_data.to_csv(
        COMPARISONS_OUTPUT,
        index=False,
    )

    print(f"\nSaved to: {COVERAGE_OUTPUT}")
    print(f"Saved to: {COMPARISONS_OUTPUT}")

    print(
        "\nPASS: unanimous-label sensitivity analysis "
        "completed successfully."
    )


if __name__ == "__main__":
    main()
