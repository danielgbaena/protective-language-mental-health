from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

INPUT_FILE = Path("results/subject_level_analysis.csv")
OUTPUT_FILE = Path("results/effect_sizes.csv")

METHOD_COLUMNS = [
    "hs_deepseek_chat",
    "hs_gpt_5_mini",
    "hs_mistral_small_2506",
    "hs_llms_consensus",
]

N_BOOTSTRAP = 10_000
RANDOM_SEED = 42


def rank_biserial_from_u(u, n_control, n_comparison):
    """
    Rank-biserial correlation for Control vs comparison group.

    Positive values indicate higher HS ranks in Control.
    Negative values indicate higher HS ranks in the comparison group.

    SciPy's mannwhitneyu(control, comparison) returns U for Control.
    """
    return (2 * u) / (n_control * n_comparison) - 1


def calculate_rank_biserial(control_values, comparison_values):
    u, _ = mannwhitneyu(
        control_values,
        comparison_values,
        alternative="two-sided",
    )

    return rank_biserial_from_u(
        u,
        len(control_values),
        len(comparison_values),
    )


def bootstrap_rank_biserial_ci(
    control_values,
    comparison_values,
    rng,
    n_bootstrap=N_BOOTSTRAP,
):
    control_values = np.asarray(control_values, dtype=float)
    comparison_values = np.asarray(comparison_values, dtype=float)

    bootstrap_effects = np.empty(n_bootstrap, dtype=float)

    for index in range(n_bootstrap):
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

        bootstrap_effects[index] = calculate_rank_biserial(
            control_sample,
            comparison_sample,
        )

    ci_lower, ci_upper = np.percentile(
        bootstrap_effects,
        [2.5, 97.5],
    )

    return ci_lower, ci_upper


def run_comparison(
    data,
    method,
    analysis,
    comparison_group,
    control_mask,
    comparison_mask,
    rng,
):
    control_values = data.loc[control_mask, method].to_numpy(dtype=float)
    comparison_values = data.loc[
        comparison_mask,
        method,
    ].to_numpy(dtype=float)

    u, p_value = mannwhitneyu(
        control_values,
        comparison_values,
        alternative="two-sided",
    )

    rank_biserial = rank_biserial_from_u(
        u,
        len(control_values),
        len(comparison_values),
    )

    ci_lower, ci_upper = bootstrap_rank_biserial_ci(
        control_values,
        comparison_values,
        rng,
    )

    return {
        "analysis": analysis,
        "method": method,
        "control_n": len(control_values),
        "comparison_group": comparison_group,
        "comparison_n": len(comparison_values),
        "control_mean": control_values.mean(),
        "comparison_mean": comparison_values.mean(),
        "mean_difference": comparison_values.mean() - control_values.mean(),
        "mannwhitney_u": u,
        "p_value": p_value,
        "rank_biserial": rank_biserial,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
    }


def main():
    data = pd.read_csv(INPUT_FILE)

    assert len(data) == 499
    assert (data["diagnosis"] == "healthy").sum() == 166
    assert (data["diagnosis"] == "depression").sum() == 333
    assert (
        (data["diagnosis"] == "depression")
        & (data["bsa"] == 1)
    ).sum() == 80
    assert (
        (data["diagnosis"] == "depression")
        & (data["bsf"] == 1)
    ).sum() == 240
    assert (
        (data["diagnosis"] == "depression")
        & (data["bso"] == 1)
    ).sum() == 13

    healthy_mask = data["diagnosis"] == "healthy"
    depression_mask = data["diagnosis"] == "depression"

    bsa_mask = depression_mask & (data["bsa"] == 1)
    bsf_mask = depression_mask & (data["bsf"] == 1)
    bso_mask = depression_mask & (data["bso"] == 1)

    restricted_depression_mask = depression_mask & (data["bsa"] == 0)

    assert restricted_depression_mask.sum() == 253

    comparisons = [
        (
            "unrestricted_binary",
            "all_depression",
            depression_mask,
        ),
        (
            "restricted_binary",
            "depression_excluding_bsa",
            restricted_depression_mask,
        ),
        (
            "fine_grained",
            "bsa",
            bsa_mask,
        ),
        (
            "fine_grained",
            "bsf",
            bsf_mask,
        ),
        (
            "fine_grained",
            "bso",
            bso_mask,
        ),
    ]

    rng = np.random.default_rng(RANDOM_SEED)

    output_rows = []

    for analysis, comparison_group, comparison_mask in comparisons:
        print(f"\n=== {analysis}: Control vs {comparison_group} ===")

        for method in METHOD_COLUMNS:
            result = run_comparison(
                data=data,
                method=method,
                analysis=analysis,
                comparison_group=comparison_group,
                control_mask=healthy_mask,
                comparison_mask=comparison_mask,
                rng=rng,
            )

            output_rows.append(result)

            print(f"\n{method}")
            print(f"  control n:          {result['control_n']}")
            print(f"  comparison n:       {result['comparison_n']}")
            print(f"  control mean:        {result['control_mean']:.6f}")
            print(f"  comparison mean:     {result['comparison_mean']:.6f}")
            print(f"  mean difference:     {result['mean_difference']:.6f}")
            print(f"  Mann-Whitney U:      {result['mannwhitney_u']:.6f}")
            print(f"  p-value:             {result['p_value']:.12e}")
            print(f"  rank-biserial:       {result['rank_biserial']:.6f}")
            print(
                "  95% bootstrap CI:    "
                f"[{result['ci_lower']:.6f}, "
                f"{result['ci_upper']:.6f}]"
            )

    output_data = pd.DataFrame(output_rows)

    assert len(output_data) == 20
    assert output_data["rank_biserial"].between(-1, 1).all()
    assert (output_data["ci_lower"] <= output_data["ci_upper"]).all()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    output_data.to_csv(OUTPUT_FILE, index=False)

    print(f"\nSaved to: {OUTPUT_FILE}")
    print(f"Rows written: {len(output_data)}")


if __name__ == "__main__":
    main()
