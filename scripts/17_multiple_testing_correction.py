from pathlib import Path

import pandas as pd
from statsmodels.stats.multitest import multipletests

EFFECT_SIZES_FILE = Path("results/effect_sizes.csv")
UNANIMOUS_FILE = Path("results/unanimous_group_comparisons.csv")

PRIMARY_OUTPUT = Path("results/holm_corrected_pairwise_comparisons.csv")
UNANIMOUS_OUTPUT = Path("results/holm_corrected_unanimous_comparisons.csv")


PRIMARY_COMPARISONS = [
    "bsa",
    "bsf",
    "bso",
]

METHODS = [
    "hs_deepseek_chat",
    "hs_gpt_5_mini",
    "hs_mistral_small_2506",
    "hs_llms_consensus",
]

UNANIMOUS_COMPARISON_MAP = {
    "control_vs_bsa": "bsa",
    "control_vs_bsf": "bsf",
    "control_vs_bso": "bso",
}


def holm_correct_family(data):
    data = data.copy()

    reject, adjusted_p, _, _ = multipletests(
        data["p_value"].to_numpy(),
        alpha=0.05,
        method="holm",
    )

    data["holm_p_value"] = adjusted_p
    data["reject_holm_005"] = reject

    return data


def prepare_primary_results(data):
    required_columns = {
        "analysis",
        "comparison_group",
        "method",
        "p_value",
        "rank_biserial",
        "ci_lower",
        "ci_upper",
    }

    assert required_columns.issubset(data.columns)

    primary = data[
        (data["analysis"] == "fine_grained")
        & (data["comparison_group"].isin(PRIMARY_COMPARISONS))
        & (data["method"].isin(METHODS))
    ].copy()

    assert len(primary) == 12

    counts = primary.groupby("method")["comparison_group"].nunique()

    assert (counts == 3).all()
    assert set(primary["method"]) == set(METHODS)
    assert set(primary["comparison_group"]) == set(PRIMARY_COMPARISONS)

    corrected_parts = []

    for method in METHODS:
        method_data = primary[primary["method"] == method].copy()

        assert len(method_data) == 3

        corrected_parts.append(holm_correct_family(method_data))

    corrected = pd.concat(
        corrected_parts,
        ignore_index=True,
    )

    corrected["correction_family"] = (
        "three_control_vs_coping_profile_comparisons_within_method"
    )

    return corrected


def prepare_unanimous_results(data):
    required_columns = {
        "comparison",
        "p_value",
        "rank_biserial",
        "ci_lower",
        "ci_upper",
    }

    assert required_columns.issubset(data.columns)

    unanimous = data[data["comparison"].isin(UNANIMOUS_COMPARISON_MAP)].copy()

    assert len(unanimous) == 3
    assert set(unanimous["comparison"]) == set(UNANIMOUS_COMPARISON_MAP)

    unanimous["comparison_short"] = unanimous["comparison"].map(
        UNANIMOUS_COMPARISON_MAP
    )

    unanimous = holm_correct_family(unanimous)

    unanimous["correction_family"] = (
        "three_control_vs_coping_profile_comparisons_unanimous_labels"
    )

    return unanimous


def print_primary_results(data):
    print("=== PRIMARY FINE-GRAINED COMPARISONS ===")

    for method in METHODS:
        method_data = data[data["method"] == method].sort_values("p_value")

        print(f"\n{method}")

        for _, row in method_data.iterrows():
            print(f"  Control vs {row['comparison_group'].upper()}")
            print(f"    raw p-value:       " f"{row['p_value']:.12e}")
            print(f"    Holm p-value:      " f"{row['holm_p_value']:.12e}")
            print(f"    reject at 0.05:    " f"{bool(row['reject_holm_005'])}")
            print(f"    rank-biserial:     " f"{row['rank_biserial']:.12f}")
            print(
                f"    95% bootstrap CI:  "
                f"[{row['ci_lower']:.12f}, "
                f"{row['ci_upper']:.12f}]"
            )


def print_unanimous_results(data):
    print("\n=== UNANIMOUS-LABEL COMPARISONS ===")

    ordered = data.sort_values("p_value")

    for _, row in ordered.iterrows():
        print(f"\nControl vs " f"{row['comparison_short'].upper()}")
        print(f"  raw p-value:       " f"{row['p_value']:.12e}")
        print(f"  Holm p-value:      " f"{row['holm_p_value']:.12e}")
        print(f"  reject at 0.05:    " f"{bool(row['reject_holm_005'])}")
        print(f"  rank-biserial:     " f"{row['rank_biserial']:.12f}")
        print(
            f"  95% bootstrap CI:  "
            f"[{row['ci_lower']:.12f}, "
            f"{row['ci_upper']:.12f}]"
        )


def main():
    effect_sizes = pd.read_csv(EFFECT_SIZES_FILE)
    unanimous_results = pd.read_csv(UNANIMOUS_FILE)

    primary_corrected = prepare_primary_results(effect_sizes)

    unanimous_corrected = prepare_unanimous_results(unanimous_results)

    PRIMARY_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    primary_corrected.to_csv(PRIMARY_OUTPUT, index=False)
    unanimous_corrected.to_csv(UNANIMOUS_OUTPUT, index=False)

    assert len(primary_corrected) == 12
    assert len(unanimous_corrected) == 3

    assert primary_corrected["holm_p_value"].between(0, 1).all()
    assert unanimous_corrected["holm_p_value"].between(0, 1).all()

    print_primary_results(primary_corrected)
    print_unanimous_results(unanimous_corrected)

    print(f"\nSaved to: {PRIMARY_OUTPUT}")
    print(f"Saved to: {UNANIMOUS_OUTPUT}")

    print("\nPASS: Holm correction completed successfully.")


if __name__ == "__main__":
    main()
