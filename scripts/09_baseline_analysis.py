from pathlib import Path

import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, spearmanr
from sklearn.metrics import cohen_kappa_score

MESSAGE_LEVEL_FILE = Path("results/message_level_analysis.csv")
SUBJECT_LEVEL_FILE = Path("results/subject_level_analysis.csv")

BASELINE_AGREEMENT_OUTPUT_FILE = Path("results/baseline_agreement.csv")
SPEARMAN_OUTPUT_FILE = Path("results/spearman_correlations.csv")
COARSE_COMPARISON_OUTPUT_FILE = Path("results/coarse_group_comparisons.csv")
FINE_COMPARISON_OUTPUT_FILE = Path("results/fine_group_comparisons.csv")
DIVERGENCE_OUTPUT_FILE = Path("results/hs_sentiment_divergence.csv")

METHOD_COLUMNS = [
    "hs_cardiffnlp_sentiment",
    "hs_support_lexicon",
    "hs_deepseek_chat",
    "hs_gpt_5_mini",
    "hs_mistral_small_2506",
    "hs_llms_consensus",
]


def calculate_baseline_agreement(data, baseline_column):
    consensus = data["hs_llms_consensus"].astype(int)
    baseline = data[baseline_column].astype(int)

    agreement = (baseline == consensus).mean()
    kappa = cohen_kappa_score(baseline, consensus)

    return {
        "agreement": agreement,
        "kappa": kappa,
    }


def calculate_spearman_correlations(data):
    baseline_column = "hs_cardiffnlp_sentiment"
    results = {}

    for method_column in METHOD_COLUMNS:
        if method_column == baseline_column:
            continue

        rho, p_value = spearmanr(
            data[baseline_column],
            data[method_column],
        )

        results[method_column] = {
            "rho": rho,
            "p_value": p_value,
        }

    return results


def calculate_coarse_group_comparisons(data):
    results = {}

    for method_column in METHOD_COLUMNS:
        healthy = data[data["diagnosis"] == "healthy"][method_column]
        depression = data[data["diagnosis"] == "depression"][method_column]

        statistic, p_value = mannwhitneyu(
            healthy,
            depression,
        )

        results[method_column] = {
            "mean_difference": depression.mean() - healthy.mean(),
            "mannwhitney_u": statistic,
            "p_value": p_value,
        }

    return results


def assign_fine_group(row):
    if row["diagnosis"] == "healthy":
        return "healthy"
    if row["bsa"] == 1:
        return "bsa"
    if row["bsf"] == 1:
        return "bsf"
    if row["bso"] == 1:
        return "bso"

    return "unknown"


def calculate_fine_group_comparisons(data):
    data = data.copy()
    data["group_fine"] = data.apply(assign_fine_group, axis=1)

    group_order = ["healthy", "bsa", "bsf", "bso"]
    results = {}

    for method_column in METHOD_COLUMNS:
        samples = [
            data[data["group_fine"] == group][method_column] for group in group_order
        ]

        statistic, p_value = kruskal(*samples)

        results[method_column] = {
            "kruskal_h": statistic,
            "p_value": p_value,
        }

    return results


def calculate_hs_sentiment_divergence(data):
    hs = data["hs_llms_consensus"].astype(int)
    sentiment = data["hs_cardiffnlp_sentiment"].astype(int)

    hs_total = (hs == 1).sum()
    hs_not_sentiment = ((hs == 1) & (sentiment == 0)).sum()

    sentiment_total = (sentiment == 1).sum()
    sentiment_not_hs = ((sentiment == 1) & (hs == 0)).sum()

    return {
        "hs_not_positive_sentiment_ratio": hs_not_sentiment / hs_total,
        "positive_sentiment_not_hs_ratio": sentiment_not_hs / sentiment_total,
        "hs_distribution": hs.value_counts(normalize=True),
        "sentiment_distribution": sentiment.value_counts(normalize=True),
    }


def main():
    message_data = pd.read_csv(MESSAGE_LEVEL_FILE)

    subject_data = pd.read_csv(SUBJECT_LEVEL_FILE)

    agreement_rows = []

    for baseline_column in [
        "hs_cardiffnlp_sentiment",
        "hs_support_lexicon",
    ]:
        results = calculate_baseline_agreement(
            message_data,
            baseline_column,
        )

        agreement_rows.append(
            {
                "baseline": baseline_column,
                "agreement": results["agreement"],
                "kappa": results["kappa"],
            }
        )

        print(baseline_column)
        print(f"  agreement: {results['agreement']:.3f}")
        print(f"  kappa: {results['kappa']:.3f}")
        print()

    agreement_data = pd.DataFrame(agreement_rows)
    agreement_data.to_csv(BASELINE_AGREEMENT_OUTPUT_FILE, index=False)

    print(f"Saved to: {BASELINE_AGREEMENT_OUTPUT_FILE}\n")

    correlation_results = calculate_spearman_correlations(subject_data)

    correlation_rows = []

    for method_column, results in correlation_results.items():
        correlation_rows.append(
            {
                "baseline": "hs_cardiffnlp_sentiment",
                "method": method_column,
                "rho": results["rho"],
                "p_value": results["p_value"],
            }
        )

    correlation_data = pd.DataFrame(correlation_rows)
    correlation_data.to_csv(SPEARMAN_OUTPUT_FILE, index=False)

    print(f"Saved to: {SPEARMAN_OUTPUT_FILE}\n")

    print("Spearman correlations:")

    for method_column, results in correlation_results.items():
        print(
            f"hs_cardiffnlp_sentiment vs {method_column}: "
            f"rho={results['rho']:.3f}, "
            f"p={results['p_value']:.3e}"
        )

    coarse_results = calculate_coarse_group_comparisons(subject_data)

    coarse_rows = []

    for method_column, results in coarse_results.items():
        coarse_rows.append(
            {
                "method": method_column,
                "mean_difference": results["mean_difference"],
                "mannwhitney_u": results["mannwhitney_u"],
                "p_value": results["p_value"],
            }
        )

    coarse_data = pd.DataFrame(coarse_rows)
    coarse_data.to_csv(COARSE_COMPARISON_OUTPUT_FILE, index=False)

    print(f"Saved to: {COARSE_COMPARISON_OUTPUT_FILE}\n")

    print("\nHEALTHY vs DEPRESSION\n")

    for method_column, results in coarse_results.items():
        print(method_column)
        print(
            f"  Δ means = {results['mean_difference']:.3f}, "
            f"p = {results['p_value']:.3e}"
        )

    fine_results = calculate_fine_group_comparisons(subject_data)

    fine_rows = []

    for method_column, results in fine_results.items():
        fine_rows.append(
            {
                "method": method_column,
                "kruskal_h": results["kruskal_h"],
                "p_value": results["p_value"],
            }
        )

    fine_data = pd.DataFrame(fine_rows)
    fine_data.to_csv(FINE_COMPARISON_OUTPUT_FILE, index=False)

    print(f"Saved to: {FINE_COMPARISON_OUTPUT_FILE}\n")

    print("\nFINE-GRAINED COMPARISON (KRUSKAL-WALLIS)\n")

    for method_column, results in fine_results.items():
        print(method_column)
        print(f"  H statistic = {results['kruskal_h']:.3f}")
        print(f"  p-value     = {results['p_value']:.3e}")
        print()

    divergence_results = calculate_hs_sentiment_divergence(message_data)

    divergence_data = pd.DataFrame(
        [
            {
                "hs_not_positive_sentiment_ratio": divergence_results[
                    "hs_not_positive_sentiment_ratio"
                ],
                "positive_sentiment_not_hs_ratio": divergence_results[
                    "positive_sentiment_not_hs_ratio"
                ],
                "hs_0_ratio": divergence_results["hs_distribution"].get(0, 0.0),
                "hs_1_ratio": divergence_results["hs_distribution"].get(1, 0.0),
                "sentiment_0_ratio": divergence_results["sentiment_distribution"].get(
                    0, 0.0
                ),
                "sentiment_1_ratio": divergence_results["sentiment_distribution"].get(
                    1, 0.0
                ),
            }
        ]
    )

    divergence_data.to_csv(DIVERGENCE_OUTPUT_FILE, index=False)

    print(f"Saved to: {DIVERGENCE_OUTPUT_FILE}\n")

    print("\nHS vs Sentiment Divergence (MESSAGE LEVEL)\n")

    print(
        "HS but not positive sentiment: "
        f"{divergence_results['hs_not_positive_sentiment_ratio']:.3f}"
    )
    print(
        "Positive sentiment but not HS: "
        f"{divergence_results['positive_sentiment_not_hs_ratio']:.3f}"
    )

    print("\nBinary distributions:")
    print("HS:", divergence_results["hs_distribution"])
    print("Sentiment:", divergence_results["sentiment_distribution"])


if __name__ == "__main__":
    main()
