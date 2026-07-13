import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.interpolate import UnivariateSpline

MESSAGE_LEVEL_FILE = Path("results/message_level_analysis.csv")
SUBJECT_LEVEL_FILE = Path("results/subject_level_analysis.csv")
OUTPUT_DIR = Path("results/figures")

FIGURE_WIDTH = 7
FIGURE_HEIGHT = FIGURE_WIDTH / 1.618

PERCENTAGES = [0, 4, 12, 20, 28, 36, 44, 52, 60, 68, 76, 84, 92, 100]

LONG_LABELS = {
    "depression": "depression",
    "bsa": "Suffer+Against",
    "bsf": "Suffer+In favour",
    "bso": "Suffer+Other",
}

FIGURE_NAMES = {
    "depression": "hs_comparison.png",
    "bsa": "hs_comparison_bsa.png",
    "bsf": "hs_comparison_bsf.png",
    "bso": "hs_comparison_bso.png",
}


def load_generate_histograms():
    script_path = Path(__file__).with_name("08_area_analysis.py")

    spec = importlib.util.spec_from_file_location("area_analysis", script_path)

    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load area-analysis module from {script_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module.generate_histograms


def normalize(values):
    maximum = max(values)

    if maximum == 0:
        return [0 for _ in values]

    return [value / maximum for value in values]


def plot_point_cloud(histograms, label):
    depression_values = [
        histograms[model_name][label]
        for model_name in ["deepseek-chat", "gpt-5-mini", "mistral-small-2506"]
    ]
    healthy_values = [
        histograms[model_name]["healthy"]
        for model_name in ["deepseek-chat", "gpt-5-mini", "mistral-small-2506"]
    ]

    depression_mean = np.mean(
        np.vstack([normalize(values) for values in depression_values]),
        axis=0,
    )
    healthy_mean = np.mean(
        np.vstack([normalize(values) for values in healthy_values]),
        axis=0,
    )

    depression_spline = UnivariateSpline(
        PERCENTAGES,
        depression_mean,
        s=0.01,
    )
    healthy_spline = UnivariateSpline(
        PERCENTAGES,
        healthy_mean,
        s=0.01,
    )

    x_smooth = np.linspace(0, 100, 400)

    plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

    markers = {
        "deepseek-chat": "o",
        "gpt-5-mini": "^",
        "mistral-small-2506": "s",
    }

    for model_name, marker in markers.items():
        plt.scatter(
            PERCENTAGES,
            normalize(histograms[model_name][label]),
            color="red",
            label=f"{model_name} depression",
            alpha=0.6,
            marker=marker,
        )
        plt.scatter(
            PERCENTAGES,
            normalize(histograms[model_name]["healthy"]),
            color="blue",
            label=f"{model_name} healthy",
            alpha=0.6,
            marker=marker,
        )

    plt.plot(
        x_smooth,
        depression_spline(x_smooth),
        color="red",
        label="depression trend",
    )
    plt.plot(
        x_smooth,
        healthy_spline(x_smooth),
        color="blue",
        label="healthy trend",
    )

    plt.xticks(
        PERCENTAGES,
        [f"{percentage}%" for percentage in PERCENTAGES],
        rotation=45,
    )
    plt.xlabel("HS")
    plt.ylabel("subjects count")

    if label == "depression":
        plt.title("HS comparison")
    else:
        plt.title(f"HS comparison when {LONG_LABELS[label]}")

    plt.legend()
    plt.grid(True)

    output_path = OUTPUT_DIR / FIGURE_NAMES[label]

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved to: {output_path}")


def assign_group(row):
    if row["diagnosis"] == "healthy":
        return "Control"
    if row["bsa"] == 1:
        return "Suffer+Against"
    if row["bsf"] == 1:
        return "Suffer+In favour"
    if row["bso"] == 1:
        return "Suffer+Other"

    return "unknown"


def plot_baseline_comparison(data):
    data = data.copy()
    data["group_fine_named"] = data.apply(assign_group, axis=1)

    group_order = [
        "Control",
        "Suffer+Against",
        "Suffer+In favour",
        "Suffer+Other",
    ]

    plot_data = data.melt(
        id_vars=["group_fine_named"],
        value_vars=[
            "hs_cardiffnlp_sentiment",
            "hs_support_lexicon",
            "hs_llms_consensus",
        ],
        var_name="method",
        value_name="hs_ratio",
    )

    plot_data["method"] = plot_data["method"].replace(
        {
            "hs_cardiffnlp_sentiment": "sentiment baseline",
            "hs_support_lexicon": "lexical support baseline",
            "hs_llms_consensus": "LLM consensus",
        }
    )

    plt.figure(figsize=(FIGURE_WIDTH, FIGURE_HEIGHT))

    sns.violinplot(
        data=plot_data,
        x="group_fine_named",
        y="hs_ratio",
        hue="method",
        order=group_order,
        cut=0,
        inner="quartile",
    )

    plt.title("Comparison of HS estimates across methods and user groups")
    plt.xlabel("user group")
    plt.ylabel("HS ratio")
    plt.legend(title="", loc="upper right")
    plt.tight_layout()

    output_path = OUTPUT_DIR / "hs_comparison_baselines_groups.png"

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved to: {output_path}")


def main():
    message_level_data = pd.read_csv(MESSAGE_LEVEL_FILE)
    subject_level_data = pd.read_csv(SUBJECT_LEVEL_FILE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    generate_histograms = load_generate_histograms()
    histograms = generate_histograms(message_level_data)

    for label in ["depression", "bsa", "bsf", "bso"]:
        plot_point_cloud(histograms, label)

    plot_baseline_comparison(subject_level_data)


if __name__ == "__main__":
    main()
