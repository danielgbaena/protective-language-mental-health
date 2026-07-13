from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import simpson
from scipy.interpolate import UnivariateSpline

INPUT_FILE = Path("results/message_level_analysis.csv")
OUTPUT_FILE = Path("results/area_analysis.csv")

MODEL_COLUMNS = {
    "deepseek-chat": "hs_deepseek_chat",
    "gpt-5-mini": "hs_gpt_5_mini",
    "mistral-small-2506": "hs_mistral_small_2506",
}

GROUP_NAMES = ["depression", "bsa", "bsf", "bso", "healthy"]

PERCENTAGES = [0, 4, 12, 20, 28, 36, 44, 52, 60, 68, 76, 84, 92, 100]


def aggregate_subjects(data, model_column):
    return (
        data.groupby("subject_id", sort=False)
        .agg(
            hs_count=(model_column, "sum"),
            messages_count=(model_column, "size"),
            diagnosis=("diagnosis", "first"),
            bsa=("bsa", "first"),
            bsf=("bsf", "first"),
            bso=("bso", "first"),
        )
        .reset_index()
    )


def calculate_histogram_values(subject_data, group_name):
    if group_name == "healthy":
        data = subject_data[subject_data["diagnosis"] == "healthy"]
    elif group_name == "depression":
        data = subject_data[subject_data["diagnosis"] == "depression"]
    else:
        data = subject_data[
            (subject_data["diagnosis"] == "depression")
            & (subject_data[group_name] == 1)
        ]

    values, _ = np.histogram(data["hs_percentage"], bins=10)

    histogram_values = [int(value) for value in values]
    histogram_values.insert(0, 0)
    histogram_values.extend([0, 0, 0])

    return histogram_values


def generate_histograms(data):
    histograms = {}

    for model_name, model_column in MODEL_COLUMNS.items():
        subject_data = aggregate_subjects(data, model_column)

        subject_data["hs_percentage"] = (
            subject_data["hs_count"] / subject_data["messages_count"] * 100
        )

        histograms[model_name] = {
            group_name: calculate_histogram_values(subject_data, group_name)
            for group_name in GROUP_NAMES
        }

    return histograms


def normalize(data):
    return [value / max(data) if max(data) != 0 else 0 for value in data]


def calculate_areas(
    deepseek_depression,
    deepseek_healthy,
    gpt_depression,
    gpt_healthy,
    mistral_depression,
    mistral_healthy,
):
    depression_spline = UnivariateSpline(
        PERCENTAGES,
        np.mean(
            np.vstack(
                [
                    normalize(mistral_depression),
                    normalize(gpt_depression),
                    normalize(deepseek_depression),
                ]
            ),
            axis=0,
        ),
        s=0.01,
    )

    healthy_spline = UnivariateSpline(
        PERCENTAGES,
        np.mean(
            np.vstack(
                [
                    normalize(deepseek_healthy),
                    normalize(gpt_healthy),
                    normalize(mistral_healthy),
                ]
            ),
            axis=0,
        ),
        s=0.01,
    )

    x_smooth = np.linspace(0, 100, 400)

    y_depression_smooth = depression_spline(x_smooth)
    y_healthy_smooth = healthy_spline(x_smooth)

    return {
        "depression_trend_line_area": simpson(
            y=y_depression_smooth,
            x=x_smooth,
        ),
        "healthy_trend_line_area": simpson(
            y=y_healthy_smooth,
            x=x_smooth,
        ),
    }


def calculate_area_difference(areas):
    depression_area = areas["depression_trend_line_area"]
    healthy_area = areas["healthy_trend_line_area"]

    if depression_area < healthy_area:
        return {
            "higher_group": "healthy",
            "extra_hs_ratio": 1 - depression_area / healthy_area,
        }

    return {
        "higher_group": "depression",
        "extra_hs_ratio": 1 - healthy_area / depression_area,
    }


def main():
    data = pd.read_csv(INPUT_FILE)

    histograms = generate_histograms(data)

    output_rows = []

    for label in ["depression", "bsa", "bsf", "bso"]:
        areas = calculate_areas(
            histograms["deepseek-chat"][label],
            histograms["deepseek-chat"]["healthy"],
            histograms["gpt-5-mini"][label],
            histograms["gpt-5-mini"]["healthy"],
            histograms["mistral-small-2506"][label],
            histograms["mistral-small-2506"]["healthy"],
        )

        print(f"\n{label}")
        print(
            "  depression_trend_line_area:",
            areas["depression_trend_line_area"],
        )
        print(
            "  healthy_trend_line_area:",
            areas["healthy_trend_line_area"],
        )

        area_difference = calculate_area_difference(areas)

        output_rows.append(
            {
                "label": label,
                "depression_trend_line_area": areas["depression_trend_line_area"],
                "healthy_trend_line_area": areas["healthy_trend_line_area"],
                "higher_group": area_difference["higher_group"],
                "extra_hs_ratio": area_difference["extra_hs_ratio"],
            }
        )

        print(
            "  higher_group:",
            area_difference["higher_group"],
        )
        print(
            "  extra_hs_ratio:",
            area_difference["extra_hs_ratio"],
        )

    output_data = pd.DataFrame(output_rows)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    output_data.to_csv(OUTPUT_FILE, index=False)

    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
