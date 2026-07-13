import pandas as pd

from pathlib import Path

import json
import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import UnivariateSpline

INPUT_DIR = Path("results/histogram_values")
OUTPUT_FILE = Path("results/area_analysis.csv")

MODEL_FILES = {
    "deepseek-chat": INPUT_DIR / "deepseek-chat.json",
    "gpt-5-mini": INPUT_DIR / "gpt-5-mini.json",
    "mistral-small-2506": INPUT_DIR / "mistral-small-2506.json",
}

PERCENTAGES = [0, 4, 12, 20, 28, 36, 44, 52, 60, 68, 76, 84, 92, 100]


def load_histograms():
    histograms = {}

    for model_name, path in MODEL_FILES.items():
        with path.open() as file:
            histograms[model_name] = json.load(file)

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
    histograms = load_histograms()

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
