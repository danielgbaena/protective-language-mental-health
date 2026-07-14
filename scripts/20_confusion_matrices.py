from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

EVALUATION_FILE = Path("data/system_evaluation.csv")
OUTPUT_DIR = Path("results/confusion_matrices")
OUTPUT_FILE = OUTPUT_DIR / "confusion_matrices.csv"

MODEL_COLUMNS = {
    "deepseek-chat": "hs_deepseek_chat",
    "gpt-5-mini": "hs_gpt_5_mini",
    "mistral-small-2506": "hs_mistral_small_2506",
}


def main():
    evaluation = pd.read_csv(EVALUATION_FILE)

    required_columns = {"label", *MODEL_COLUMNS.values()}
    missing_columns = required_columns - set(evaluation.columns)
    if missing_columns:
        raise ValueError(
            f"Evaluation file {EVALUATION_FILE} is missing columns: "
            f"{sorted(missing_columns)}"
        )

    rows = []

    for model, prediction_column in MODEL_COLUMNS.items():
        matrix = confusion_matrix(
            evaluation["label"],
            evaluation[prediction_column],
            labels=[0, 1],
        )
        tn, fp, fn, tp = matrix.ravel()

        rows.append(
            {
                "model": model,
                "true_nhs_pred_nhs": int(tn),
                "true_nhs_pred_hs": int(fp),
                "true_hs_pred_nhs": int(fn),
                "true_hs_pred_hs": int(tp),
            }
        )

    results = pd.DataFrame(rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_FILE, index=False)

    print("\nConfusion matrices")
    print(results.to_string(index=False))
    print(f"\nOutput: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
