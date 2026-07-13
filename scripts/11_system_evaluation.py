from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

DATA_PATH = Path("data/system_evaluation.csv")

MODEL_COLUMNS = [
    "hs_deepseek_chat",
    "hs_gpt_5_mini",
    "hs_mistral_small_2506",
]

BASELINE_COLUMNS = [
    "hs_cardiffnlp_sentiment",
    "hs_support_lexicon",
]

GOLD_COLUMN = "label"

df = pd.read_csv(DATA_PATH)

required_columns = [
    "text",
    GOLD_COLUMN,
    *MODEL_COLUMNS,
    *BASELINE_COLUMNS,
]

missing_columns = [column for column in required_columns if column not in df.columns]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

if df[required_columns].isna().any().any():
    raise ValueError("Missing values found in required columns.")

binary_columns = [
    GOLD_COLUMN,
    *MODEL_COLUMNS,
    *BASELINE_COLUMNS,
]

for column in binary_columns:
    values = set(df[column].unique())

    if not values.issubset({0, 1}):
        raise ValueError(
            f"Column {column!r} contains non-binary values: {sorted(values)}"
        )

print(f"Rows: {len(df)}")
print("System-evaluation dataset validation passed.")

print("\nPAIRWISE COHEN'S KAPPA (LLMs)")

pairwise_results = []

for i, model_1 in enumerate(MODEL_COLUMNS):
    for model_2 in MODEL_COLUMNS[i + 1 :]:
        kappa = cohen_kappa_score(df[model_1], df[model_2])

        pairwise_results.append(
            {
                "system_1": model_1,
                "system_2": model_2,
                "cohen_kappa": kappa,
            }
        )

        print(f"{model_1} vs {model_2}: {kappa:.4f}")

print("\nCOHEN'S KAPPA (LLMs vs HUMAN MAJORITY VOTE)")

model_gold_results = []

for model in MODEL_COLUMNS:
    kappa = cohen_kappa_score(df[model], df[GOLD_COLUMN])

    model_gold_results.append(
        {
            "system": model,
            "reference": GOLD_COLUMN,
            "cohen_kappa": kappa,
        }
    )

    print(f"{model} vs {GOLD_COLUMN}: {kappa:.4f}")

print("\nCOHEN'S KAPPA (BASELINES vs HUMAN MAJORITY VOTE)")

baseline_gold_results = []

for baseline in BASELINE_COLUMNS:
    kappa = cohen_kappa_score(df[baseline], df[GOLD_COLUMN])

    baseline_gold_results.append(
        {
            "system": baseline,
            "reference": GOLD_COLUMN,
            "cohen_kappa": kappa,
        }
    )

    print(f"{baseline} vs {GOLD_COLUMN}: {kappa:.4f}")

OUTPUT_PATH = Path("results/system_evaluation.csv")

output_rows = []

for result in pairwise_results:
    output_rows.append(
        {
            "comparison_type": "llm_pairwise",
            "system_1": result["system_1"],
            "system_2": result["system_2"],
            "cohen_kappa": result["cohen_kappa"],
        }
    )

for result in model_gold_results:
    output_rows.append(
        {
            "comparison_type": "llm_vs_human_majority",
            "system_1": result["system"],
            "system_2": result["reference"],
            "cohen_kappa": result["cohen_kappa"],
        }
    )

for result in baseline_gold_results:
    output_rows.append(
        {
            "comparison_type": "baseline_vs_human_majority",
            "system_1": result["system"],
            "system_2": result["reference"],
            "cohen_kappa": result["cohen_kappa"],
        }
    )

output_df = pd.DataFrame(output_rows)
output_df.to_csv(OUTPUT_PATH, index=False)

print(f"\nSaved to: {OUTPUT_PATH}")
