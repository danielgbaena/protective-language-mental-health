from pathlib import Path

import krippendorff
import pandas as pd
from sklearn.metrics import cohen_kappa_score

DATA_PATH = Path("data/human_agreement.csv")


ANNOTATOR_COLUMNS = ["annotator_1", "annotator_2", "annotator_3"]

ANNOTATOR_LABELS = {
    "annotator_1": "Annotator 1",
    "annotator_2": "Annotator 2",
    "annotator_3": "Annotator 3",
}


df = pd.read_csv(DATA_PATH)

pairwise_results = []

for i, annotator_1 in enumerate(ANNOTATOR_COLUMNS):
    for annotator_2 in ANNOTATOR_COLUMNS[i + 1 :]:
        kappa = cohen_kappa_score(df[annotator_1], df[annotator_2])

        pairwise_results.append(
            {
                "annotator_1": ANNOTATOR_LABELS[annotator_1],
                "annotator_2": ANNOTATOR_LABELS[annotator_2],
                "cohen_kappa": kappa,
            }
        )

        print(
            f"{ANNOTATOR_LABELS[annotator_1]} vs "
            f"{ANNOTATOR_LABELS[annotator_2]}: {kappa:.4f}"
        )

kappas = [result["cohen_kappa"] for result in pairwise_results]

print(f"Range: {min(kappas):.4f} - {max(kappas):.4f}")

reliability_data = df[ANNOTATOR_COLUMNS].to_numpy().T

alpha = krippendorff.alpha(
    reliability_data=reliability_data,
    level_of_measurement="nominal",
)

print(f"Krippendorff's alpha: {alpha:.4f}")

OUTPUT_PATH = Path("results/human_agreement.csv")

agreement_results = pairwise_results + [
    {
        "annotator_1": "All annotators",
        "annotator_2": "All annotators",
        "cohen_kappa": pd.NA,
        "krippendorff_alpha": alpha,
    }
]

for result in agreement_results[:-1]:
    result["krippendorff_alpha"] = pd.NA

pd.DataFrame(agreement_results).to_csv(OUTPUT_PATH, index=False)

print(f"Saved to: {OUTPUT_PATH}")
