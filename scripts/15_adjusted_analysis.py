from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

MESSAGE_FILE = Path("results/message_level_analysis.csv")
SUBJECT_FILE = Path("results/subject_level_analysis.csv")

SUMMARY_OUTPUT = Path("results/adjusted_analysis.csv")
FULL_OUTPUT = Path("results/adjusted_analysis_full_coefficients.csv")


HS_COLUMNS = [
    "hs_deepseek_chat",
    "hs_gpt_5_mini",
    "hs_mistral_small_2506",
    "hs_llms_consensus",
]


def count_words(text):
    return len(str(text).split())


def standardize(series):
    return (series - series.mean()) / series.std(ddof=0)


def build_subject_data(message_data):
    data = message_data.copy()

    data["message_length_words"] = data["text"].apply(count_words)

    aggregation = {
        "diagnosis": ("diagnosis", "first"),
        "message_count": ("text", "size"),
        "mean_message_length": ("message_length_words", "mean"),
    }

    for column in HS_COLUMNS:
        aggregation[f"{column}_count"] = (column, "sum")

    return data.groupby("subject_id", sort=False).agg(**aggregation).reset_index()


def validate_subject_data(subject_data, stored_subject_data):
    assert len(subject_data) == 499
    assert subject_data["subject_id"].nunique() == 499

    merged = subject_data.merge(
        stored_subject_data,
        on="subject_id",
        suffixes=("_recomputed", "_stored"),
        validate="one_to_one",
    )

    assert len(merged) == 499

    assert (merged["diagnosis_recomputed"] == merged["diagnosis_stored"]).all()

    assert (merged["message_count_recomputed"] == merged["message_count_stored"]).all()

    for column in HS_COLUMNS:
        recomputed_ratio = (
            merged[f"{column}_count"] / merged["message_count_recomputed"]
        )

        assert np.allclose(
            recomputed_ratio,
            merged[column],
            rtol=0,
            atol=1e-12,
        )

    print("PASS: subject-level aggregation reproduces stored data exactly.")


def fit_fractional_logit(subject_data, hs_column):
    data = subject_data.copy()

    data["depression"] = (data["diagnosis"] == "depression").astype(int)

    data["log_message_count"] = np.log1p(data["message_count"])

    data["log_message_count_z"] = standardize(data["log_message_count"])

    data["mean_message_length_z"] = standardize(data["mean_message_length"])

    data["hs_ratio"] = data[f"{hs_column}_count"] / data["message_count"]

    predictors = [
        "depression",
        "log_message_count_z",
        "mean_message_length_z",
    ]

    X = sm.add_constant(data[predictors])

    model = sm.GLM(
        data["hs_ratio"],
        X,
        family=sm.families.Binomial(),
    )

    result = model.fit(cov_type="HC3")

    return result


def extract_coefficients(result, hs_column):
    conf_int = result.conf_int()

    rows = []

    for term in result.params.index:
        coefficient = result.params[term]
        ci_lower = conf_int.loc[term, 0]
        ci_upper = conf_int.loc[term, 1]

        rows.append(
            {
                "method": hs_column,
                "term": term,
                "coefficient": coefficient,
                "std_error": result.bse[term],
                "z_value": result.tvalues[term],
                "p_value": result.pvalues[term],
                "odds_ratio": np.exp(coefficient),
                "or_ci_lower": np.exp(ci_lower),
                "or_ci_upper": np.exp(ci_upper),
            }
        )

    return rows


def main():
    message_data = pd.read_csv(MESSAGE_FILE)
    stored_subject_data = pd.read_csv(SUBJECT_FILE)

    subject_data = build_subject_data(message_data)

    print("=== ADJUSTED ANALYSIS SAMPLE ===")
    print(f"subjects:                  {len(subject_data)}")
    print(
        "control subjects:          "
        f"{(subject_data['diagnosis'] == 'healthy').sum()}"
    )
    print(
        "depression subjects:       "
        f"{(subject_data['diagnosis'] == 'depression').sum()}"
    )

    print("\n=== COVARIATE SUMMARY ===")
    print(subject_data[["message_count", "mean_message_length"]].describe().to_string())

    print()

    validate_subject_data(
        subject_data,
        stored_subject_data,
    )

    all_coefficient_rows = []
    summary_rows = []

    print("\n=== ADJUSTED USER-LEVEL FRACTIONAL LOGIT GLMS ===")

    for hs_column in HS_COLUMNS:
        result = fit_fractional_logit(subject_data, hs_column)

        coefficient_rows = extract_coefficients(
            result,
            hs_column,
        )

        all_coefficient_rows.extend(coefficient_rows)

        depression_row = next(
            row for row in coefficient_rows if row["term"] == "depression"
        )

        summary_rows.append(depression_row)

        print(f"\n{hs_column}")
        print(f"  depression coefficient: " f"{depression_row['coefficient']:.12f}")
        print(f"  adjusted odds ratio:     " f"{depression_row['odds_ratio']:.12f}")
        print(
            f"  95% CI:                  "
            f"[{depression_row['or_ci_lower']:.12f}, "
            f"{depression_row['or_ci_upper']:.12f}]"
        )
        print(f"  p-value:                 " f"{depression_row['p_value']:.12e}")

    full_data = pd.DataFrame(all_coefficient_rows)
    summary_data = pd.DataFrame(summary_rows)

    FULL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    full_data.to_csv(FULL_OUTPUT, index=False)
    summary_data.to_csv(SUMMARY_OUTPUT, index=False)

    assert len(summary_data) == 4
    assert summary_data["odds_ratio"].notna().all()
    assert summary_data["or_ci_lower"].notna().all()
    assert summary_data["or_ci_upper"].notna().all()
    assert summary_data["p_value"].notna().all()

    print(f"\nSaved to: {SUMMARY_OUTPUT}")
    print(f"Saved to: {FULL_OUTPUT}")


if __name__ == "__main__":
    main()
