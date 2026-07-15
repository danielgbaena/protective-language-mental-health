import json
import re
from pathlib import Path

from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.metrics import (
    cohen_kappa_score,
    precision_recall_fscore_support,
)
import krippendorff

# ============================================================
# Files
# ============================================================

RAW_CORPUS_PATH = Path("data/raw/corpusMentalRiskES")
RAW_MESSAGES_PATH = RAW_CORPUS_PATH / "processed" / "Depress" / "data"
RAW_GOLD_FILE = RAW_CORPUS_PATH / "processed" / "Depress" / "gold" / "gold_label.csv"

MESSAGE_FILE = Path("results/message_level_analysis.csv")
EFFECT_SIZES_FILE = Path("results/effect_sizes.csv")
ADJUSTED_FILE = Path("results/adjusted_analysis.csv")
UNANIMOUS_COVERAGE_FILE = Path("results/unanimous_coverage.csv")
UNANIMOUS_COMPARISONS_FILE = Path("results/unanimous_group_comparisons.csv")
HOLM_PRIMARY_FILE = Path("results/holm_corrected_pairwise_comparisons.csv")
HOLM_UNANIMOUS_FILE = Path("results/holm_corrected_unanimous_comparisons.csv")
HUMAN_FILE = Path("data/human_agreement.csv")
SYSTEM_EVALUATION_FILE = Path("data/system_evaluation.csv")


LLM_COLUMNS = [
    "hs_deepseek_chat",
    "hs_gpt_5_mini",
    "hs_mistral_small_2506",
]

ALL_ANNOTATION_COLUMNS = [
    "hs_support_lexicon",
    "hs_cardiffnlp_sentiment",
    "hs_deepseek_chat",
    "hs_gpt_5_mini",
    "hs_mistral_small_2506",
    "hs_llms_consensus",
]


# ============================================================
# Helpers
# ============================================================

audit_rows = []


def add_check(
    section,
    claim,
    manuscript_value,
    observed_value,
    status,
    source,
    notes="",
):
    audit_rows.append(
        {
            "section": section,
            "claim": claim,
            "manuscript_value": manuscript_value,
            "observed_value": observed_value,
            "status": status,
            "source": source,
            "notes": notes,
        }
    )


def check_exact(
    section,
    claim,
    manuscript_value,
    observed_value,
    source,
    notes="",
):
    status = "VERIFIED" if manuscript_value == observed_value else "INCORRECT"

    add_check(
        section,
        claim,
        manuscript_value,
        observed_value,
        status,
        source,
        notes,
    )


def check_close(
    section,
    claim,
    manuscript_value,
    observed_value,
    source,
    atol=5e-4,
    notes="",
):
    status = (
        "VERIFIED"
        if np.isclose(
            float(manuscript_value),
            float(observed_value),
            atol=atol,
            rtol=0,
        )
        else "INCORRECT"
    )

    add_check(
        section,
        claim,
        manuscript_value,
        observed_value,
        status,
        source,
        notes,
    )


def check_round(
    section,
    claim,
    manuscript_value,
    observed_value,
    decimals,
    source,
    notes="",
):
    quantizer = Decimal("1").scaleb(-decimals)
    rounded_observed = Decimal(str(observed_value)).quantize(
        quantizer,
        rounding=ROUND_HALF_UP,
    )
    expected = Decimal(str(manuscript_value))
    status = "VERIFIED" if rounded_observed == expected else "INCORRECT"

    add_check(
        section,
        claim,
        manuscript_value,
        observed_value,
        status,
        source,
        notes,
    )


def add_unavailable_check(
    section,
    claim,
    manuscript_value,
    source,
    notes,
):
    add_check(
        section,
        claim,
        manuscript_value,
        "UNAVAILABLE",
        "NEEDS_VERIFICATION",
        source,
        notes,
    )


def derive_group_fine(df):
    df = df.copy()

    df["group_fine"] = "control"
    df.loc[df["bsa"] == 1, "group_fine"] = "bsa"
    df.loc[df["bsf"] == 1, "group_fine"] = "bsf"
    df.loc[df["bso"] == 1, "group_fine"] = "bso"

    return df


def majority_vote(values):
    return int(sum(values) >= 2)


# ============================================================
# Load data
# ============================================================

messages = pd.read_csv(MESSAGE_FILE)
messages = derive_group_fine(messages)

effect_sizes = pd.read_csv(EFFECT_SIZES_FILE)
adjusted = pd.read_csv(ADJUSTED_FILE)
unanimous_coverage = pd.read_csv(UNANIMOUS_COVERAGE_FILE)
unanimous_comparisons = pd.read_csv(UNANIMOUS_COMPARISONS_FILE)
holm_primary = pd.read_csv(HOLM_PRIMARY_FILE)
holm_unanimous = pd.read_csv(HOLM_UNANIMOUS_FILE)
human = pd.read_csv(HUMAN_FILE)
system = pd.read_csv(SYSTEM_EVALUATION_FILE)


# ============================================================
# 1. DATA SECTION
# ============================================================

section = "Data"

group_expected = {
    "control": (166, 4480),
    "bsa": (80, 2127),
    "bsf": (240, 5998),
    "bso": (13, 257),
}

for group, (expected_subjects, expected_messages) in group_expected.items():
    subset = messages[messages["group_fine"] == group]

    check_exact(
        section,
        f"{group} subjects",
        expected_subjects,
        subset["subject_id"].nunique(),
        MESSAGE_FILE,
    )

    check_exact(
        section,
        f"{group} texts used",
        expected_messages,
        len(subset),
        MESSAGE_FILE,
    )

check_exact(
    section,
    "Total subjects",
    499,
    messages["subject_id"].nunique(),
    MESSAGE_FILE,
)

check_exact(
    section,
    "Total texts used",
    12862,
    len(messages),
    MESSAGE_FILE,
)

raw_corpus_available = (
    RAW_GOLD_FILE.is_file()
    and RAW_MESSAGES_PATH.is_dir()
    and any(RAW_MESSAGES_PATH.glob("*.json"))
)

if raw_corpus_available:
    raw_gold = pd.read_csv(RAW_GOLD_FILE, sep="\t")

    raw_counts = {
        "control": {"subjects": 0, "original": 0, "retained_gt5": 0},
        "bsa": {"subjects": 0, "original": 0, "retained_gt5": 0},
        "bsf": {"subjects": 0, "original": 0, "retained_gt5": 0},
        "bso": {"subjects": 0, "original": 0, "retained_gt5": 0},
    }

    for file_path in sorted(RAW_MESSAGES_PATH.glob("*.json")):
        subject_id = file_path.stem
        subject_row = raw_gold.loc[raw_gold["nick"] == subject_id]

        if len(subject_row) != 1:
            raise ValueError(
                f"{subject_id}: expected exactly one raw gold row, found {len(subject_row)}"
            )

        subject_row = subject_row.iloc[0]

        if int(subject_row["bsa"]) == 1:
            group = "bsa"
        elif int(subject_row["bsf"]) == 1:
            group = "bsf"
        elif int(subject_row["bso"]) == 1:
            group = "bso"
        else:
            group = "control"

        with file_path.open(encoding="utf-8") as file:
            raw_messages = json.load(file)

        token_counts = [
            len(re.findall(r"\w+", message["message"])) for message in raw_messages
        ]

        raw_counts[group]["subjects"] += 1
        raw_counts[group]["original"] += len(raw_messages)
        raw_counts[group]["retained_gt5"] += sum(count > 5 for count in token_counts)

    for group, (expected_subjects, expected_messages) in group_expected.items():
        check_exact(
            section,
            f"{group} raw subjects",
            expected_subjects,
            raw_counts[group]["subjects"],
            RAW_GOLD_FILE,
        )

        check_exact(
            section,
            f"{group} original texts",
            {
                "control": 6287,
                "bsa": 2756,
                "bsf": 7926,
                "bso": 401,
            }[group],
            raw_counts[group]["original"],
            RAW_MESSAGES_PATH,
        )

        check_exact(
            section,
            f"{group} retained texts under >5-token preprocessing rule",
            expected_messages,
            raw_counts[group]["retained_gt5"],
            RAW_MESSAGES_PATH,
        )

    check_exact(
        section,
        "Total original texts",
        17370,
        sum(counts["original"] for counts in raw_counts.values()),
        RAW_MESSAGES_PATH,
    )

    check_exact(
        section,
        "Total retained texts under >5-token preprocessing rule",
        12862,
        sum(counts["retained_gt5"] for counts in raw_counts.values()),
        RAW_MESSAGES_PATH,
    )
else:
    unavailable_notes = (
        "Raw MentalRiskES corpus unavailable; restore "
        "data/raw/corpusMentalRiskES to verify this claim."
    )

    unavailable_raw_claims = [
        ("control raw subjects", 166, RAW_GOLD_FILE),
        ("control original texts", 6287, RAW_MESSAGES_PATH),
        ("bsa raw subjects", 80, RAW_GOLD_FILE),
        ("bsa original texts", 2756, RAW_MESSAGES_PATH),
        ("bsf raw subjects", 240, RAW_GOLD_FILE),
        ("bsf original texts", 7926, RAW_MESSAGES_PATH),
        ("bso raw subjects", 13, RAW_GOLD_FILE),
        ("bso original texts", 401, RAW_MESSAGES_PATH),
        ("Total original texts", 17370, RAW_MESSAGES_PATH),
        (
            "Total retained texts under >5-token preprocessing rule",
            12862,
            RAW_MESSAGES_PATH,
        ),
    ]

    for claim, manuscript_value, source in unavailable_raw_claims:
        add_unavailable_check(
            section,
            claim,
            manuscript_value,
            source,
            unavailable_notes,
        )


# ============================================================
# 2. INTER-LLM AGREEMENT
# ============================================================

section = "Evaluation: inter-LLM agreement"

inter_llm_expected = {
    (
        "hs_deepseek_chat",
        "hs_mistral_small_2506",
    ): 0.773,
    (
        "hs_deepseek_chat",
        "hs_gpt_5_mini",
    ): 0.683,
    (
        "hs_gpt_5_mini",
        "hs_mistral_small_2506",
    ): 0.586,
}

for (left, right), expected in inter_llm_expected.items():
    observed = cohen_kappa_score(
        system[left],
        system[right],
    )

    check_round(
        section,
        f"{left} vs {right} Cohen kappa",
        expected,
        observed,
        3,
        SYSTEM_EVALUATION_FILE,
    )


# ============================================================
# 3. HUMAN ANNOTATION RELIABILITY
# ============================================================

section = "Evaluation: human agreement"

human_columns = [
    "annotator_1",
    "annotator_2",
    "annotator_3",
]

human_pairs = [
    ("annotator_1", "annotator_2"),
    ("annotator_1", "annotator_3"),
    ("annotator_2", "annotator_3"),
]

human_kappas = []

for left, right in human_pairs:
    observed = cohen_kappa_score(
        human[left],
        human[right],
    )
    human_kappas.append(observed)

check_round(
    section,
    "Minimum pairwise human Cohen kappa",
    0.720,
    min(human_kappas),
    3,
    HUMAN_FILE,
)

check_round(
    section,
    "Maximum pairwise human Cohen kappa",
    0.816,
    max(human_kappas),
    3,
    HUMAN_FILE,
)

alpha = krippendorff.alpha(
    reliability_data=human[human_columns].to_numpy().T,
    level_of_measurement="nominal",
)

check_round(
    section,
    "Krippendorff alpha",
    0.772,
    alpha,
    3,
    HUMAN_FILE,
)


# ============================================================
# 4. LLM VS HUMAN AGREEMENT AND CLASSIFICATION METRICS
# ============================================================

section = "Evaluation: LLM vs human"

expected_kappas = {
    "hs_mistral_small_2506": 0.619,
    "hs_deepseek_chat": 0.604,
    "hs_gpt_5_mini": 0.533,
}

expected_metrics = {
    "hs_mistral_small_2506": (77.37, 87.70, 80.69),
    "hs_deepseek_chat": (76.40, 89.95, 79.71),
    "hs_gpt_5_mini": (73.48, 88.64, 75.55),
}

for model in LLM_COLUMNS:
    kappa = cohen_kappa_score(
        system["label"],
        system[model],
    )

    check_round(
        section,
        f"{model} vs human majority Cohen kappa",
        expected_kappas[model],
        kappa,
        3,
        SYSTEM_EVALUATION_FILE,
    )

    precision, recall, f1, _ = precision_recall_fscore_support(
        system["label"],
        system[model],
        average="macro",
        zero_division=0,
    )

    expected_precision, expected_recall, expected_f1 = expected_metrics[model]

    check_round(
        section,
        f"{model} macro precision (%)",
        expected_precision,
        precision * 100,
        2,
        SYSTEM_EVALUATION_FILE,
    )

    check_round(
        section,
        f"{model} macro recall (%)",
        expected_recall,
        recall * 100,
        2,
        SYSTEM_EVALUATION_FILE,
    )

    check_round(
        section,
        f"{model} macro F1 (%)",
        expected_f1,
        f1 * 100,
        2,
        SYSTEM_EVALUATION_FILE,
    )


# ============================================================
# 5. USER-LEVEL MEANS
# ============================================================

section = "Results: user-level means"

user_ratios = messages.groupby(
    [
        "subject_id",
        "diagnosis",
        "group_fine",
    ],
    as_index=False,
)[ALL_ANNOTATION_COLUMNS].mean()

binary_means = user_ratios.groupby("diagnosis")[ALL_ANNOTATION_COLUMNS].mean()

table_expected = {
    "hs_support_lexicon": (0.213, 0.256, 0.043),
    "hs_cardiffnlp_sentiment": (0.174, 0.126, -0.048),
    "hs_mistral_small_2506": (0.277, 0.188, -0.089),
    "hs_gpt_5_mini": (0.360, 0.269, -0.091),
    "hs_deepseek_chat": (0.319, 0.214, -0.105),
    "hs_llms_consensus": (0.311, 0.212, -0.099),
}

for method, (
    expected_control,
    expected_depression,
    expected_delta,
) in table_expected.items():

    observed_control = binary_means.loc["healthy", method]
    observed_depression = binary_means.loc["depression", method]
    observed_delta = observed_depression - observed_control

    check_round(
        section,
        f"{method} healthy/control mean",
        expected_control,
        observed_control,
        3,
        MESSAGE_FILE,
    )

    check_round(
        section,
        f"{method} depression mean",
        expected_depression,
        observed_depression,
        3,
        MESSAGE_FILE,
    )

    check_round(
        section,
        f"{method} delta",
        expected_delta,
        observed_delta,
        3,
        MESSAGE_FILE,
    )


# ============================================================
# 6. BASELINE VS HUMAN KAPPAS
# ============================================================

section = "Results: baseline agreement with human HS"

for method, expected in {
    "hs_cardiffnlp_sentiment": 0.079,
    "hs_support_lexicon": 0.031,
}.items():

    observed = cohen_kappa_score(
        system["label"],
        system[method],
    )

    check_round(
        section,
        f"{method} vs human majority Cohen kappa",
        expected,
        observed,
        3,
        SYSTEM_EVALUATION_FILE,
    )


# ============================================================
# 7. HS-SENTIMENT DIVERGENCE
# ============================================================

section = "Results: HS-sentiment divergence"

hs = messages["hs_llms_consensus"]
sentiment = messages["hs_cardiffnlp_sentiment"]

hs_not_positive = ((hs == 1) & (sentiment == 0)).sum() / (hs == 1).sum() * 100

positive_not_hs = ((sentiment == 1) & (hs == 0)).sum() / (sentiment == 1).sum() * 100

check_round(
    section,
    "HS messages not positive sentiment (%)",
    62.06,
    hs_not_positive,
    2,
    MESSAGE_FILE,
)

check_round(
    section,
    "Positive sentiment messages not HS (%)",
    32.30,
    positive_not_hs,
    2,
    MESSAGE_FILE,
)


# ============================================================
# 8. KRUSKAL-WALLIS TESTS
# ============================================================

section = "Results: Kruskal-Wallis"

for method in ALL_ANNOTATION_COLUMNS:
    groups = [
        group[method].to_numpy() for _, group in user_ratios.groupby("group_fine")
    ]

    statistic, p_value = kruskal(*groups)

    status = "VERIFIED" if p_value < 0.001 else "INCORRECT"

    add_check(
        section,
        f"{method}: p < 0.001",
        "<0.001",
        p_value,
        status,
        MESSAGE_FILE,
        f"H={statistic:.12f}",
    )


# ============================================================
# 10. PRIMARY BINARY EFFECT SIZES
# ============================================================

section = "Results: binary effect sizes"

primary_binary = effect_sizes[effect_sizes["analysis"] == "unrestricted_binary"].copy()

check_exact(
    section,
    "Number of unrestricted binary annotation schemes",
    4,
    len(primary_binary),
    EFFECT_SIZES_FILE,
)

check_close(
    section,
    "Minimum unrestricted binary rank-biserial",
    0.200,
    primary_binary["rank_biserial"].min(),
    EFFECT_SIZES_FILE,
    atol=0.0005,
)

check_close(
    section,
    "Maximum unrestricted binary rank-biserial",
    0.252,
    primary_binary["rank_biserial"].max(),
    EFFECT_SIZES_FILE,
    atol=0.0005,
)

all_binary_p_lt_001 = (primary_binary["p_value"] < 0.001).all()

check_exact(
    section,
    "All unrestricted binary p-values < 0.001",
    True,
    bool(all_binary_p_lt_001),
    EFFECT_SIZES_FILE,
)

all_binary_ci_exclude_zero = (
    ((primary_binary["ci_lower"] > 0) & (primary_binary["ci_upper"] > 0))
    | ((primary_binary["ci_lower"] < 0) & (primary_binary["ci_upper"] < 0))
).all()

check_exact(
    section,
    "All unrestricted binary 95% CIs exclude zero",
    True,
    bool(all_binary_ci_exclude_zero),
    EFFECT_SIZES_FILE,
)


# ============================================================
# 11. FINE-GRAINED EFFECT-SIZE RANGES
# ============================================================

section = "Results: fine-grained effect sizes"

fine_effects = effect_sizes[effect_sizes["analysis"] == "fine_grained"]

for comparison, expected_min, expected_max in [
    ("bsa", -0.218, -0.144),
    ("bsf", 0.337, 0.391),
]:
    subset = fine_effects[fine_effects["comparison_group"] == comparison]

    check_close(
        section,
        f"{comparison} minimum rank-biserial",
        expected_min,
        subset["rank_biserial"].min(),
        EFFECT_SIZES_FILE,
        atol=0.0005,
    )

    check_close(
        section,
        f"{comparison} maximum rank-biserial",
        expected_max,
        subset["rank_biserial"].max(),
        EFFECT_SIZES_FILE,
        atol=0.0005,
    )


# ============================================================
# 12. HOLM-CORRECTED CLAIMS
# ============================================================

section = "Results: Holm correction"

holm_expected = {
    ("hs_deepseek_chat", "bsa"): False,
    ("hs_deepseek_chat", "bsf"): True,
    ("hs_deepseek_chat", "bso"): False,
    ("hs_gpt_5_mini", "bsa"): True,
    ("hs_gpt_5_mini", "bsf"): True,
    ("hs_gpt_5_mini", "bso"): False,
    ("hs_mistral_small_2506", "bsa"): True,
    ("hs_mistral_small_2506", "bsf"): True,
    ("hs_mistral_small_2506", "bso"): True,
    ("hs_llms_consensus", "bsa"): False,
    ("hs_llms_consensus", "bsf"): True,
    ("hs_llms_consensus", "bso"): False,
}

for (method, comparison), expected in holm_expected.items():
    row = holm_primary[
        (holm_primary["method"] == method)
        & (holm_primary["comparison_group"] == comparison)
    ]

    check_exact(
        section,
        f"{method} control vs {comparison} Holm significance",
        expected,
        bool(row.iloc[0]["reject_holm_005"]),
        HOLM_PRIMARY_FILE,
    )


# ============================================================
# 13. ADJUSTED ANALYSIS
# ============================================================


section = "Results: adjusted analysis"

required_adjusted_columns = {
    "odds_ratio",
    "or_ci_lower",
    "or_ci_upper",
    "p_value",
}

missing_adjusted_columns = required_adjusted_columns - set(adjusted.columns)

check_exact(
    section,
    "Adjusted-analysis required columns present",
    True,
    len(missing_adjusted_columns) == 0,
    ADJUSTED_FILE,
    notes=("Required columns: odds_ratio, or_ci_lower, " "or_ci_upper, and p_value."),
)

if not missing_adjusted_columns:
    check_exact(
        section,
        "Number of adjusted annotation schemes",
        4,
        len(adjusted),
        ADJUSTED_FILE,
    )

    check_round(
        section,
        "Minimum adjusted OR",
        0.562,
        adjusted["odds_ratio"].min(),
        3,
        ADJUSTED_FILE,
    )

    check_round(
        section,
        "Maximum adjusted OR",
        0.627,
        adjusted["odds_ratio"].max(),
        3,
        ADJUSTED_FILE,
    )

    check_exact(
        section,
        "All adjusted p-values < 0.001",
        True,
        bool((adjusted["p_value"] < 0.001).all()),
        ADJUSTED_FILE,
    )

    all_adjusted_ci_exclude_one = (
        (adjusted["or_ci_lower"] > 1) | (adjusted["or_ci_upper"] < 1)
    ).all()

    check_exact(
        section,
        "All adjusted 95% CIs exclude 1",
        True,
        bool(all_adjusted_ci_exclude_one),
        ADJUSTED_FILE,
    )


# ============================================================
# 14. UNANIMOUS COVERAGE
# ============================================================

section = "Results: unanimous sensitivity analysis"

overall_coverage = unanimous_coverage[unanimous_coverage["group"] == "overall"].iloc[0]

check_exact(
    section,
    "Unanimous messages",
    10355,
    int(overall_coverage["unanimous_messages"]),
    UNANIMOUS_COVERAGE_FILE,
)

check_round(
    section,
    "Unanimous message coverage (%)",
    80.51,
    overall_coverage["message_coverage"] * 100,
    2,
    UNANIMOUS_COVERAGE_FILE,
)

check_exact(
    section,
    "Users retained in unanimous analysis",
    499,
    int(overall_coverage["retained_subjects"]),
    UNANIMOUS_COVERAGE_FILE,
)

coverage_expected = {
    "control": 76.85,
    "bsa": 77.81,
    "bsf": 84.18,
    "bso": 80.93,
}

for group, expected in coverage_expected.items():
    row = unanimous_coverage[unanimous_coverage["group"] == group].iloc[0]

    check_round(
        section,
        f"{group} unanimous coverage (%)",
        expected,
        row["message_coverage"] * 100,
        2,
        UNANIMOUS_COVERAGE_FILE,
    )


# ============================================================
# 15. UNANIMOUS COMPARISONS
# ============================================================

unanimous_expected = {
    "control_vs_all_depression": (
        -0.107,
        0.228,
        2.987047540407e-05,
    ),
    "control_vs_bsa": (
        0.074,
        -0.217,
        5.743547094832e-03,
    ),
    "control_vs_bsf": (
        -0.165,
        0.370,
        1.640920556995e-10,
    ),
    "control_vs_bso": (
        -0.147,
        0.347,
        3.691170552070e-02,
    ),
}

for comparison, (
    expected_delta,
    expected_r,
    expected_p,
) in unanimous_expected.items():

    row = unanimous_comparisons[unanimous_comparisons["comparison"] == comparison].iloc[
        0
    ]

    check_round(
        section,
        f"{comparison} mean difference",
        expected_delta,
        row["mean_difference"],
        3,
        UNANIMOUS_COMPARISONS_FILE,
    )

    check_round(
        section,
        f"{comparison} rank-biserial",
        expected_r,
        row["rank_biserial"],
        3,
        UNANIMOUS_COMPARISONS_FILE,
    )

    check_close(
        section,
        f"{comparison} raw p-value",
        expected_p,
        row["p_value"],
        UNANIMOUS_COMPARISONS_FILE,
        atol=1e-12,
    )


# ============================================================
# 16. UNANIMOUS HOLM CORRECTION
# ============================================================

section = "Appendix: unanimous Holm correction"

for comparison in [
    "control_vs_bsa",
    "control_vs_bsf",
    "control_vs_bso",
]:
    row = holm_unanimous[holm_unanimous["comparison"] == comparison]

    check_exact(
        section,
        f"{comparison} survives unanimous Holm correction",
        True,
        bool(row.iloc[0]["reject_holm_005"]),
        HOLM_UNANIMOUS_FILE,
    )


# ============================================================
# 17. MANUAL ERROR ANALYSIS
# ============================================================

section = "Manual Error Analysis"

error_counts = system["errors count"].value_counts().sort_index()

error_expected = {
    0: (272, 73.51),
    1: (46, 12.43),
    2: (30, 8.11),
    3: (22, 5.95),
}

for number_errors, (expected_count, expected_pct) in error_expected.items():
    observed_count = int(error_counts.loc[number_errors])
    observed_pct = observed_count / len(system) * 100

    check_exact(
        section,
        f"{number_errors} LLM errors count",
        expected_count,
        observed_count,
        SYSTEM_EVALUATION_FILE,
    )

    check_round(
        section,
        f"{number_errors} LLM errors percentage",
        expected_pct,
        observed_pct,
        2,
        SYSTEM_EVALUATION_FILE,
    )

error_rows = system[system["errors count"] >= 1]

qualitative_counts = error_rows["error type"].value_counts()

qualitative_expected = {
    2.0: (13, 13.27),
    3.0: (85, 86.73),
}

for error_type, (expected_count, expected_pct) in qualitative_expected.items():
    observed_count = int(qualitative_counts.loc[error_type])
    observed_pct = observed_count / len(error_rows) * 100

    check_exact(
        section,
        f"Qualitative error type {error_type} count",
        expected_count,
        observed_count,
        SYSTEM_EVALUATION_FILE,
    )

    check_round(
        section,
        f"Qualitative error type {error_type} percentage",
        expected_pct,
        observed_pct,
        2,
        SYSTEM_EVALUATION_FILE,
    )


# ============================================================
# OUTPUT
# ============================================================

audit = pd.DataFrame(audit_rows)

status_order = {
    "INCORRECT": 0,
    "NEEDS_VERIFICATION": 1,
    "NEEDS_SCHEMA_REVIEW": 2,
    "VERIFIED": 3,
}

audit["_status_order"] = audit["status"].map(status_order)

audit = audit.sort_values(["_status_order", "section", "claim"]).drop(
    columns="_status_order"
)

output = Path("results/manuscript_quantitative_audit.csv")
audit.to_csv(output, index=False)

print("=== MANUSCRIPT QUANTITATIVE AUDIT ===")
print(f"checks: {len(audit)}")

print("\n=== STATUS COUNTS ===")
print(audit["status"].value_counts().to_string())

print("\n=== NON-VERIFIED CLAIMS ===")

non_verified = audit[audit["status"] != "VERIFIED"]

if len(non_verified) == 0:
    print("None.")
else:
    print(
        non_verified[
            [
                "section",
                "claim",
                "manuscript_value",
                "observed_value",
                "status",
                "source",
                "notes",
            ]
        ].to_string(index=False)
    )

print("\n=== VERIFIED CLAIMS BY SECTION ===")
print(audit[audit["status"] == "VERIFIED"].groupby("section").size().to_string())

assert len(audit) > 0

print(f"\nSaved to: {output}")

print(
    "\nPASS: manuscript-wide quantitative audit completed. "
    "Review every non-VERIFIED row before modifying the manuscript."
)
