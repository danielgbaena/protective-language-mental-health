import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    precision_recall_fscore_support,
)

EVALUATION_FILE = Path("data/system_evaluation.csv")
MESSAGE_ANNOTATIONS_FILE = Path("results/message_level_annotations.csv")
SUBJECTS_FILE = Path("data/processed/subjects_data.json")

OUTPUT_DIR = Path("results/prompt_sensitivity")
PREDICTIONS_FILE = OUTPUT_DIR / "alternative_prompt_predictions.csv"
METRICS_FILE = OUTPUT_DIR / "prompt_sensitivity_metrics.csv"
STABILITY_FILE = OUTPUT_DIR / "prompt_sensitivity_stability.csv"

MODEL_CONFIGS = {
    "deepseek-chat": {
        "original_column": "hs_deepseek_chat",
        "api_key_env": "DEEPSEEK_API_KEY",
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-chat",
    },
    "gpt-5-mini": {
        "original_column": "hs_gpt_5_mini",
        "api_key_env": "OPENAI_API_KEY",
        "base_url": None,
        "model": "gpt-5-mini",
    },
    "mistral-small-2506": {
        "original_column": "hs_mistral_small_2506",
        "api_key_env": "MISTRAL_API_KEY",
        "base_url": "https://api.mistral.ai/v1",
        "model": "mistral-small-2506",
    },
}

ALTERNATIVE_PROMPT_PREFIX = """Classify the given text according to whether it expresses Hope Speech or Non Hope Speech.

A text is considered "Hope Speech" when it expresses encouragement, emotional support, reassurance, constructive coping, positive future orientation, or confidence that a difficult situation can improve or be overcome.

A text is considered "Non Hope Speech" when it does not express these forms of encouragement, support, reassurance, constructive coping, or positive future orientation. This includes neutral content, descriptions of distress without supportive or encouraging content, and hostile or harmful content.

Use only one of these two labels: "Hope Speech" or "Non Hope Speech".
Do not provide an explanation. Return only the label."""


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run the targeted prompt-sensitivity analysis on the 370-message "
            "human-annotated evaluation sample."
        )
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODEL_CONFIGS),
        default=list(MODEL_CONFIGS),
        help="Models to run. Default: all three models.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Maximum API attempts per message.",
    )
    parser.add_argument(
        "--retry-delay",
        type=float,
        default=5.0,
        help="Initial retry delay in seconds. Exponential backoff is used.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Optional delay in seconds after each successful API call.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Discard saved alternative-prompt predictions and start again.",
    )
    parser.add_argument(
        "--metrics-only",
        action="store_true",
        help="Do not query APIs; recompute result tables from saved predictions.",
    )
    return parser.parse_args()


def normalize_binary_series(series, column_name):
    values = pd.to_numeric(series, errors="raise")

    if not values.isin([0, 1]).all():
        invalid = sorted(values[~values.isin([0, 1])].unique().tolist())
        raise ValueError(
            f"Column {column_name!r} contains non-binary values: {invalid}"
        )

    return values.astype(int)


def load_evaluation_data():
    evaluation = pd.read_csv(EVALUATION_FILE)
    annotations = pd.read_csv(MESSAGE_ANNOTATIONS_FILE)

    required_evaluation_columns = {
        "text",
        "label",
        *(config["original_column"] for config in MODEL_CONFIGS.values()),
    }
    missing = required_evaluation_columns - set(evaluation.columns)

    if missing:
        raise ValueError(
            f"{EVALUATION_FILE} is missing required columns: {sorted(missing)}"
        )

    required_annotation_columns = {
        "subject_id",
        "message_index",
        "text",
        *(config["original_column"] for config in MODEL_CONFIGS.values()),
    }
    missing = required_annotation_columns - set(annotations.columns)

    if missing:
        raise ValueError(
            f"{MESSAGE_ANNOTATIONS_FILE} is missing required columns: "
            f"{sorted(missing)}"
        )

    if len(evaluation) != 370:
        raise ValueError(
            f"Expected exactly 370 evaluation messages, found {len(evaluation)}."
        )

    evaluation = evaluation.copy()
    annotations = annotations.copy()

    evaluation["evaluation_id"] = np.arange(len(evaluation), dtype=int)
    evaluation["label"] = normalize_binary_series(evaluation["label"], "label")

    match_columns = ["text"]

    for config in MODEL_CONFIGS.values():
        column = config["original_column"]
        evaluation[column] = normalize_binary_series(evaluation[column], column)
        annotations[column] = normalize_binary_series(annotations[column], column)
        match_columns.append(column)

    duplicate_evaluation_keys = evaluation.duplicated(subset=match_columns, keep=False)
    if duplicate_evaluation_keys.any():
        rows = evaluation.loc[
            duplicate_evaluation_keys, ["evaluation_id", *match_columns]
        ]
        raise ValueError(
            "The evaluation sample contains duplicate matching keys. "
            "Cannot safely reconstruct message identities.\n"
            f"{rows.to_string(index=False)}"
        )

    annotation_key_counts = (
        annotations.groupby(match_columns, dropna=False)
        .size()
        .rename("match_count")
        .reset_index()
    )

    evaluation_with_counts = evaluation.merge(
        annotation_key_counts,
        on=match_columns,
        how="left",
        validate="one_to_one",
    )

    unmatched = evaluation_with_counts["match_count"].isna()
    ambiguous = evaluation_with_counts["match_count"].fillna(0).ne(1)

    if unmatched.any() or ambiguous.any():
        problem_rows = evaluation_with_counts.loc[
            ambiguous,
            ["evaluation_id", *match_columns, "match_count"],
        ]
        raise ValueError(
            "Could not map every evaluation row uniquely to the original "
            "message-level annotations.\n"
            f"{problem_rows.to_string(index=False)}"
        )

    recovered = evaluation.merge(
        annotations[
            [
                "subject_id",
                "message_index",
                *match_columns,
            ]
        ],
        on=match_columns,
        how="left",
        validate="one_to_one",
    )

    if recovered[["subject_id", "message_index"]].isna().any().any():
        raise ValueError("Missing recovered subject/message identifiers.")

    recovered["message_index"] = recovered["message_index"].astype(int)

    if recovered.duplicated(["subject_id", "message_index"]).any():
        raise ValueError(
            "The recovered evaluation sample contains duplicate message identities."
        )

    recovered = recovered.sort_values("evaluation_id").reset_index(drop=True)

    print(f"Evaluation messages: {len(recovered)}")
    print("Unmatched mappings: 0")
    print("Ambiguous mappings: 0")

    return recovered


def load_subjects():
    with SUBJECTS_FILE.open(encoding="utf-8") as file:
        subjects = json.load(file)

    subject_lookup = {}

    for subject in subjects:
        if "subject_id" in subject:
            subject_id = str(subject["subject_id"])
        elif "file_name" in subject:
            subject_id = Path(subject["file_name"]).stem
        else:
            raise ValueError("A subject has neither 'subject_id' nor 'file_name'.")

        if subject_id in subject_lookup:
            raise ValueError(f"Duplicate subject_id found: {subject_id}")

        subject_lookup[subject_id] = subject

    return subject_lookup


def verify_recovered_messages(evaluation, subject_lookup):
    for row in evaluation.itertuples(index=False):
        subject_id = str(row.subject_id)

        if subject_id not in subject_lookup:
            raise ValueError(f"Unknown subject_id: {subject_id}")

        messages = subject_lookup[subject_id]["messages"]

        if not 0 <= row.message_index < len(messages):
            raise ValueError(
                f"Invalid message_index {row.message_index} for {subject_id}."
            )

        original_text = messages[row.message_index]

        if original_text != row.text:
            raise ValueError(
                "Recovered message text does not match subjects_data.json for "
                f"evaluation_id={row.evaluation_id}, subject_id={subject_id}, "
                f"message_index={row.message_index}."
            )


def get_previous_messages(subject, message_index):
    return subject["messages"][:message_index]


def build_alternative_prompt(text, previous_messages):
    prompt = ALTERNATIVE_PROMPT_PREFIX

    if previous_messages:
        formatted_context = ", ".join(f'"{message}"' for message in previous_messages)
        prompt += (
            "\nKeep in mind these previous messages written by the same "
            f"person during the same conversation: {formatted_context}."
        )

    prompt += f'\nThe text for classifying is: "{text}"'

    return prompt


def parse_prediction(raw_output):
    normalized = raw_output.strip().strip('"').strip("'").strip()

    if normalized == "Hope Speech":
        return 1

    if normalized == "Non Hope Speech":
        return 0

    raise ValueError(f"Unexpected model output: {raw_output!r}")


def create_client(model_name):
    config = MODEL_CONFIGS[model_name]
    api_key = os.getenv(config["api_key_env"])

    if not api_key:
        raise RuntimeError(
            f"Missing environment variable {config['api_key_env']} "
            f"required for {model_name}."
        )

    if config["base_url"] is None:
        return OpenAI(api_key=api_key)

    return OpenAI(
        api_key=api_key,
        base_url=config["base_url"],
    )


def query_model(client, model_name, prompt, max_retries, retry_delay):
    model_id = MODEL_CONFIGS[model_name]["model"]

    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
            )

            raw_output = response.choices[0].message.content
            prediction = parse_prediction(raw_output)

            return prediction, raw_output

        except Exception as error:
            if attempt == max_retries:
                raise RuntimeError(
                    f"{model_name} failed after {max_retries} attempts."
                ) from error

            delay = retry_delay * (2 ** (attempt - 1))

            print(
                f"\n{model_name}: attempt {attempt}/{max_retries} failed: " f"{error}"
            )
            print(f"Retrying in {delay:.1f} seconds...")

            time.sleep(delay)


def initialize_predictions(evaluation, overwrite):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    base_columns = [
        "evaluation_id",
        "subject_id",
        "message_index",
        "text",
        "label",
    ]

    for config in MODEL_CONFIGS.values():
        base_columns.append(config["original_column"])

    base = evaluation[base_columns].copy()

    if PREDICTIONS_FILE.exists() and not overwrite:
        saved = pd.read_csv(PREDICTIONS_FILE)

        if len(saved) != len(base):
            raise ValueError(
                f"{PREDICTIONS_FILE} has {len(saved)} rows, expected {len(base)}."
            )

        if "evaluation_id" not in saved.columns:
            raise ValueError(f"{PREDICTIONS_FILE} has no evaluation_id column.")

        saved = saved.sort_values("evaluation_id").reset_index(drop=True)

        if not saved["evaluation_id"].equals(base["evaluation_id"]):
            raise ValueError(
                "Saved predictions do not match the current evaluation sample."
            )

        for column in [
            "subject_id",
            "message_index",
            "text",
            "label",
        ]:
            if not saved[column].equals(base[column]):
                raise ValueError(
                    f"Saved predictions differ from current data in {column}."
                )

        return saved

    for model_name in MODEL_CONFIGS:
        base[f"alternative_{model_name}"] = pd.Series(
            [pd.NA] * len(base),
            dtype="Int64",
        )
        base[f"raw_alternative_{model_name}"] = pd.Series(
            [pd.NA] * len(base),
            dtype="string",
        )

    base.to_csv(PREDICTIONS_FILE, index=False)

    return base


def run_predictions(
    predictions,
    evaluation,
    subject_lookup,
    selected_models,
    max_retries,
    retry_delay,
    sleep_seconds,
):
    for model_name in selected_models:
        prediction_column = f"alternative_{model_name}"
        raw_column = f"raw_alternative_{model_name}"

        if prediction_column not in predictions.columns:
            predictions[prediction_column] = pd.Series(
                [pd.NA] * len(predictions),
                dtype="Int64",
            )

        if raw_column not in predictions.columns:
            predictions[raw_column] = pd.Series(
                [pd.NA] * len(predictions),
                dtype="string",
            )

        completed = predictions[prediction_column].notna().sum()
        total = len(predictions)

        print(f"\nRunning {model_name}")
        print(f"Already completed: {completed}/{total}")

        if completed == total:
            continue

        client = create_client(model_name)

        for index, row in predictions.iterrows():
            if pd.notna(row[prediction_column]):
                continue

            evaluation_row = evaluation.loc[
                evaluation["evaluation_id"].eq(row["evaluation_id"])
            ].iloc[0]

            subject = subject_lookup[str(evaluation_row["subject_id"])]
            previous_messages = get_previous_messages(
                subject,
                int(evaluation_row["message_index"]),
            )

            prompt = build_alternative_prompt(
                evaluation_row["text"],
                previous_messages,
            )

            prediction, raw_output = query_model(
                client=client,
                model_name=model_name,
                prompt=prompt,
                max_retries=max_retries,
                retry_delay=retry_delay,
            )

            predictions.at[index, prediction_column] = prediction
            predictions.at[index, raw_column] = raw_output

            predictions.to_csv(PREDICTIONS_FILE, index=False)

            done = predictions[prediction_column].notna().sum()

            print(
                f"\r{model_name}: {done}/{total}",
                end="",
                flush=True,
            )

            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

        print()

    return predictions


def compute_metrics(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    return {
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1,
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def compute_results(predictions):
    y_true = normalize_binary_series(predictions["label"], "label")

    metric_rows = []
    stability_rows = []

    for model_name, config in MODEL_CONFIGS.items():
        original_column = config["original_column"]
        alternative_column = f"alternative_{model_name}"

        original_predictions = normalize_binary_series(
            predictions[original_column],
            original_column,
        )

        original_metrics = compute_metrics(
            y_true,
            original_predictions,
        )

        metric_rows.append(
            {
                "model": model_name,
                "prompt": "original",
                **original_metrics,
            }
        )

        if (
            alternative_column not in predictions.columns
            or predictions[alternative_column].isna().any()
        ):
            continue

        alternative_predictions = normalize_binary_series(
            predictions[alternative_column],
            alternative_column,
        )

        alternative_metrics = compute_metrics(
            y_true,
            alternative_predictions,
        )

        metric_rows.append(
            {
                "model": model_name,
                "prompt": "domain_neutral",
                **alternative_metrics,
            }
        )

        stability_rows.append(
            {
                "model": model_name,
                "agreement_rate": accuracy_score(
                    original_predictions,
                    alternative_predictions,
                ),
                "cohen_kappa_original_vs_alternative": cohen_kappa_score(
                    original_predictions,
                    alternative_predictions,
                ),
                "changed_predictions": int(
                    (original_predictions != alternative_predictions).sum()
                ),
                "total_messages": len(predictions),
            }
        )

    metrics = pd.DataFrame(metric_rows)
    stability = pd.DataFrame(stability_rows)

    metrics.to_csv(METRICS_FILE, index=False)
    stability.to_csv(STABILITY_FILE, index=False)

    return metrics, stability


def print_results(metrics, stability):
    print("\nPrompt-sensitivity metrics")
    print(
        metrics.to_string(
            index=False,
            formatters={
                "macro_precision": "{:.4f}".format,
                "macro_recall": "{:.4f}".format,
                "macro_f1": "{:.4f}".format,
                "cohen_kappa": "{:.4f}".format,
                "accuracy": "{:.4f}".format,
            },
        )
    )

    if not stability.empty:
        print("\nPrediction stability")
        print(
            stability.to_string(
                index=False,
                formatters={
                    "agreement_rate": "{:.4f}".format,
                    "cohen_kappa_original_vs_alternative": "{:.4f}".format,
                },
            )
        )

    print(f"\nPredictions: {PREDICTIONS_FILE}")
    print(f"Metrics: {METRICS_FILE}")
    print(f"Stability: {STABILITY_FILE}")


def main():
    args = parse_args()

    load_dotenv()

    evaluation = load_evaluation_data()

    if args.metrics_only:
        if not PREDICTIONS_FILE.exists():
            raise FileNotFoundError(
                f"{PREDICTIONS_FILE} does not exist. "
                "Run the prompt-sensitivity analysis first or restore the "
                "committed predictions file."
            )

        predictions = pd.read_csv(PREDICTIONS_FILE)

        metrics, stability = compute_results(predictions)
        print_results(metrics, stability)
        return

    subject_lookup = load_subjects()
    verify_recovered_messages(evaluation, subject_lookup)

    predictions = initialize_predictions(
        evaluation=evaluation,
        overwrite=args.overwrite,
    )

    predictions = run_predictions(
        predictions=predictions,
        evaluation=evaluation,
        subject_lookup=subject_lookup,
        selected_models=args.models,
        max_retries=args.max_retries,
        retry_delay=args.retry_delay,
        sleep_seconds=args.sleep,
    )

    metrics, stability = compute_results(predictions)
    print_results(metrics, stability)


if __name__ == "__main__":
    main()
