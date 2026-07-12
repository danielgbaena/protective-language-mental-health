import argparse, json, os, requests, time

from dotenv import load_dotenv
from openai import OpenAI
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(ENV_FILE)

INPUT_FILE = Path("data/processed/subjects_data.json")
OUTPUT_DIR = Path("results/llm_annotations")

MODEL_NAMES = [
    "deepseek-chat",
    "gpt-5-mini",
    "mistral-small-2506",
]

PROMPT_PREFIX = (
    "Describe the sentiment of the given text using one of these two attributes: "
    '"Hope Speech" or "Non Hope Speech", knowing that a text is considered as '
    '"Hope Speech" if the text: '
    "(1) explicitly supports the social integration of minorities or "
    "(2) is a positive inspiration for a vulnerable community or "
    "(3) explicitly encourages people who might find themselves in a situation or "
    "(4) unconditionally promotes tolerance; and, on the other hand, the text is "
    'considered as "Non Hope Speech" if the text: '
    "(1) does not express any positive sentiment or "
    "(2) explicitly seeks violence or "
    "(3) uses insults. "
    "Do not give an explanation, give only an answer as either: "
    '"Hope Speech" or "Non Hope Speech"'
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Annotate MentalRiskES messages with one LLM."
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=MODEL_NAMES,
        help="LLM used for annotation.",
    )
    return parser.parse_args()


def build_prompt(context, message):
    if not context:
        return PROMPT_PREFIX + f'. The text for classifying is: "{message}"'

    previous_messages = ", ".join(f'"{text}"' for text in context)

    return (
        PROMPT_PREFIX
        + ", and keep in mind these previous messages written by the same person "
        "during the same conversation: "
        + previous_messages
        + f'. The text for classifying is: "{message}"'
    )


def get_api_key(model_name):
    if model_name == "deepseek-chat":
        variable_name = "DEEPSEEK_API_KEY"
    elif model_name == "gpt-5-mini":
        variable_name = "OPENAI_API_KEY"
    elif model_name == "mistral-small-2506":
        variable_name = "MISTRAL_API_KEY"
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    api_key = os.getenv(variable_name)

    if not api_key:
        raise RuntimeError(f"Missing API key. Add {variable_name} to the .env file.")

    return api_key


def call_deepseek(prompt, api_key):
    client = OpenAI(
        api_key=api_key,
        base_url="https://api.deepseek.com",
        timeout=60.0,
    )

    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "user", "content": prompt},
        ],
        stream=False,
    )

    return response.choices[0].message.content


def call_openai(prompt, api_key):
    client = OpenAI(
        api_key=api_key,
        timeout=60.0,
    )

    response = client.chat.completions.create(
        model="gpt-5-mini",
        messages=[
            {"role": "user", "content": prompt},
        ],
        store=False,
    )

    return response.choices[0].message.content


def call_mistral(prompt, api_key):
    url = "https://api.mistral.ai/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": "mistral-small-2506",
        "messages": [
            {"role": "user", "content": prompt},
        ],
    }

    response = requests.post(
        url,
        headers=headers,
        json=payload,
        timeout=60,
    )

    response.raise_for_status()

    return response.json()["choices"][0]["message"]["content"]


def call_model(model_name, prompt, api_key):
    if model_name == "deepseek-chat":
        return call_deepseek(prompt, api_key)

    if model_name == "gpt-5-mini":
        return call_openai(prompt, api_key)

    if model_name == "mistral-small-2506":
        return call_mistral(prompt, api_key)

    raise ValueError(f"Unsupported model: {model_name}")


def call_model_with_retries(model_name, prompt, api_key, max_attempts=3):
    for attempt in range(1, max_attempts + 1):
        try:
            return call_model(model_name, prompt, api_key)
        except Exception as error:
            if attempt == max_attempts:
                raise

            wait_seconds = 2**attempt

            print(
                f"\nRequest failed ({error}). "
                f"Retrying in {wait_seconds} seconds "
                f"[{attempt}/{max_attempts}]..."
            )
            time.sleep(wait_seconds)


def parse_prediction(response):
    prediction = response.strip()

    if prediction == "Hope Speech":
        return 1

    if prediction == "Non Hope Speech":
        return 0

    raise ValueError(f"Unexpected model response: {response!r}")


def load_existing_results(output_file):
    if not output_file.exists():
        return []

    with output_file.open(encoding="utf-8") as file:
        return json.load(file)


def save_results(output_file, results):
    temporary_file = output_file.with_suffix(".tmp")

    with temporary_file.open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    temporary_file.replace(output_file)


def find_result(results, subject_id):
    for result in results:
        if result["subject_id"] == subject_id:
            return result

    return None


def main():
    args = parse_args()

    api_key = get_api_key(args.model)

    print(f"Selected model: {args.model}")
    print(f"Input file: {INPUT_FILE}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("API key found.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with INPUT_FILE.open(encoding="utf-8") as file:
        subjects = json.load(file)

    output_file = OUTPUT_DIR / f"{args.model}.json"
    results = load_existing_results(output_file)
    processed_subjects = {
        result["subject_id"] for result in results if result.get("completed", False)
    }

    print(f"Already processed subjects: {len(processed_subjects)}")

    print(f"Loaded subjects: {len(subjects)}")
    print(f"Output file: {output_file}")

    remaining_subjects = [
        subject
        for subject in subjects
        if subject["subject_id"] not in processed_subjects
    ]

    print(f"Remaining subjects: {len(remaining_subjects)}")

    remaining_messages = 0

    for subject in remaining_subjects:
        result = find_result(results, subject["subject_id"])
        already_annotated = len(result["messages"]) if result is not None else 0
        remaining_messages += len(subject["messages"]) - already_annotated

    print(f"Remaining messages: {remaining_messages}")

    if not remaining_subjects:
        print("Annotation already complete.")
        return

    confirmation = input("Start annotation? [y/N]: ").strip().lower()

    if confirmation != "y":
        print("Annotation cancelled.")
        return

    for subject in tqdm(
        remaining_subjects,
        desc="Subjects",
        unit="subject",
    ):
        result = find_result(results, subject["subject_id"])

        if result is None:
            result = {
                "bsa": subject["bsa"],
                "bsf": subject["bsf"],
                "bso": subject["bso"],
                "diagnosis": subject["diagnosis"],
                "subject_id": subject["subject_id"],
                "hs_count": 0,
                "messages": [],
                "completed": False,
            }
            results.append(result)

        annotated_messages = result["messages"]
        context = [message["text"] for message in annotated_messages]
        start_index = len(annotated_messages)

        for message in tqdm(
            subject["messages"][start_index:],
            desc=f"Annotating {subject['subject_id']}",
            unit="message",
            leave=False,
        ):
            prompt = build_prompt(context, message)
            response = call_model_with_retries(args.model, prompt, api_key)
            prediction = parse_prediction(response)

            annotated_messages.append(
                {
                    "text": message,
                    "hs": prediction,
                }
            )

            context.append(message)

            result["hs_count"] = sum(
                annotated_message["hs"] for annotated_message in annotated_messages
            )

            save_results(output_file, results)

        result["hs_count"] = sum(message["hs"] for message in annotated_messages)
        result["completed"] = True

        save_results(output_file, results)


if __name__ == "__main__":
    main()
