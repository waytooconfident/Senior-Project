"""Preprocess fraud-case JSON data into training records.

This module supports optional LLM enrichment and can process one or more
dataset directories organized by year.
"""

import argparse
import json
import os
import time
from typing import Any, Optional

from dotenv import load_dotenv
from openai import OpenAI

from json_utils import load_json_if_exists, save_json


load_dotenv()
API_KEY = os.getenv("API_KEY")
DEFAULT_YEARS = ["107", "108", "109", "110", "111"]
DEFAULT_DATASET_DIRNAME = "士林地方檢察署"
DEFAULT_DATASET_DIRNAMES = [DEFAULT_DATASET_DIRNAME]
DEFAULT_TRAIN_FILENAME = "train_data.json"
DEFAULT_RECORD_FILENAME = "record.json"
TRASH_TYPE = {"None", "詐欺", "詐欺罪", "某某詐騙", "酒駕", "毒品相關犯罪"}
TRASH_WAY = set()
MAX_API_RETRIES = 3
API_RETRY_DELAY_SECONDS = 1


def get_response(client: OpenAI, text: str, prompt: str, model: str = "gpt-4o") -> str:
    """Call OpenAI chat completions with retry for transient failures."""
    last_error: Optional[Exception] = None
    for attempt in range(1, MAX_API_RETRIES + 1):
        try:
            completion = client.chat.completions.create(
                model=model,
                temperature=0.5,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": text},
                ],
            )
            if not completion.choices:
                return ""
            content = completion.choices[0].message.content
            return content or ""
        except Exception as exc:
            last_error = exc
            if attempt < MAX_API_RETRIES:
                print(f"OpenAI request failed (attempt {attempt}/{MAX_API_RETRIES}), retrying...")
                time.sleep(API_RETRY_DELAY_SECONDS)

    raise RuntimeError("OpenAI request failed after retries") from last_error


def build_prompts(classification: list[str], way: list[str]) -> tuple[str, str, str]:
    """Build system prompts for fraud type, fraud channel, and summary tasks."""
    system_prompt_type = (
        "You are a helpful assistant for classifying fraud jurisprudence. "
        f"Give what channels of fraud jurisprudence is the following crime_content related to: {classification}. "
        "If none, determine its fraud types only(e.g. 某某詐騙、某某詐騙、某某詐騙...). "
        "Don't response any other sentences. Answer the question and the type of fraud jurisprudence using Traditional Chinese."
    )
    system_prompt_way = (
        "你是一位專業的法律助手，擅長分析詐騙案件。根據以下提供的案例資料，請從中找出該詐騙案中詐騙者是透過何種管道對受害者進行詐騙的。"
        f"請特別考慮以下常見的管道類型，並說明為何該管道會讓受害者上當：{way}\n"
        "我需要使用你的回覆作為我訓練模型的一個feature，以下列範例格式輸出 電話、電子郵件、通訊軟體，"
        "若無特別管道，則輸出 無 ，不用提供解釋。"
    )
    system_prompt_summary = (
        "你是一名好用的法律助手，請根據我給你的犯罪事實或者證據，給出150字內的摘要，"
        "在提供證據的摘要時，不必提及法規，僅需就證據做出摘要，避免使用不必要的冗言贅字"
    )
    return system_prompt_type, system_prompt_way, system_prompt_summary


def parse_multi_value(text: str) -> list[str]:
    """Parse delimiter-separated LLM output like 'A、B、C' into a clean list."""
    return [item.strip() for item in text.replace("\n", " ").split("、") if item.strip()]


def parse_csv_list(value: Optional[str], fallback: list[str]) -> list[str]:
    """Parse a comma-separated env string into a list, with fallback."""
    if not value:
        return fallback
    items = [item.strip() for item in value.split(",") if item.strip()]
    return items or fallback


def normalize_evidence(evidence: Any) -> str:
    """Normalize evidence field into one newline-free string."""
    if evidence is None:
        return ""

    if isinstance(evidence, list):
        if len(evidence) == 0:
            return ""
        if len(evidence) == 1:
            result = evidence[0]
        else:
            result = " ".join(evidence[1:-1])
        return str(result).replace("\n", " ")

    return str(evidence).replace("\n", " ")


def extract_case_payload(data: dict[str, Any], filename: str) -> Optional[tuple[Any, str, str, dict[str, Any]]]:
    """Validate and extract the minimum fields needed for one case."""
    required_keys = ("犯罪事實", "證據與法條", "所犯法條", "大標題", "起訴書編號")
    if not all(key in data for key in required_keys):
        return None

    case_ids = data["起訴書編號"]
    if not isinstance(case_ids, list) or not case_ids:
        return None

    law_index = str(data["所犯法條"]).find("中華民國刑法")
    if law_index == -1:
        return None

    if isinstance(data["犯罪事實"], list):
        crime_content = data["犯罪事實"][0]
    else:
        crime_content = data["犯罪事實"]
    crime_content = str(crime_content)

    if "末尾附表" in data:
        crime_content = f"{crime_content}末尾附表: {data['末尾附表']}"

    fact_content = normalize_evidence(data["證據與法條"])
    if not fact_content:
        return None

    tmp_dic = {
        "檔案名稱": filename,
        "大標題": data["大標題"],
        "所犯法條": str(data["所犯法條"])[law_index:],
    }

    return case_ids[0], crime_content, fact_content, tmp_dic


def process_case(
    case_data: tuple[Any, str, str, dict[str, Any]],
    client: Optional[OpenAI],
    skip_llm: bool,
    classification: list[str],
    way: list[str],
) -> tuple[Any, dict[str, Any], str, str, list[str], list[str], bool]:
    """Process one case and optionally enrich fields via LLM."""
    case_id, crime_content, fact_content, tmp_dic = case_data

    if skip_llm:
        response_fact = fact_content
        response_type: list[str] = []
        response_way: list[str] = []
        response_summary = crime_content[:150]
        return case_id, tmp_dic, response_fact, response_summary, response_type, response_way, False

    if client is None:
        raise ValueError("OpenAI client is required when skip_llm is False")

    system_prompt_type, system_prompt_way, system_prompt_summary = build_prompts(classification, way)

    response_fact = get_response(client, fact_content, system_prompt_summary).replace("\n", " ")
    response_type_raw = get_response(client, crime_content, system_prompt_type)
    response_way_raw = get_response(client, crime_content, system_prompt_way)
    response_summary = get_response(client, crime_content, system_prompt_summary)

    response_type = [value for value in parse_multi_value(response_type_raw) if value not in TRASH_TYPE]
    response_way = [value for value in parse_multi_value(response_way_raw) if value not in TRASH_WAY]

    new_type_added = False
    for value in response_type:
        if value not in classification:
            classification.append(value)
            new_type_added = True
            print(f"A new type {value} has been added to classification")

    new_way_added = False
    for value in response_way:
        if value not in way:
            way.append(value)
            new_way_added = True
            print(f"A new way {value} has been added to way")

    return (
        case_id,
        tmp_dic,
        response_fact,
        response_summary,
        response_type,
        response_way,
        new_type_added or new_way_added,
    )


def run_preprocess(
    data_dir: str,
    years: list[str],
    max_files_per_year: int = 5000,
    save_every: int = 50,
    skip_llm: bool = False,
    dataset_dirnames: Optional[list[str]] = None,
    train_filename: str = DEFAULT_TRAIN_FILENAME,
    record_filename: str = DEFAULT_RECORD_FILENAME,
) -> None:
    """Run preprocessing across dataset directories and years."""
    train_data_path = os.path.join(data_dir, train_filename)
    record_path = os.path.join(data_dir, record_filename)

    if dataset_dirnames is None:
        dataset_dirnames = DEFAULT_DATASET_DIRNAMES

    os.makedirs(data_dir, exist_ok=True)
    train_data = load_json_if_exists(train_data_path, {})
    record = load_json_if_exists(record_path, {"classification": [], "way": []})
    classification = record.get("classification") or []
    way = record.get("way") or []

    if not skip_llm and not API_KEY:
        raise ValueError("API_KEY is missing. Set API_KEY in .env or run with --skip-llm")
    client = OpenAI(api_key=API_KEY) if not skip_llm else None

    for dataset_dirname in dataset_dirnames:
        data_path = os.path.join(data_dir, dataset_dirname)
        if not os.path.isdir(data_path):
            print(f"Skip missing dataset folder: {data_path}")
            continue

        for year in years:
            folder_path = os.path.join(data_path, year)
            if not os.path.isdir(folder_path):
                print(f"Skip missing folder: {folder_path}")
                continue

            processed_count = 0
            for filename in os.listdir(folder_path):
                if processed_count >= max_files_per_year:
                    break
                if not filename.endswith(".json"):
                    continue

                judge_json = os.path.join(folder_path, filename)
                try:
                    with open(judge_json, "r", encoding="utf-8") as judge_f:
                        data = json.load(judge_f)

                    if not data.get("起訴書編號") or data["起訴書編號"][0] in train_data:
                        continue

                    case_payload = extract_case_payload(data, filename)
                    if case_payload is None:
                        continue

                    (
                        case_id,
                        tmp_dic,
                        response_fact,
                        response_summary,
                        response_type,
                        response_way,
                        record_changed,
                    ) = process_case(case_payload, client, skip_llm, classification, way)

                    tmp_dic["證據"] = response_fact
                    tmp_dic["犯罪事實摘要"] = response_summary
                    tmp_dic["詐騙類型"] = response_type
                    tmp_dic["受害管道"] = response_way
                    train_data[case_id] = tmp_dic

                    processed_count += 1
                    print(f"[{dataset_dirname}/{year}] {processed_count}: {filename}")

                    if record_changed:
                        save_json(record_path, {"classification": classification, "way": way})

                    if processed_count % save_every == 0:
                        print("###################################################################")
                        print(
                            f"Has finished {processed_count} files in {dataset_dirname}/{year}, saving train_data.json..."
                        )
                        save_json(train_data_path, train_data)
                        print("###################################################################")

                except json.JSONDecodeError as exc:
                    print(f"Skip invalid JSON file {judge_json}: {exc}")
                    continue
                except OSError as exc:
                    print(f"I/O error while processing {judge_json}: {exc}")
                    continue
                except (ValueError, RuntimeError, KeyError) as exc:
                    print(f"Processing error in {judge_json}: {exc}")
                    continue
                except Exception as exc:
                    print(f"Unexpected error in {judge_json}: {exc}")
                    continue

            save_json(train_data_path, train_data)

    save_json(record_path, {"classification": classification, "way": way})
    save_json(train_data_path, train_data)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for preprocessing."""
    parser = argparse.ArgumentParser(description="Preprocess fraud cases and optionally enrich labels using GPT.")
    parser.add_argument("--data-dir", default=os.getenv("DATA_DIR", "./data"), help="Base data directory")
    parser.add_argument(
        "--dataset-dirname",
        nargs="+",
        default=parse_csv_list(os.getenv("PREPROCESS_DATASET_DIRNAMES"), DEFAULT_DATASET_DIRNAMES),
        help="One or more subfolders under data-dir that contain yearly raw JSON folders",
    )
    parser.add_argument(
        "--train-filename",
        default=DEFAULT_TRAIN_FILENAME,
        help="Output JSON filename for processed training data",
    )
    parser.add_argument(
        "--record-filename",
        default=DEFAULT_RECORD_FILENAME,
        help="JSON filename for classification/way dictionaries",
    )
    parser.add_argument("--years", nargs="*", default=DEFAULT_YEARS, help="Years to process, e.g. 107 108")
    parser.add_argument("--max-files-per-year", type=int, default=5000, help="Maximum JSON files per year")
    parser.add_argument("--save-every", type=int, default=50, help="Save frequency")
    parser.add_argument("--skip-llm", action="store_true", help="Skip GPT calls to avoid API cost")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_preprocess(
        data_dir=args.data_dir,
        years=args.years,
        max_files_per_year=args.max_files_per_year,
        save_every=args.save_every,
        skip_llm=args.skip_llm,
        dataset_dirnames=args.dataset_dirname,
        train_filename=args.train_filename,
        record_filename=args.record_filename,
    )


if __name__ == "__main__":
    main()
