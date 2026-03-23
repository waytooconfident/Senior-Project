import argparse
import os
from typing import Any, Iterable, Optional

import jieba
import numpy as np
from dotenv import load_dotenv
from nltk.corpus import stopwords
from openai import OpenAI
from opencc import OpenCC

from json_utils import load_json_if_exists, save_json

load_dotenv()
DATA_DIR_DEFAULT = os.getenv("DATA_DIR", "./data")
TRAIN_FILENAME_DEFAULT = "train_data.json"
EMBEDDING_FILENAME_DEFAULT = "embedding_data.json"
MAX_CASES_DEFAULT = 100

PUNCTUATION = {
    "。", ",", "，", ":", "(", ")", "【", "】", "「", "」", "、", "）", "（", "；", "！", "：",
    "…", "？", ".", "?", ";", "!", "~", "`", "+", "-", "<", ">", "/", "[", "]", "{", "}", "'", '"'
}


def load_stopwords_tw() -> set[str]:
    cc = OpenCC("s2tw") # Convert Simplified Chinese to Traditional Chinese for stopword matching
    try:
        return {cc.convert(word) for word in stopwords.words("chinese")}
    except LookupError:
        # If NLTK stopwords corpus is missing, continue without stopword filtering.
        return set()


STOPWORDS_TW = load_stopwords_tw()


def normalize_text(value: object) -> str:
    return str(value or "").strip()


def ensure_list(value: object) -> list[object]:
    if isinstance(value, list):
        return value
    if value is None:
        return []
    return [value]


def get_clean_words(text: object) -> list[str]:
    """Tokenize text and remove punctuation/stopwords."""
    normalized = normalize_text(text)
    cleaned_tokens: list[str] = []

    for token in jieba.cut(normalized):
        if token in PUNCTUATION:
            continue
        if token in STOPWORDS_TW:
            continue
        cleaned_tokens.append(token)

    return cleaned_tokens


def get_embedding(text: str, client: OpenAI) -> list[float]:
    response = client.embeddings.create(input=text, model="text-embedding-3-small")
    return response.data[0].embedding


def get_mean_embedding(texts: Iterable[object], client: OpenAI) -> list[float]:
    vectors: list[list[float]] = []
    for value in texts:
        text = normalize_text(value)
        if not text:
            continue
        vectors.append(get_embedding(text, client))

    if not vectors:
        return []

    return np.mean(vectors, axis=0).tolist()


def build_case_embedding(payload: dict[str, Any], client: OpenAI) -> dict[str, Any]:
    cleaned_law_text = " ".join(get_clean_words(payload.get("所犯法條", "")))
    cleaned_evidence_text = " ".join(get_clean_words(payload.get("證據", "")))
    cleaned_fact_text = " ".join(get_clean_words(payload.get("犯罪事實摘要", "")))

    fraud_types = ensure_list(payload.get("詐騙類型", []))
    ways = ensure_list(payload.get("受害管道", []))

    result: dict[str, Any] = {}
    result["檔案名稱"] = payload.get("檔案名稱", "")
    result["大標題"] = payload.get("大標題", "")
    result["所犯法條向量"] = get_embedding(cleaned_law_text, client) if cleaned_law_text else []
    result["證據向量"] = get_embedding(cleaned_evidence_text, client) if cleaned_evidence_text else []
    result["犯罪事實向量"] = get_embedding(cleaned_fact_text, client) if cleaned_fact_text else []
    result["詐騙類型向量"] = get_mean_embedding(fraud_types, client)
    result["受害管道向量"] = get_mean_embedding(ways, client)
    return result


def run_embedding(
    data_dir: str,
    train_filename: str,
    embedding_filename: str,
    api_key: Optional[str],
    max_cases: int = 100,
) -> tuple[int, int]:
    if not api_key:
        raise ValueError("Missing API key. Set API_KEY in your environment or .env file.")

    train_data_path = os.path.join(data_dir, train_filename)
    embedding_data_path = os.path.join(data_dir, embedding_filename)

    train_data = load_json_if_exists(train_data_path, {})
    embedding_data = load_json_if_exists(embedding_data_path, {})

    if not isinstance(train_data, dict):
        raise ValueError(f"Expected dict in {train_data_path}, got {type(train_data).__name__}")
    if not isinstance(embedding_data, dict):
        raise ValueError(f"Expected dict in {embedding_data_path}, got {type(embedding_data).__name__}")

    client = OpenAI(api_key=api_key)

    processed = 0
    skipped_existing = 0
    for case_key, payload in train_data.items():
        if case_key in embedding_data: # Skip cases that already have embeddings
            skipped_existing += 1
            continue
        if processed >= max_cases:
            break
        if not isinstance(payload, dict):
            continue

        embedding_data[case_key] = build_case_embedding(payload, client)
        processed += 1
        print(f"Embedded: {processed} ({case_key})")

    save_json(embedding_data_path, embedding_data)
    print(f"Skipped existing cases: {skipped_existing}")
    return processed, len(embedding_data)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build embeddings from cleaned train_data.json")
    parser.add_argument("--data-dir", default=DATA_DIR_DEFAULT, help="Base data directory")
    parser.add_argument("--train-filename", default=TRAIN_FILENAME_DEFAULT, help="Training JSON filename")
    parser.add_argument("--embedding-filename", default=EMBEDDING_FILENAME_DEFAULT, help="Embedding JSON filename")
    parser.add_argument("--max-cases", type=int, default=MAX_CASES_DEFAULT, help="Max new cases to embed per run")
    parser.add_argument("--api-key", default=os.getenv("API_KEY"), help="OpenAI API key")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed, total = run_embedding(
        data_dir=args.data_dir,
        train_filename=args.train_filename,
        embedding_filename=args.embedding_filename,
        max_cases=args.max_cases,
        api_key=args.api_key,
    )
    print(f"Newly embedded cases: {processed}")
    print(f"Total embedded cases: {total}")


if __name__ == "__main__":
    main()


