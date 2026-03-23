import argparse
import os
from typing import Any

import hdbscan
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity

from json_utils import load_json_if_exists

load_dotenv()

DATA_DIR_DEFAULT = os.getenv("DATA_DIR", "./data")
EMBEDDING_FILENAME_DEFAULT = "embedding_data.json"
MAX_CASES_DEFAULT = 100
MIN_CLUSTER_SIZE_DEFAULT = 2
SIM_MIN_DEFAULT = 0.5
SIM_MAX_DEFAULT = 0.95


def is_valid_vector(value: object) -> bool:
    if not isinstance(value, list) or not value:
        return False
    return all(isinstance(item, (int, float)) for item in value)


def collect_cases(embedding_data: dict[str, Any], max_cases: int) -> list[dict[str, Any]]:
    """Collect cases with required vectors for clustering/comparison."""
    cases: list[dict[str, Any]] = []

    for case_key, payload in embedding_data.items():
        if len(cases) >= max_cases:
            break
        if not isinstance(payload, dict):
            continue

        law_vector = payload.get("所犯法條向量")
        evidence_vector = payload.get("證據向量")
        fact_vector = payload.get("犯罪事實向量")

        if not is_valid_vector(law_vector):
            continue
        if not is_valid_vector(evidence_vector):
            continue
        if not is_valid_vector(fact_vector):
            continue

        case_entry = {
            "case_key": case_key,
            "file_name": payload.get("檔案名稱", ""),
            "law_vector": law_vector,
            "evidence_vector": evidence_vector,
            "fact_vector": fact_vector,
            "law_label": -1,
            "evidence_label": -1,
            "fact_label": -1,
        }
        cases.append(case_entry)

    return cases


def fit_hdbscan_labels(features: list[list[float]], min_cluster_size: int) -> list[int]:
    """Run HDBSCAN and return labels; fall back to -1 when samples are insufficient."""
    if len(features) < max(2, min_cluster_size):
        return [-1] * len(features)

    cluster = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size)
    clustering = cluster.fit(features)
    return list(clustering.labels_)


def report_similarity(
    cases: list[dict[str, Any]],
    vector_key: str,
    label_key: str,
    min_similarity: float,
    max_similarity: float,
    title: str,
) -> None:
    print(f"################################## {title} ##################################")

    if len(cases) < 2:
        print("Not enough cases to compare.")
        print(f"############################### End of {title} ###############################")
        return

    features = [case[vector_key] for case in cases]
    similarity_matrix = cosine_similarity(features)

    for i in range(len(cases)):
        for j in range(i + 1, len(cases)):
            score = similarity_matrix[i][j]
            if min_similarity <= score < max_similarity:
                same_label = cases[i][label_key] == cases[j][label_key]
                print(cases[i]["file_name"], cases[j]["file_name"], score, f"same label:{same_label}")

    print(f"############################### End of {title} ###############################")


def run_compare(
    data_dir: str,
    embedding_filename: str,
    max_cases: int,
    min_cluster_size: int,
    min_similarity: float,
    max_similarity: float,
) -> int:
    embedding_data_path = os.path.join(data_dir, embedding_filename)
    embedding_data = load_json_if_exists(embedding_data_path, {})

    if not isinstance(embedding_data, dict):
        raise ValueError(f"Expected dict in {embedding_data_path}, got {type(embedding_data).__name__}")

    cases = collect_cases(embedding_data, max_cases)
    if not cases:
        print("No valid cases found for comparison.")
        return 0

    law_labels = fit_hdbscan_labels([case["law_vector"] for case in cases], min_cluster_size)
    evidence_labels = fit_hdbscan_labels([case["evidence_vector"] for case in cases], min_cluster_size)
    fact_labels = fit_hdbscan_labels([case["fact_vector"] for case in cases], min_cluster_size)

    for index, case in enumerate(cases):
        case["law_label"] = law_labels[index]
        case["evidence_label"] = evidence_labels[index]
        case["fact_label"] = fact_labels[index]

    cases_for_evidence = sorted(cases, key=lambda item: item["evidence_label"])
    cases_for_fact = sorted(cases, key=lambda item: item["fact_label"])

    report_similarity(
        cases=cases_for_evidence,
        vector_key="evidence_vector",
        label_key="evidence_label",
        min_similarity=min_similarity,
        max_similarity=max_similarity,
        title="Testing for evidence vector",
    )
    print()
    report_similarity(
        cases=cases_for_fact,
        vector_key="fact_vector",
        label_key="fact_label",
        min_similarity=min_similarity,
        max_similarity=max_similarity,
        title="Testing for fact vector",
    )

    return len(cases)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cluster and compare embedding vectors.")
    parser.add_argument("--data-dir", default=DATA_DIR_DEFAULT, help="Base data directory")
    parser.add_argument("--embedding-filename", default=EMBEDDING_FILENAME_DEFAULT, help="Embedding JSON filename")
    parser.add_argument("--max-cases", type=int, default=MAX_CASES_DEFAULT, help="Maximum number of cases to compare")
    parser.add_argument("--min-cluster-size", type=int, default=MIN_CLUSTER_SIZE_DEFAULT, help="HDBSCAN min_cluster_size")
    parser.add_argument("--sim-min", type=float, default=SIM_MIN_DEFAULT, help="Lower bound of cosine similarity")
    parser.add_argument("--sim-max", type=float, default=SIM_MAX_DEFAULT, help="Upper bound of cosine similarity")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    compared = run_compare(
        data_dir=args.data_dir,
        embedding_filename=args.embedding_filename,
        max_cases=args.max_cases,
        min_cluster_size=args.min_cluster_size,
        min_similarity=args.sim_min,
        max_similarity=args.sim_max,
    )
    print(f"Compared cases: {compared}")


if __name__ == "__main__":
    main()