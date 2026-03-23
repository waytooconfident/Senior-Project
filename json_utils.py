"""Shared JSON read/write helpers for project scripts."""

import json
import os


def load_json_if_exists(path, default):
    """Load JSON from path if available; otherwise return default."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return default
    try:
        with open(path, "r", encoding="utf-8") as file_obj:
            return json.load(file_obj)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON format in {path}") from exc
    except OSError as exc:
        raise RuntimeError(f"Failed to read file: {path}") from exc


def save_json(path, data):
    """Persist data as UTF-8 JSON with indentation."""
    try:
        directory = os.path.dirname(path) or "."
        os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file_obj:
            json.dump(data, file_obj, ensure_ascii=False, indent=4)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Failed to serialize JSON for {path}") from exc
    except OSError as exc:
        raise RuntimeError(f"Failed to write file: {path}") from exc
