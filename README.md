# Fraud Case Recommendation System

This project builds a fraud-case dataset, enriches it with optional LLM labels/summaries, creates embeddings, and supports similarity-based analysis/recommendation.

## Project Structure

- `preprocess.py`: Parse raw case JSON files and generate `train_data` (optionally with GPT enrichment)
- `clean.py`: Normalize labels and clean noisy categories/channels
- `embedding.py`: Generate vector embeddings for case fields
- `compare.py`: Analyze embedding similarity and clustering behavior
- `main.py`: Prototype recommendation flow
- `json_utils.py`: Shared JSON read/write helpers used by multiple scripts

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Create `.env` in the project root (example below).

## Environment Variables

You do **not** need to define all variables. Only set what you want to override.

Required for GPT mode:

- `API_KEY`: OpenAI API key (required unless you run with `--skip-llm`)

Common optional variables:

- `DATA_DIR` (default: `./data`): Base data directory
- `PREPROCESS_DATASET_DIRNAMES` (optional): comma-separated dataset subfolders, e.g. `士林地方檢察署,台北地檢署`

Example `.env`:

```env
API_KEY=your_openai_api_key
DATA_DIR=./data

# Optional project-specific defaults
PREPROCESS_DATASET_DIRNAMES=士林地方檢察署,台北地檢署
```env
# Optional: comma-separated channel or category preferences
# PREFERRED_CHANNELS=channel1,channel2
# PREFERRED_CATEGORIES=category1,category2
```

## Configuration Priority

Runtime values should follow this order:

1. CLI arguments (highest priority)
2. Environment variables (`.env`)
3. In-code defaults (lowest priority)

## Preprocess Usage

Basic (uses defaults):

```bash
python preprocess.py
```

Skip GPT (no API token cost):

```bash
python preprocess.py --skip-llm
```

Custom dataset folder/filenames:

```bash
python preprocess.py \
	--data-dir ./data \
	--dataset-dirname 士林地方檢察署 台北地檢署 \
	--train-filename train_data_v2.json \
	--record-filename record_v2.json \
	--years 110 111 \
	--max-files-per-year 200 \
	--save-every 20
```

### `preprocess.py` CLI Arguments

- `--data-dir`: Base data directory (default: `DATA_DIR` or `./data`)
- `--dataset-dirname`: One or more subfolders under data dir containing yearly raw JSON folders
- `--train-filename`: Output JSON filename for processed training data
- `--record-filename`: JSON filename for classification/way dictionaries
- `--years`: Years to process (space-separated)
- `--max-files-per-year`: Maximum JSON files to process per year
- `--save-every`: Save frequency during processing
- `--skip-llm`: Disable GPT calls to reduce cost

## Suggested Workflow

1. Build/refresh training data:

```bash
python preprocess.py --skip-llm
```

2. Clean labels/channels:

```bash
python clean.py
```

3. Generate embeddings:

```bash
python embedding.py
```

4. Evaluate similarity/clustering:

```bash
python compare.py
```

## Notes

- Use `--skip-llm` when developing to avoid GPT cost.
- Enable GPT mode only when you need enriched fields.
- Keep large data files under `DATA_DIR` and avoid committing sensitive data.