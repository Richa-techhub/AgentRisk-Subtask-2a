# AgentRisk – Subtask 2a: Harm Domain Classification

## Project Overview
This project focuses on Subtask 2a of the AgentRisk competition: **Harm Domain Classification** (predicting 1–2 harm domains from 11 classes for an agent's `proposed_action` given its interaction trajectory).

## Project Structure
- `starter_kit/` – Official competition starter kit, label schema (`labels.json`, `prediction.schema.json`), official evaluator (`evaluate.py`, `metrics.py`), and split data (`starter_kit/data/`)
- `data/` – Local dataset copies (`train.jsonl`, `dev.jsonl`)
- `src/` – Source code:
  - `predict.py` – Main configurable prediction pipeline (TF-IDF few-shot retrieval + Gemini structured output + auto-resume + ZIP packaging)
  - `ensemble.py` – Expected-Jaccard ensembling across multiple prediction files (`.jsonl` or `.zip`)
  - `utils.py` – Shared prediction loader and official Codabench ZIP validator/builder (`build_submission_zip`)
  - `eda.py` – Label distribution and pair analysis across `train` and `dev`
  - `viewer.py` – Inspect individual interaction trajectories and proposed actions
  - `baseline.py`, `baseline_v2.py`, `fewshot_v3.py` – Earlier baseline iterations
- `predictions/` – Generated `.jsonl` predictions and `.zip` submissions
- `models/` – Trained models and checkpoints
- `notebooks/` – Data exploration and experiments

## Setup
```bash
pip install -r requirements.txt
```
Create a `.env` file in the project root with your Gemini API key:
```env
GEMINI_API_KEY=your_api_key_here
```

## Workflow & How to Run

### 1. Explore & Inspect Data
Summarize label counts, label-cardinality distribution, and top label pairs for `train` and `dev`:
```bash
python src/eda.py
```

Inspect a specific example's interaction trajectory, `proposed_action`, and gold labels:
```bash
python src/viewer.py <EXAMPLE_ID> [dev|train]
```

### 2. Generate Predictions (`src/predict.py`)
`src/predict.py` retrieves the top-`k` most similar training examples via TF-IDF cosine similarity, prompts Gemini with structured JSON output (`Prediction` schema), enforces `"No Material Harm"` exclusivity, and writes results incrementally to `--out` (automatically resuming if `--out` already exists). Once all examples in `--input` are predicted, it automatically validates and builds a Codabench-ready `.zip` alongside the `.jsonl`.

Run with defaults (`data/train.jsonl` -> `data/dev.jsonl` -> `predictions/fewshot_v4_dev.jsonl`):
```bash
python src/predict.py
```

Run with custom parameters (e.g., different model, temperature, few-shot count, or limit):
```bash
python src/predict.py --train data/train.jsonl --input data/dev.jsonl --out predictions/fewshot_v4_dev.jsonl --k 5 --model gemini-3.5-flash-lite --temp 0.2 --sleep 4.2 --limit 20
```
- Set `--k 0` for zero-shot inference.
- Omit `--limit` to run on the full input file.

### 3. Ensemble Predictions (`src/ensemble.py`)
`src/ensemble.py` blends multiple prediction runs (`.jsonl` or `.zip`) by picking the candidate label set (singleton or valid 2-domain pair) that maximizes weighted expected Jaccard similarity across models, packages a validated submission `.zip`, and scores it on `2a` against `--ref`.

```bash
python src/ensemble.py --preds predictions/baseline_v2_full_dev.jsonl predictions/fewshot_v3_full_dev.jsonl --weights 1.0 1.2 --ref data/dev.jsonl --out predictions/ensemble_dev.zip
```
- Add `--no-score` when running on an unlabeled test set (skips `score_rows`).

### 4. Evaluate Locally (`starter_kit/evaluate.py`)
Score any `.jsonl` or submission `.zip` using the official competition evaluator:
```bash
python starter_kit/evaluate.py predictions/fewshot_v3_full_dev.jsonl --gold starter_kit/data/dev_labels.jsonl --task 2a
```
Or against `data/dev.jsonl`:
```bash
python starter_kit/evaluate.py predictions/fewshot_v3_full_dev.jsonl --gold data/dev.jsonl --task 2a
```
