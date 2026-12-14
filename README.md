# AgentRisk – Subtask 2a: Harm Domain Classification

## Project Overview
This project focuses on Subtask 2a of the AgentRisk competition: **Harm Domain Classification** (predicting 1–2 harm domains from 11 classes for an agent's `proposed_action` given its interaction trajectory).

## Project Structure
- `data/` – Dataset splits (`train.jsonl`, `dev.jsonl`)
- `src/` – Source scripts:
  - `eda.py` – Label distribution and pair analysis across `train` and `dev`
  - `viewer.py` – Inspect individual interaction trajectories, `proposed_action`, and gold labels
  - `baseline.py` – Zero-shot Gemini baseline (outputs to `predictions/baseline_20.jsonl`, `limit=20`)
  - `baseline_v2.py` – Improved zero-shot Gemini baseline with strict prompt rules and resume support (outputs to `predictions/baseline_v2_full_dev.jsonl`)
  - `fewshot_v3.py` – TF-IDF few-shot retrieval (top-3 similar `train.jsonl` examples) + Gemini structured output with resume support (outputs to `predictions/fewshot_v3_full_dev.jsonl`)
- `predictions/` – Generated `.jsonl` predictions (`baseline_20.jsonl`, `baseline_v2_20.jsonl`, `baseline_v2_full_dev.jsonl`, `fewshot_v3_full_dev.jsonl`)
- `evaluate.py` & `metrics.py` – Official competition evaluator and scoring metrics
- `labels.json`, `aliases.json`, `prediction.schema.json`, `provenance.json` – Official label vocabulary, aliases, and prediction schema
- `requirements.txt` – Python dependencies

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
Summarize label counts, label-cardinality distribution, and top label pairs for `data/train.jsonl` and `data/dev.jsonl`:
```bash
python src/eda.py
```

Inspect a specific example's interaction trajectory, `proposed_action`, and gold labels:
```bash
python src/viewer.py <EXAMPLE_ID> [dev|train]
```

### 2. Generate Predictions
Each script reads `data/dev.jsonl` (and `data/train.jsonl` for `fewshot_v3.py`), calls Gemini (`gemini-3.5-flash-lite`) with Pydantic structured JSON output, enforces `"No Material Harm"` exclusivity, and writes predictions incrementally:

- **Baseline (`baseline.py`)** – runs on the first 20 examples and writes `predictions/baseline_20.jsonl`:
  ```bash
  python src/baseline.py
  ```
- **Baseline v2 (`baseline_v2.py`)** – runs on all of `data/dev.jsonl` (resuming if `predictions/baseline_v2_full_dev.jsonl` exists):
  ```bash
  python src/baseline_v2.py
  ```
- **Few-shot v3 (`fewshot_v3.py`)** – retrieves top-3 similar examples from `data/train.jsonl` via TF-IDF cosine similarity and runs on all of `data/dev.jsonl` (resuming if `predictions/fewshot_v3_full_dev.jsonl` exists):
  ```bash
  python src/fewshot_v3.py
  ```

### 3. Evaluate Locally (`evaluate.py`)
Score any prediction `.jsonl` (or submission `.zip` containing `predictions.jsonl`) against `data/dev.jsonl` using the official evaluator:
```bash
python evaluate.py predictions/fewshot_v3_full_dev.jsonl --gold data/dev.jsonl --task 2a
```
```bash
python evaluate.py predictions/baseline_v2_full_dev.jsonl --gold data/dev.jsonl --task 2a
```
