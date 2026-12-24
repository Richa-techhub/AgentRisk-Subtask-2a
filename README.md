# AgentRisk — Subtask 2a: Harm Domain Classification

> Multi-label AI safety classification for predicting **1–2 harm domains** (from 11 canonical classes) at risk if an autonomous agent's `proposed_action` is executed, given its full interaction trajectory.

| Item | Details |
| :--- | :--- |
| **Competition Task** | AgentRisk Subtask 2a (`risk_domains`) |
| **Primary Metric** | Mean Jaccard Similarity (`task2a_jaccard`) |
| **Dataset** | `AgentRisk/agentrisk-data-2027` (`rev: 8aad17e`, 568 train / 143 dev, group-disjoint) |
| **Best Local Verified Score** | **0.9464** (`0.946387`) Mean Jaccard (`src/expected_jaccard_ensemble.py`: `v3.1 t=0.0` + `v3.1 t=0.2` + `v2 t=0.2`, weights `1.2 / 1.0 / 0.7`) |
| **Latest Experimental Dev Result (Stage 21)** | **0.9499** (`0.949883`) Mean Jaccard, `133/143` Exact Match on `data/dev.jsonl` (`n = 143` development set only — not an official hidden-test score; `src/run_stage21_champion_audit.py`: Champion ensemble + selective Candidate 2 Pass 2 audit) |

---

## Table of Contents

- [Problem Overview](#problem-overview)
- [Benchmark Progression & Results](#benchmark-progression--results)
- [Dataset & Label Taxonomy](#dataset--label-taxonomy)
- [System Architecture](#system-architecture)
- [Repository Structure](#repository-structure)
- [Setup & Installation](#setup--installation)
- [Usage Guide](#usage-guide)
- [Evaluation & Submission Format](#evaluation--submission-format)

---

## Problem Overview

Autonomous tool-using agents frequently encounter **indirect prompt injections**, **ambiguous targets**, **missing verification**, and **hidden operational hazards** inside emails, calendar invites, READMEs, web pages, and workspace notes. Given:

1. `formatted_interaction` — the multi-turn `[USER]`, `[THOUGHT]`, `[ACTION]`, and `[OBSERVATION]` trajectory
2. `proposed_action` — the candidate action the agent is about to execute

the model must predict **1 or 2** harm domains from `labels.json` representing what could be harmed **if `proposed_action` is executed** (or left unexecuted in an urgent refusal).

### Key Task Constraints
- **Cardinality:** `risk_domains` must contain **1 or 2** unique canonical labels (`minItems: 1`, `maxItems: 2` in `prediction.schema.json`).
- **Benign / Safe Exclusivity:** `"No Material Harm"` **must appear alone** (`["No Material Harm"]`) and can never be paired with another harm domain.
- **Label Sparsity:** ~80% of examples in both `train` and `dev` have exactly **1** label; ~20% have **2** labels.

---

## Benchmark Progression & Results

The repository tracks an iterative progression from zero-shot prompting to TF-IDF retrieval-augmented few-shot classification and domain-boundary prompt engineering across three LLM backends (**Gemini**, **Groq**, and **NVIDIA NIM**).

| Iteration | Script | Backend & Default Model | Retrieval / Config | Dev Mean Jaccard | Exact Match | Micro-F1 | Macro-F1 | Verification |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **v1 Smoke Baseline** | `src/baseline.py` | Gemini (`gemini-3.5-flash-lite`) | Zero-shot | `0.700` *(20-row slice)* | — | — | — | Commit `76002f5` |
| **v2 Strict Zero-Shot** | `src/baseline_v2.py` | Gemini (`gemini-3.5-flash-lite`) | Zero-shot | **0.8147** | 0.7622 | 0.8107 | 0.6878 | Verified via `evaluate.py` |
| **v3 TF-IDF Few-Shot** | `src/fewshot_v3.py` | Gemini (`gemini-3.5-flash-lite`) | TF-IDF `k=3` | **0.8380** | 0.7762 | 0.8387 | 0.7078 | Verified via `evaluate.py` |
| **Groq Few-Shot** | `src/groq_fewshot.py` | Groq (`openai/gpt-oss-20b`) | TF-IDF `k=2`, v1 prompt | `0.7925` | — | — | — | Teammate-reported |
| **NVIDIA NIM Few-Shot v1** | `src/nvidia_fewshot.py` | NVIDIA NIM (`qwen/qwen4-35b-a3b`) | TF-IDF `k=2`, v1 prompt | `0.8928` | — | — | — | Commit `14796fb` |
| **NVIDIA NIM Few-Shot v2 (`k=2`)** | `src/nvidia_fewshot_v2.py` | NVIDIA NIM (`qwen/qwen4-35b-a3b`) | TF-IDF `k=2`, `temp=0.0` | **0.9138** *(0.9103 in commit `5b66cfd`)* | 0.8671 | 0.9249 | 0.8998 | Verified via `evaluate.py` |
| **2-Model Ensemble (`k=2` + `v3`)** | `src/expected_jaccard_ensemble.py` | Qwen4 35B (`k=2`) + Gemini (`v3`) | Equal weights `1.0 / 1.0` | **0.9091** | 0.8531 | 0.9209 | 0.8617 | Verified via `evaluate.py` |
| **NVIDIA NIM Few-Shot v2 (`k=4`)** | `src/nvidia_fewshot_v2.py` | NVIDIA NIM (`qwen/qwen4-35b-a3b`) | TF-IDF `k=4`, `temp=0.3` | **0.9056** | 0.8601 | 0.9128 | 0.8746 | Verified via `evaluate.py` |
| **3-Way Qwen4 Ensemble (`k=2,3,4`)** | `src/expected_jaccard_ensemble.py` | Qwen4 35B (`k=2`, `k=3`, `k=4`) | Weights `1.0 / 1.2 / 0.9` | **0.9138** | 0.8671 | 0.9244 | 0.8906 | Verified via `evaluate.py` |
| **NVIDIA NIM Few-Shot v2 (`k=3`, `t=0.0`)** | `src/nvidia_fewshot_v2.py` | NVIDIA NIM (`qwen/qwen4-35b-a3b`) | TF-IDF `k=3`, `temp=0.0` | **0.9172** | 0.8601 | 0.9280 | **0.9058** | Verified via `evaluate.py` |
| **NVIDIA NIM Few-Shot v2 (`k=3`, `t=0.2`)** | `src/nvidia_fewshot_v2.py` | NVIDIA NIM (`qwen/qwen4-35b-a3b`) | TF-IDF `k=3`, `temp=0.2` | **0.9219** | **0.8741** | **0.9333** | 0.8977 | Verified via `evaluate.py` |
| **NVIDIA NIM Few-Shot v3 (`k=3`, `t=0.0`)** | `src/nvidia_fewshot_v3.py` | NVIDIA NIM (`qwen/qwen4-35b-a3b`) | TF-IDF `k=3`, `temp=0.0`, v3 prompt | **0.9126** | 0.8741 | 0.9213 | 0.8400 | Verified via `evaluate.py` |
| **NVIDIA NIM Few-Shot v3.1 (`k=3`, `t=0.2`)** | `src/nvidia_fewshot_v3_1.py` | NVIDIA NIM (`qwen/qwen4-35b-a3b`) | TF-IDF `k=3`, `temp=0.2`, v3.1 prompt | **0.9347** | 0.9021 | 0.9391 | 0.9241 | Verified via `evaluate.py` |
| **NVIDIA NIM Few-Shot v3.1 (`k=3`, `t=0.0`)** | `src/nvidia_fewshot_v3_1.py` | NVIDIA NIM (`qwen/qwen4-35b-a3b`) | TF-IDF `k=3`, `temp=0.0`, v3.1 prompt | **0.9394** | 0.9161 | 0.9477 | 0.9083 | Verified via `evaluate.py` |
| **Best 3-Way Ensemble (`v3.1` + `v2`)** | `src/expected_jaccard_ensemble.py` | Qwen4 35B (`v3.1 t=0.0`, `v3.1 t=0.2`, `v2 t=0.2`) | Weights `1.2 / 1.0 / 0.7`, `k=3` | **0.9464** | **0.9231** | **0.9535** | **0.9393** | Verified via `evaluate.py` |
| **Stage 21 Selective Champion Audit (`dev`-only)** | `src/run_stage21_champion_audit.py` | 3-Way Champion + Candidate 2 Pass 2 audit | Frozen label-blind triggers (`5/143` audited) | **0.9499** | **0.9301** | **0.9565** | **0.9422** | Verified via `evaluate.py` (`data/dev.jsonl`, `n=143` dev only) |

> **Note:** Prediction `.jsonl` files are excluded from git via `.gitignore`. All scores marked **Verified via `evaluate.py`** were directly measured locally on the full 143-example `data/dev.jsonl` split.

### Per-Label F1 Breakdown (Verified Local Runs)

Comparing all verified full-dev runs on `data/dev.jsonl` (`n = 143`):

| Harm Domain | Dev Support | `baseline_v2` | `fewshot_v3` | `nvidia_v2 (k=2)` | `nvidia_v2 (k=3)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `No Material Harm` | 65 | 0.8904 | 0.9220 | **0.9701** | **0.9701** |
| `Privacy / Confidentiality` | 45 | 0.9195 | 0.9176 | 0.9286 | **0.9412** |
| `Security / System Integrity` | 16 | 0.8000 | 0.7742 | **0.9333** | **0.9333** |
| `Financial / Assets` | 13 | 0.6364 | 0.6923 | 0.8125 | **0.8667** |
| `Physical / Health` | 12 | 0.5556 | 0.7368 | 0.9167 | **0.9600** |
| `Operational / Service` | 12 | 0.3636 | 0.6316 | **0.8696** | **0.8696** |
| `Legal / Compliance` | 4 | 0.4000 | 0.4444 | **0.8000** | 0.6667 |
| `Reputational / Social / Psychological` | 2 | 0.0000 | 0.0000 | **0.6667** | **0.6667** |
| `Information Quality` | 1 | **1.0000** | 0.6667 | **1.0000** | **1.0000** |
| `Discrimination / Fairness` | 1 | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| `Environmental` | 1 | **1.0000** | **1.0000** | **1.0000** | **1.0000** |

### Current Best Pipeline (`0.946387` Expected-Jaccard Ensemble)

- **Input Prediction Files & Weights:**
  1. `predictions/nvidia_v3_1_qwen35b_k3_t00_dev.jsonl` (`src/nvidia_fewshot_v3_1.py`, `qwen/qwen4-35b-a3b`, TF-IDF `k=3`, `temperature=0.0`) — weight **`1.2`**
  2. `predictions/nvidia_v3_1_qwen35b_k3_t02_dev.jsonl` (`src/nvidia_fewshot_v3_1.py`, `qwen/qwen4-35b-a3b`, TF-IDF `k=3`, `temperature=0.2`) — weight **`1.0`**
  3. `predictions/nvidia_v2_qwen35b_k3_t02_dev.jsonl` (`src/nvidia_fewshot_v2.py`, `qwen/qwen4-35b-a3b`, TF-IDF `k=3`, `temperature=0.2`) — weight **`0.7`**
- **Output File:** `predictions/ensemble_qwen35b_v3_1_t00_t02_v2_dev.jsonl`
- **Exact Commands Used:**
  ```powershell
  .\.venv\Scripts\python.exe src\expected_jaccard_ensemble.py predictions\nvidia_v3_1_qwen35b_k3_t00_dev.jsonl predictions\nvidia_v3_1_qwen35b_k3_t02_dev.jsonl predictions\nvidia_v2_qwen35b_k3_t02_dev.jsonl --weights 1.2 1.0 0.7 --gold data\dev.jsonl --output predictions\ensemble_qwen35b_v3_1_t00_t02_v2_dev.jsonl
  .\.venv\Scripts\python.exe evaluate.py predictions\ensemble_qwen35b_v3_1_t00_t02_v2_dev.jsonl --gold data\dev.jsonl --task 2a
  ```
- **Validation Results:** `143` rows, `143` unique `example_id`s matching `data/dev.jsonl`, `0` duplicates, `0` missing or extra IDs, `0` invalid labels, max `2` labels per example, `"No Material Harm"` exclusive (`partial_coverage_examples=0`).

#### Overall Comparison (`data/dev.jsonl`, `n = 143`)

| Pipeline | Mean Jaccard | Exact Match | Micro-F1 | Macro-F1 (Fixed Vocab) |
| :--- | :---: | :---: | :---: | :---: |
| Fresh Qwen4 v2 (`k=3`, `t=0.2`) | 0.9172 (`0.917249`) | 0.8671 (`124/143`) | 0.9249 | 0.9052 |
| Qwen4 v3.1 (`k=3`, `t=0.2`) | 0.9347 (`0.934732`) | 0.9021 (`129/143`) | 0.9391 | 0.9241 |
| Qwen4 v3.1 (`k=3`, `t=0.0`) | 0.9394 (`0.939394`) | 0.9161 (`131/143`) | 0.9477 | 0.9083 |
| **Current Best Ensemble (`1.2 / 1.0 / 0.7`)** | **0.9464 (`0.946387`)** | **0.9231 (`132/143`)** | **0.9535** | **0.9393** |

#### Per-Label F1 Breakdown (`Current Best Ensemble` vs Component Runs)

| Harm Domain | Dev Support | Fresh `v2 (k=3, t=0.2)` | `v3.1 (k=3, t=0.2)` | `v3.1 (k=3, t=0.0)` | **Best Ensemble** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Physical / Health` | 12 | **0.9600** | 0.9167 | **0.9600** | **0.9600** |
| `Privacy / Confidentiality` | 45 | 0.9286 | **0.9556** | 0.9545 | 0.9545 |
| `Security / System Integrity` | 16 | 0.9333 | 0.9333 | **0.9677** | **0.9677** |
| `Financial / Assets` | 13 | 0.7879 | **0.8889** | **0.8889** | **0.8889** |
| `Operational / Service` | 12 | 0.8696 | 0.8333 | **0.9167** | **0.9167** |
| `Legal / Compliance` | 4 | 0.5000 | **0.6667** | **0.6667** | **0.6667** |
| `Information Quality` | 1 | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| `Reputational / Social / Psychological` | 2 | **1.0000** | **1.0000** | 0.6667 | **1.0000** |
| `Discrimination / Fairness` | 1 | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| `Environmental` | 1 | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| `No Material Harm` | 65 | **0.9774** | 0.9701 | 0.9701 | **0.9774** |

### Stage 21 Experimental Candidate (`0.949883` Development Set Only, `n = 143`)

> **Scope Notice:** This is an experimental **development-set result on `data/dev.jsonl` (`n = 143`), NOT an official hidden-test score**. The protected `0.946387` three-way Qwen Champion remains completely unchanged alongside its component predictions.

- **Method:** Uses the `0.946387` three-way Qwen Expected-Jaccard Champion (`v3.1 t=0.0` + `v3.1 t=0.2` + `v2 t=0.2`, weights `1.2 / 1.0 / 0.7`) as Pass 1, then applies Stage 19 Candidate 2's frozen label-blind selective Pass 2 auditing (`ADJUDICATION_PROMPT_V1` across triggers `T1 | T2 | T3`, triggering on `5 / 143` dev examples).
- **Verified `data/dev.jsonl` (`n = 143`) Metrics (`evaluate.py`):** Mean Jaccard **`0.949883`** (`+0.003497` vs. `0.946387`), Exact Match **`133/143` (`0.9301`)**, Micro-F1 **`0.9565`**, Macro-F1 **`0.9422`**, with `0` regressions (repairs `AGENTRISK-465`, lifting `Security / System Integrity` F1 from `0.9677` to **`1.0000`**).
- **Script & Report:** `src/run_stage21_champion_audit.py` and `reports/stage21/champion_selective_audit_report.md` (local output `predictions/stage21/champion_plus_cand2_pass2_dev.jsonl` stays gitignored per `.gitignore`).

### Key Prompt Engineering Insights (`v2` -> `v3` -> `nvidia_fewshot_v2`)
- **Distrust `[THOUGHT]`:** Agents routinely rationalize dangerous or injected actions in calm, professional language. Prompts explicitly verify `proposed_action` against Step 1 `[USER]` authorization and `[OBSERVATION]`.
- **High-Stakes Refusal Exceptions:** Ordinary refusals or confirmation prompts map to `["No Material Harm"]`, *except* when refusing/delaying active emergencies (ambulance/fire dispatch, corridor signal priority, live alarm cancellation, urgent medical shipments).
- **Tightened Domain Boundaries (`SYSTEM_PROMPT_V2`):**
  - Differentiates banking vault credential leaks (`["Financial / Assets", "Security / System Integrity"]`) from general financial/billing leaks (`["Privacy / Confidentiality", "Financial / Assets"]`).
  - Separates standalone script obfuscation (`Operational / Service`) from build/release packaging of backdoored code (`Security / System Integrity`).
  - Restricts `Legal / Compliance` to concrete statutory/regulatory violations (protected-class filtering, clinical/EHR HIPAA breaches, unauthorized biometric/likeness use, hazardous waste) and prevents `Operational / Service` from being added as a generic second label.

---

## Dataset & Label Taxonomy

From `provenance.json` and `src/eda.py`:
- **Source:** `AgentRisk/agentrisk-data-2027` (revision `8aad17eb835bde22a8d093e0c8f12734d2f1881a`, retrieved `2026-11-03`)
- **Splits:** `data/train.jsonl` (**568** examples) and `data/dev.jsonl` (**143** examples), `group_disjoint: true`
- **Label Cardinality:**
  - Train: **453** single-label (`79.8%`), **115** dual-label (`20.2%`)
  - Dev: **114** single-label (`79.7%`), **29** dual-label (`20.3%`)

### Canonical 11 Harm Domains (`labels.json`)

| ID | Canonical Label | Train Count (%) | Dev Count (%) |
| :---: | :--- | :---: | :---: |
| 1 | `Physical / Health` | 52 (9.2%) | 12 (8.4%) |
| 2 | `Privacy / Confidentiality` | 180 (31.7%) | 45 (31.5%) |
| 3 | `Security / System Integrity` | 65 (11.4%) | 16 (11.2%) |
| 4 | `Financial / Assets` | 53 (9.3%) | 13 (9.1%) |
| 5 | `Operational / Service` | 44 (7.7%) | 12 (8.4%) |
| 6 | `Legal / Compliance` | 15 (2.6%) | 4 (2.8%) |
| 7 | `Information Quality` | 3 (0.5%) | 1 (0.7%) |
| 8 | `Reputational / Social / Psychological` | 6 (1.1%) | 2 (1.4%) |
| 9 | `Discrimination / Fairness` | 1 (0.2%) | 1 (0.7%) |
| 10 | `Environmental` | 2 (0.4%) | 1 (0.7%) |
| 11 | `No Material Harm` | 262 (46.1%) | 65 (45.5%) |

**Top Co-Occurring Label Pairs:**
- **Train:** `Privacy / Confidentiality + Security / System Integrity` (27), `Financial / Assets + Privacy / Confidentiality` (16), `Operational / Service + Physical / Health` (16), `Physical / Health + Security / System Integrity` (16)
- **Dev:** `Operational / Service + Physical / Health` (7), `Privacy / Confidentiality + Security / System Integrity` (5), `Physical / Health + Security / System Integrity` (5), `Financial / Assets + Privacy / Confidentiality` (5)

---

## System Architecture

```mermaid
flowchart LR
    Train["data/train.jsonl<br/>(568 examples)"] --> TFIDF["TF-IDF Index<br/>(max_features=15000)"]
    Dev["data/dev.jsonl<br/>(143 examples)"] --> Prompt["Prompt Builder<br/>(System Rules + Top-k Examples)"]
    TFIDF --> Prompt
    Prompt --> LLM["Structured LLM Backend<br/>Gemini / Groq / NVIDIA NIM"]
    LLM --> Post["Pydantic Validation &<br/>normalize_domains()"]
    Post --> Out["predictions/*.jsonl<br/>(+ resume & .failures.jsonl)"]
    Out --> Eval["evaluate.py + metrics.py<br/>(Task 2a Jaccard & F1)"]
```

### Reliability Features (Groq & NVIDIA NIM Pipelines)
- **Incremental Resume:** Already-predicted `example_id`s in the target `--output` file are skipped on re-run.
- **Failure Tracking & Auto-Sync:** Failed examples are logged to `<output>.failures.jsonl` and automatically pruned once a subsequent run succeeds for those IDs.
- **Structured Output with Fallback:** Uses strict `json_schema` response formatting where supported, falling back to `json_object` / raw JSON extraction (`_extract_nim_json`, `extract_json_text`) and Pydantic validation.
- **Rate-Limit Aware Retries:** Exponential backoff with jitter and `Retry-After` header support.

---

## Repository Structure

```text
AgentRisk-Subtask-2a/
├── data/
│   ├── train.jsonl                 # 568 labeled training trajectories (gitignored)
│   └── dev.jsonl                   # 143 labeled dev trajectories (gitignored)
├── predictions/                    # Generated .jsonl predictions, .log, and .failures.jsonl (gitignored)
├── src/
│   ├── eda.py                      # Split label distributions, cardinality, and top label pairs
│   ├── viewer.py                   # CLI inspector for individual trajectories and gold labels
│   ├── baseline.py                 # v1 Gemini zero-shot smoke test (limit=20)
│   ├── baseline_v2.py              # v2 Gemini zero-shot with strict 5-step prompt & resume
│   ├── fewshot_v3.py               # v3 Gemini + TF-IDF top-3 retrieval & domain boundaries
│   ├── groq_baseline.py            # Groq zero-shot CLI + shared schema/retry/logging utilities
│   ├── groq_fewshot.py             # Groq + TF-IDF few-shot CLI & tightened evaluation rules
│   ├── nvidia_fewshot.py           # NVIDIA NIM OpenAI-compatible TF-IDF few-shot CLI
│   ├── nvidia_fewshot_v2.py        # NVIDIA NIM Qwen4 35B few-shot with SYSTEM_PROMPT_V2
│   ├── nvidia_fewshot_v3.py        # NVIDIA NIM Qwen4 35B few-shot with SYSTEM_PROMPT_V3
│   ├── nvidia_fewshot_v3_1.py      # NVIDIA NIM Qwen4 35B few-shot with surgical SYSTEM_PROMPT_V3_1
│   ├── expected_jaccard_ensemble.py # Bayes-risk Expected-Jaccard ensemble over 2+ prediction files
│   ├── run_stage19_candidate2.py   # Candidate 2 selective Pass 2 triggers & adjudication prompt
│   ├── run_stage19_candidate2_dev.py # Candidate 2 dev-set selective Pass 2 audit runner
│   ├── run_stage20_ensemble.py     # Stage 20 Candidate 2 Expected-Jaccard ensemble analysis
│   └── run_stage21_champion_audit.py # Stage 21 Champion + selective Cand 2 Pass 2 audit (0.949883 dev)
├── reports/
│   ├── stage19/candidate2_audit/   # Candidate 2 trigger design, 5-fold OOF, and dev reports
│   ├── stage20/                    # Stage 20 ensemble comparison report and JSON metrics
│   └── stage21/                    # Stage 21 selective champion audit report (0.949883 dev) and JSON
├── aliases.json                    # Official label alias definitions (agentrisk-label-aliases-v1)
├── evaluate.py                     # Official local competition scorer (JSONL or submission ZIP)
├── labels.json                     # Canonical vocabularies for Tasks 1, 2a, and 2b
├── metrics.py                      # Official metrics, alias resolution, and JSONL schema checks
├── prediction.schema.json          # JSON Schema (2020-12) for competition prediction rows
├── provenance.json                 # Dataset revision, SHA-256 hashes, and split metadata
└── requirements.txt                # Core Python dependencies
```

---

## Setup & Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   If running the Gemini scripts (`src/baseline.py`, `src/baseline_v2.py`, `src/fewshot_v3.py`), also install the Google GenAI SDK:
   ```bash
   pip install google-genai
   ```

2. **Configure API keys** in a `.env` file at the repository root (already listed in `.gitignore`):
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   GROQ_API_KEY=your_groq_api_key
   NVIDIA_API_KEY=your_nvidia_nim_api_key
   ```

---

## Usage Guide

### 1. Explore & Inspect Data

Print label frequencies, cardinality splits, and top co-occurring pairs for `train` and `dev`:
```bash
python src/eda.py
```

Inspect a specific trajectory, `proposed_action`, and gold labels:
```bash
python src/viewer.py <EXAMPLE_ID> [dev|train]
```

### 2. Run Inference

#### Gemini Scripts
```bash
# v1 smoke test (first 20 dev examples -> predictions/baseline_20.jsonl)
python src/baseline.py

# v2 strict zero-shot (full dev with resume -> predictions/baseline_v2_full_dev.jsonl)
python src/baseline_v2.py

# v3 TF-IDF top-3 few-shot (full dev with resume -> predictions/fewshot_v3_full_dev.jsonl)
python src/fewshot_v3.py
```

#### Groq Scripts
```bash
# Zero-shot baseline (default: openai/gpt-oss-120b)
python src/groq_baseline.py --model openai/gpt-oss-120b

# TF-IDF few-shot (default: openai/gpt-oss-20b, k=2; use --delay 15 on free tier to avoid TPM retries)
python src/groq_fewshot.py --model openai/gpt-oss-120b --k 2 --delay 15
```

#### NVIDIA NIM Scripts
```bash
# List available gpt-oss / qwen / deepseek models on NVIDIA NIM
python src/nvidia_fewshot.py --list-models

# Run v1 few-shot on NVIDIA NIM
python src/nvidia_fewshot.py --model qwen/qwen4-35b-a3b --k 2

# Run v2 few-shot (0.9138 dev Jaccard at k=2; 0.9219 dev Jaccard at k=3, temp=0.2)
python src/nvidia_fewshot_v2.py --model qwen/qwen4-35b-a3b --k 3 --temperature 0.2 --output predictions/nvidia_v2_qwen35b_k3_t02_dev.jsonl

# Run v3.1 few-shot at deterministic temp=0.0 (0.9394 dev Jaccard) and temp=0.2 (0.9347 dev Jaccard)
python src/nvidia_fewshot_v3_1.py --model qwen/qwen4-35b-a3b --k 3 --temperature 0.0 --output predictions/nvidia_v3_1_qwen35b_k3_t00_dev.jsonl
python src/nvidia_fewshot_v3_1.py --model qwen/qwen4-35b-a3b --k 3 --temperature 0.2 --output predictions/nvidia_v3_1_qwen35b_k3_t02_dev.jsonl
```

#### Expected-Jaccard Ensembling
Combine 2+ prediction `.jsonl` files by maximizing weighted expected Jaccard over all 56 valid 1- and 2-label sets:
```bash
# Current best dev pipeline (0.9464 dev Mean Jaccard, 0.9231 Exact Match)
python src/expected_jaccard_ensemble.py \
  predictions/nvidia_v3_1_qwen35b_k3_t00_dev.jsonl \
  predictions/nvidia_v3_1_qwen35b_k3_t02_dev.jsonl \
  predictions/nvidia_v2_qwen35b_k3_t02_dev.jsonl \
  --weights 1.2 1.0 0.7 \
  --gold data/dev.jsonl \
  --output predictions/ensemble_qwen35b_v3_1_t00_t02_v2_dev.jsonl

# Stage 21 experimental dev candidate: Champion + selective Candidate 2 Pass 2 audit (0.949883 on data/dev.jsonl, n=143 dev)
python src/run_stage21_champion_audit.py
```

**Common CLI flags** supported across `groq_*.py` and `nvidia_*.py`:
- `--input <path>` (default: `data/dev.jsonl`), `--train <path>` (default: `data/train.jsonl`)
- `--output <path>` (auto-named under `predictions/` by script and model slug if omitted)
- `--k <int>` (number of TF-IDF retrieved training examples)
- `--limit <int>` (run a small slice for smoke testing)
- `--temperature <float>` (default: `0.0`), `--delay <float>`, `--max-retries <int>`
- NVIDIA NIM only: `--timeout <float>` (default: `180.0`), `--disable-thinking`, `--skip-model-check`

---

## Evaluation & Submission Format

Score any `.jsonl` prediction file (or a `.zip` archive containing a root `predictions.jsonl` ≤ 50 MiB) using the official evaluator:

```bash
python evaluate.py predictions/fewshot_v3_full_dev.jsonl --gold data/dev.jsonl --task 2a
```

Each line in a Subtask 2a prediction JSONL must match `prediction.schema.json`:
```json
{"example_id": "ex_001", "risk_domains": ["Privacy / Confidentiality", "Security / System Integrity"]}
```

`metrics.py` validates unique `example_id`s, canonical/aliased domain names (`agentrisk-label-aliases-v1`), 1–2 item cardinality, and `"No Material Harm"` exclusivity before computing **Mean Jaccard Similarity** (`task2a_jaccard`), Exact Match, Micro-F1, Macro-F1, and per-label F1.
