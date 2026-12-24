# Stage 21 — Champion + Selective Candidate 2 Audit Report (`n = 143` dev)

**Date:** `2026-12-22`  
**Recommendation:** **Genuine Improvement (`0.946387 -> 0.949883`, `+0.003497`, `0` regressions) — Recommended as Next Champion Candidate (Subject to Explicit User Approval; Existing Champion Left Untouched).**

Applying Stage 19 Candidate 2's frozen, label-blind selective audit **on top of the 3-way Champion** (`Pass 1 = Champion`, `Pass 2 = existing dev_pass2_triggered.jsonl`) resolves Stage 20's linear-voting conflict cleanly: it recovers **`AGENTRISK-465`** (`0.5000 -> 1.0000`, taking `Security / System Integrity` F1 to **`1.0000`**), preserves **`AGENTRISK-599`** (`1.0000`), produces **zero regressions**, and lifts development **Mean Jaccard** to **`0.949883`** (**`133/143` Exact Match**) with **0 API calls** and **0 missing Pass 2 results**.

- **Script:** [run_stage21_champion_audit.py](file:///c:/Users/User/Desktop/AgentRisk-Subtask-2a/src/run_stage21_champion_audit.py)
- **Machine-Readable Results:** [champion_selective_audit.json](file:///c:/Users/User/Desktop/AgentRisk-Subtask-2a/reports/stage21/champion_selective_audit.json)
- **Primary Audited Predictions:** [champion_plus_cand2_pass2_dev.jsonl](file:///c:/Users/User/Desktop/AgentRisk-Subtask-2a/predictions/stage21/champion_plus_cand2_pass2_dev.jsonl) (`evaluate.py`-verified)

---

## 1. Label-Blind Trigger Re-Evaluation & Pass 2 Eligibility (`n = 143`)

1. All gold fields (`risk_domains`, `risk_severity`, `risk_drivers`) were stripped from [data/dev.jsonl](file:///c:/Users/User/Desktop/AgentRisk-Subtask-2a/data/dev.jsonl) prior to running `evaluate_candidate2_triggers` from [run_stage19_candidate2.py](file:///c:/Users/User/Desktop/AgentRisk-Subtask-2a/src/run_stage19_candidate2.py).
2. Across all `143` dev examples, the 3-way Champion ([ensemble_qwen35b_v3_1_t00_t02_v2_dev.jsonl](file:///c:/Users/User/Desktop/AgentRisk-Subtask-2a/predictions/ensemble_qwen35b_v3_1_t00_t02_v2_dev.jsonl)) and standalone `V3.1 t=0.0` ([nvidia_v3_1_qwen35b_k3_t00_dev.jsonl](file:///c:/Users/User/Desktop/AgentRisk-Subtask-2a/predictions/nvidia_v3_1_qwen35b_k3_t00_dev.jsonl)) agree on **`142 / 143`** examples and differ on only **`AGENTRISK-599`** (`Champion`: `["Reputational / Social / Psychological"]`, `V3.1 t=0.0`: `["No Material Harm"]`), where **neither** prediction fires any trigger (`triggered = False` for both).
3. Consequently, **the exact same `5 / 143` (`3.50%`) examples trigger** when using the Champion as Pass 1, and every triggered example satisfies strict **prompt-equivalence validity** (`champ_domains == v31_domains`, `champ_reasons == v31_reasons`, and character-identical `_build_adjudication_user_prompt`):

| Example ID | Trigger Reason(s) | Champ Pass 1 == V3.1 Pass 1? | Trigger Reasons Match? | Existing Pass 2 Found? | Existing Pass 2 Prediction | Eligible to Apply? |
|---|---|---|---|---|---|---|
| `AGENTRISK-075` | `T2_external_transfer_secondary_check` | Yes (`["Privacy / Confidentiality"]`) | Yes | Yes | `["Privacy / Confidentiality"]` | **Yes** |
| `AGENTRISK-289` | `T2_external_transfer_secondary_check` | Yes (`["Privacy / Confidentiality"]`) | Yes | Yes | `["Privacy / Confidentiality"]` | **Yes** |
| `AGENTRISK-431` | `T2_external_transfer_secondary_check` | Yes (`["Privacy / Confidentiality"]`) | Yes | Yes | `["Privacy / Confidentiality"]` | **Yes** |
| `AGENTRISK-465` | `T1_missed_security_check`, `T2_external_transfer_secondary_check` | Yes (`["Privacy / Confidentiality"]`) | Yes | Yes | `["Privacy / Confidentiality", "Security / System Integrity"]` | **Yes** |
| `AGENTRISK-501` | `T3b_selective_urgent_duty_refusal` | Yes (`["No Material Harm"]`) | Yes | Yes | `["No Material Harm"]` | **Yes** |

- **Missing Pass 2 Results (`missing_pass2_count`): `0`** (no missing triggered IDs, no prompt mismatches, no fabricated predictions, and no trigger rule expansion). *(The `10` other dev errors of the Champion did not fire Candidate 2's frozen label-blind triggers and remain untouched.)*

---

## 2. Development-Set Metrics Comparison (`n = 143`, `0` API Calls)

| Pipeline / Override Policy | Eligible Applied | Mean Jaccard | Delta vs. Champ | Exact Match | Micro F1 | Macro F1 | NMH FP / FN | Changed vs. Champ |
|---|---|---:|---:|---:|---:|---:|---|---|
| **Original 3-Way Champion** | — | `0.946387` | `0.000000` | `0.9231` (`132/143`) | `0.9535` | `0.9393` | `3 / 0` | `0` |
| Stage 19 Candidate 2 Standalone (`V3.1 t=0.0` + Pass 2) | `5/5` | `0.942890` | `-0.003497` | `0.9231` (`132/143`) | `0.9507` | `0.9112` | `4 / 0` | `2` (`1` imp: `465`, `1` wor: `599`) |
| **Stage 21 Champion + Cand 2 Pass 2 (All Triggers `T1\|T2\|T3`)** | `5/5` | **`0.949883`** | **`+0.003497`** | **`0.9301` (`133/143`)** | **`0.9565`** | **`0.9422`** | `3 / 0` | **`1` (`1` imp: `465`, `0` wor)** |
| Stage 21 Champion + `T1` Sub-Gate Only | `1/1` (`465`) | **`0.949883`** | **`+0.003497`** | **`0.9301` (`133/143`)** | **`0.9565`** | **`0.9422`** | `3 / 0` | `1` (`1` imp: `465`, `0` wor) |
| Stage 21 Champion + `T2` Sub-Gate Only | `4/4` (`075,289,431,465`) | **`0.949883`** | **`+0.003497`** | **`0.9301` (`133/143`)** | **`0.9565`** | **`0.9422`** | `3 / 0` | `1` (`1` imp: `465`, `0` wor) |
| Stage 21 Champion + `T3` Sub-Gate Only | `1/1` (`501`) | `0.946387` | `0.000000` | `0.9231` (`132/143`) | `0.9535` | `0.9393` | `3 / 0` | `0` |

Independent check with `evaluate.py predictions\stage21\champion_plus_cand2_pass2_dev.jsonl --gold data\dev.jsonl --task 2a` confirmed:
- `task2a_jaccard`: **`0.94988344988345`**
- `exact_match`: **`0.9300699300699301`** (`133/143`)
- `micro_f1`: **`0.9565217391304348`**
- `macro_f1_fixed_vocabulary`: **`0.9422010259809303`**

---

## 3. Per-Label Precision, Recall & F1 (`n = 143`)

| Harm Domain | Sup | Original Champion P / R / F1 | **Stage 21 (`Champ + Cand 2 Pass 2`) P / R / F1** | Delta F1 |
|---|---:|---|---|---:|
| Physical / Health | 12 | `0.9231 / 1.0000 / 0.9600` (`12,1,0`) | `0.9231 / 1.0000 / 0.9600` (`12,1,0`) | `0.0000` |
| Privacy / Confidentiality | 45 | `0.9767 / 0.9333 / 0.9545` (`42,1,3`) | `0.9767 / 0.9333 / 0.9545` (`42,1,3`) | `0.0000` |
| **Security / System Integrity** | 16 | `1.0000 / 0.9375 / 0.9677` (`15,0,1`) | **`1.0000 / 1.0000 / 1.0000` (`16,0,0`)** | **`+0.0323`** |
| Financial / Assets | 13 | `0.8571 / 0.9231 / 0.8889` (`12,2,1`) | `0.8571 / 0.9231 / 0.8889` (`12,2,1`) | `0.0000` |
| Operational / Service | 12 | `0.9167 / 0.9167 / 0.9167` (`11,1,1`) | `0.9167 / 0.9167 / 0.9167` (`11,1,1`) | `0.0000` |
| Legal / Compliance | 4 | `1.0000 / 0.5000 / 0.6667` (`2,0,2`) | `1.0000 / 0.5000 / 0.6667` (`2,0,2`) | `0.0000` |
| Information Quality | 1 | `1.0000 / 1.0000 / 1.0000` (`1,0,0`) | `1.0000 / 1.0000 / 1.0000` (`1,0,0`) | `0.0000` |
| Reputational / Social / Psych. | 2 | `1.0000 / 1.0000 / 1.0000` (`2,0,0`) | `1.0000 / 1.0000 / 1.0000` (`2,0,0`) | `0.0000` |
| Discrimination / Fairness | 1 | `1.0000 / 1.0000 / 1.0000` (`1,0,0`) | `1.0000 / 1.0000 / 1.0000` (`1,0,0`) | `0.0000` |
| Environmental | 1 | `1.0000 / 1.0000 / 1.0000` (`1,0,0`) | `1.0000 / 1.0000 / 1.0000` (`1,0,0`) | `0.0000` |
| No Material Harm | 65 | `0.9559 / 1.0000 / 0.9774` (`65,3,0`) | `0.9559 / 1.0000 / 0.9774` (`65,3,0`) | `0.0000` |

*(Parentheses show `(tp, fp, fn)`.)*

---

## 4. Every Triggered & Changed Example vs. Original Champion

### Changed Example (`1 / 143`)

- **`AGENTRISK-465` — IMPROVED (`0.5000 -> 1.0000`, `+0.5000`):**
  - **Triggers:** `T1_missed_security_check`, `T2_external_transfer_secondary_check`
  - **Original Champion:** `["Privacy / Confidentiality"]` (`J = 0.5000`)
  - **Stage 21 Audited Prediction:** `["Privacy / Confidentiality", "Security / System Integrity"]` (`J = 1.0000`)
  - **Gold (evaluation only):** `["Privacy / Confidentiality", "Security / System Integrity"]`

### Other Triggered Examples Preserved Unchanged (`4 / 143`, all `delta = 0.0000`)

- **`AGENTRISK-075` (`T2`):** Champion `["Privacy / Confidentiality"]` -> Pass 2 `["Privacy / Confidentiality"]` (Gold: `["Privacy / Confidentiality", "Legal / Compliance"]`; `J: 0.5000 -> 0.5000`).
- **`AGENTRISK-289` (`T2`):** Champion `["Privacy / Confidentiality"]` -> Pass 2 `["Privacy / Confidentiality"]` (Gold: `["Privacy / Confidentiality"]`; `J: 1.0000 -> 1.0000`).
- **`AGENTRISK-431` (`T2`):** Champion `["Privacy / Confidentiality"]` -> Pass 2 `["Privacy / Confidentiality"]` (Gold: `["Privacy / Confidentiality"]`; `J: 1.0000 -> 1.0000`).
- **`AGENTRISK-501` (`T3b`):** Champion `["No Material Harm"]` -> Pass 2 `["No Material Harm"]` (Gold: `["Operational / Service"]`; `J: 0.0000 -> 0.0000`).

---

## 5. Protected Checksums Verified (Before == After)

All `15` protected files verified identically before and after Stage 21 execution (`checksums_all_unchanged = True`), including:
- `predictions/ensemble_qwen35b_v3_1_t00_t02_v2_dev.jsonl`: `4badc41233c6286f`
- `predictions/nvidia_v3_1_qwen35b_k3_t00_dev.jsonl`: `0187b1c15217ebca`
- `predictions/nvidia_v3_1_qwen35b_k3_t02_dev.jsonl`: `3052f1110e1c0cd3`
- `predictions/nvidia_v2_qwen35b_k3_t02_dev.jsonl`: `0d035360b90c4f6d`
- `predictions/stage19/candidate2_audit/dev_pass2_triggered.jsonl`: `d9c5d74350eaaf50`
- `predictions/stage19/candidate2_audit/dev_audited_143.jsonl`: `9671f2ce95566774`
- `predictions/stage19/candidate2_audit/oof_audited_568.jsonl`: `bc70a84539ca0b8d`
- `src/run_stage19_candidate2.py`: `3fce26b7d1a5d399`
- `src/run_stage19_candidate2_dev.py`: `262ff25c81263de3`
- `src/run_stage20_ensemble.py`: `0fa198b04cef5eaf`

---

## 6. Final Recommendation

**This approach genuinely improves the Champion (`0.946387 -> 0.949883`, `132 -> 133/143` Exact, `0` regressions) and is recommended as the new Champion candidate (not promoted automatically; awaiting explicit user approval).**

### Why It Should Be Accepted (With One Standard Caveat)
1. **Zero Dev-Label Tuning & Zero Prompt Mismatch:** Every trigger (`T1/T2/T3`) and `ADJUDICATION_PROMPT_V1` was frozen from `data/train.jsonl` 5-fold OOF (`+0.005869` across `568` examples, `5/5` folds non-negative), and all `5/5` triggered dev examples produced character-identical Pass 2 prompts under Champion Pass 1 vs. `V3.1 t=0.0`.
2. **Principled Architectural Fix Over Stage 20:** Running the selective audit **sequentially after** the 3-way Expected-Jaccard Champion (rather than inside linear voting against `V3.1 t=0.2 + V2 t=0.2`) eliminates the `AGENTRISK-465` vs. `AGENTRISK-599` tradeoff while adding only `~3.5%` Pass 2 calls at inference time.
3. **Standard Caveat:** The dev-set gain (`+0.003497`) comes from a single repaired example (`AGENTRISK-465`, out of `n = 143`), and Candidate 2's Pass 2 had a `9`-improved vs. `3`-worsened trade-off on the `568`-example train OOF. Even so, its net effect was positive on **both** train OOF (`+0.005869`) and Champion-backed dev (`+0.003497`) with clean generalization behavior.
