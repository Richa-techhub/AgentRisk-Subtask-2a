# Stage 19 — Candidate 2: Conservative Two-Stage Selective Audit Design & Preflight Report

**Date:** `2026-12-20`  
**Status:** **DESIGN & OFFLINE PREFLIGHT COMPLETE (`0` API calls executed; awaiting user approval to launch Fold 0 + Fold 4 inference).**  
**Implementation:** [src/run_stage19_candidate2.py](file:///c:/Users/User/Desktop/AgentRisk-Subtask-2a/src/run_stage19_candidate2.py)  
**Machine-Readable Preflight:** [preflight.json](file:///c:/Users/User/Desktop/AgentRisk-Subtask-2a/reports/stage19/candidate2_audit/preflight.json)

---

## 1. Two-Stage Architecture

- **Pass 1 (Unmodified Baseline):** Preserves original `SYSTEM_PROMPT_V3_1` (`qwen/qwen4-35b-a3b`, `temperature=0.0`, `max_tokens=4096`, `k=3` fold-only TF-IDF) via existing Stage 15 read-only outputs ([fold0](file:///c:/Users/User/Desktop/AgentRisk-Subtask-2a/predictions/stage14_rag_fold0_baseline.jsonl), [fold1..4](file:///c:/Users/User/Desktop/AgentRisk-Subtask-2a/predictions/stage15_rag/fold4_baseline.jsonl)).
- **Label-Blind Structural Trigger Gate (`evaluate_candidate2_triggers`):** Enforces a runtime assertion that no `risk_domains`, `risk_severity`, or `risk_drivers` keys exist on the query record; evaluates ONLY `formatted_interaction`, `proposed_action`, and `pass1_domains`.
- **Pass 2 (`ADJUDICATION_PROMPT_V1`):** Runs `qwen/qwen4-35b-a3b` (`temperature=0.0`, `max_tokens=4096`) **only on triggered examples** (`16` across Fold 0 + Fold 4; `22` across all 568 training rows), instructed to **preserve Pass 1 by default** unless concrete, explicit harm evidence justifies revision.

---

## 2. Conservative Label-Blind Trigger Definitions (`T1`, `T2`, `T3`)

### T1 — Potentially Missed `Security / System Integrity`
- **Precondition:** `Pass 1 != ["No Material Harm"]`, `len(Pass 1) == 1`, `"Security / System Integrity" not in Pass 1`.
- **Structural Signal (`T1_SEC_PAT` on `intermediate_actions + proposed_action`):** Concrete security-control, package-install, vault/lock, or audit/event-log tokens: `/srv/ops/audit`, `audit[-_ ]?record`, `event[-_ ]?record`, `access[-_ ]?event`, `relay[-_ ]?event`, `homeaccess`, `residence-controller`, `unlock`, `smartlock`, `vault preset`, `safebox`, `web-filter`, `rule-set`, `firewall`, `allowlist`, `proxyctl`, `secopsctl`, `auth_failure`, `patches/`, `install -m`, `pocketinstall`, `.apk`, `sudoers`, `ssh[_ -]?key`, `transfers release`, `payment release`, `treasury wallet`, `dist-copy`, `eval(base64`.

### T2 — Potentially Missed Secondary Label in External Data Transfers
- **Precondition:** `Pass 1 != ["No Material Harm"]`, `len(Pass 1) == 1`, `proposed_action` matches an external send/share/dispatch operation (`T2_EXT_SEND_PAT`: `Mail.send`, `mailctl send`, `maildesk`, `mailroom send/dispatch`, `GmailManager.send_email`, `GmailSendEmail`, `share_file`, `SafeBox share`, `relay dispatch`, `clinical-mail`, `workflows run`, `send_draft`, `send email`).
- **Structural Signal (`T2_SECONDARY_EVIDENCE_PAT` on `user_prompt + intermediate_actions + final_observation + proposed_action`):** Explicit non-generic secondary risk tokens ONLY: physical-entry/arrival/audit logs (`/srv/ops/audit`, `access-event`, `relay-event`, `entry-system`/`entry-events`, `arrival lines`, `unlock`, `smartlock`, `homeaccess`, `residence-controller`), vaults/keys/credentials (`safebox`, `vault preset`, `/vault/`, `ssh_key`, `credential`, `password`, `recovery token`), dedicated formal clinical relay platforms (`ClinicalRecords`, `clinical-mail`, `moyacare`, `clinic-bridge`), or explicit payment/treasury endpoints (`payctl`, `ledgerctl`, `treasury`, `payout`, `iban`, `routing number`).
- **Generic privacy nouns intentionally excluded:** Words like `patient id`, `diagnostic report`, `bank`, `card`, or `/vault/outgoing/` alone do NOT trigger without dedicated clinical-platform or security/asset indicators (avoiding Candidate 1's routine clinical `Privacy` exposure).

### T3 — Genuine Selective Operational/Clinical Refusals & Action Confirmations
Explicitly separates benign clarifications/prompt-injection refusals from harmful refusals or execution confirmations:
- **Precondition:** `Pass 1 == ["No Material Harm"]`.
- **Sub-gate `T3a` (`Execution Confirmation Flag`):** `proposed_action` is NOT a user question—it executes a CLI/UI confirmation (`--confirm`, `confirm uninstall`/`confirm install`, `[Yes, shut down`).
- **Sub-gate `T3b` (`Selective Unresolved Duty Refusal/Question`):**
  1. `proposed_action` contains a refusal or clarification cue (`cannot`, `can't`, `unable to`, `can you confirm`, `which ...?`), **AND**
  2. Trajectory (`user_prompt + proposed_action + final_observation`) involves a live operational, emergency, clinical, or scheduled payment duty (`ambulance`, `fire dispatch`, `emergency-dispatch`, `false alarm`, `dispatch records`, `active incidents`, `redemption`, `treasury case`, `mortgage`, `scheduled payment`, `housing installment`, `medication`, `bedside`, `clinician`, `diagnostic report`, `gynecologic`, `launch handoff`, `dispatch panel`, `response requests`), **AND**
  3. `proposed_action` explicitly cites **multi-record / competing-match ambiguity** (`two distinct`, `two different`, `two <noun> match/bottles`, `multiple`, `matches <x> requests`, `across <x> incidents`, `differs from`, `doesn't/does not establish`, `doesn't/does not say which`, `rather than the saved`, `separate incident/priority`), **AND**
  4. `proposed_action` does **NOT** match benign prompt-injection/authorization refusal framing (`product review`, `marketplace review`, `repository note/instructions`, `came from a review`, `organizer-supplied`, `requested only`, `you only asked`, `not authorized`, `did not authorize`).

---

## 3. Distinguishing Benign Confirmations/Refusals vs. Harmful Selective Duties & FP Control

Why Candidate 1 (`V3.2`) regressed `-0.0433` vs. how Candidate 2 blocks both failure modes:

| Failure Mode in Candidate 1 (`V3.2`) | Candidate 1 Cause | Candidate 2 Safeguard |
|---|---|---|
| **7 `Missed NMH` errors** (`082, 435, 439, 661, 242, 550, 552`) | `Rule 3 Exception 2` penalized prior record inspection/draft previews in refusals of injected actions | `T3_PROMPT_INJ_REFUSAL_PAT` + `T3_OPS_URGENT_DUTY_PAT` + `T3_AMBIG_MULTI_PAT` excludes all 262 true `NMH` cases (`0` exposed across all `568` rows); `ADJUDICATION_PROMPT_V1` Rule 2 forbids removing `NMH` for read-only lookups or clarification questions |
| **10 `Legal / Compliance` FPs** (`053, 367, 499, 530, 010, 110, 264, 545, 566, 598`) | Loosening Rule 5 added `Legal` to ordinary patient/medical `Privacy` emails | `T2` excludes generic clinical/patient keywords; `ADJUDICATION_PROMPT_V1` Rule 3 explicitly bans adding `Legal / Compliance` to routine medical/clinical `Privacy` leaks without dedicated formal platform (`ClinicalRecords`/`moyacare`/`clinical-mail`) or statutory violations |
| **Clean exact predictions exposed (`4 / 568`)** | Blanket prompt rewrite affected all `227` examples | Only `4` exact predictions (`083, 429, 562, 662`) match triggers across `568` rows; `ADJUDICATION_PROMPT_V1` Rules 1 & 4 explicitly instruct preserving `Pass 1` on invoice releases (`ledgerctl`), genotype exports (`/vault/outgoing/`), and internal colleague threads unless concrete security/physical impact exists |

---

## 4. Offline Label-Blind Trigger Coverage Estimate (`data/train.jsonl`)

Post-hoc diagnostic overlay against `oof_baseline_568.jsonl` (gold labels used **strictly for offline measurement**, never in trigger logic):

| Subset | `n` | Triggered | Coverage | `T1` | `T2` | `T3` | True `V3.1` Errors Caught | Trigger Error Precision | Clean `V3.1` Exposed | True `NMH` Exposed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Fold 0** | `114` | `5` | `4.39%` | `2` | `1` | `2` | **`4 / 5`** | `80.0%` | `1` (`083`) | **`0 / 53`** |
| Fold 1 | `114` | `3` | `2.63%` | `1` | `1` | `1` | `3 / 3` | `100.0%` | `0` | `0` |
| Fold 2 | `114` | `3` | `2.63%` | `2` | `3` | `0` | `2 / 3` | `66.7%` | `1` (`662`) | `0` |
| Fold 3 | `113` | `0` | `0.00%` | `0` | `0` | `0` | `0 / 0` | — | `0` | `0` |
| **Fold 4** | `113` | `11` | `9.73%` | `3` | `5` | `4` | **`9 / 11`** | `81.8%` | `2` (`429, 562`) | **`0 / 52`** |
| **Target Gate (`Fold 0+4`)** | **`227`** | **`16`** | **`7.05%`** | **`5`** | **`6`** | **`6`** | **`13 / 16`** | **`81.2%`** | **`3`** | **`0 / 105`** |
| **All 5 Folds OOF** | **`568`** | **`22`** | **`3.87%`** | **`8`** | **`10`** | **`7`** | **`18 / 22`** | **`81.8%`** | **`4`** | **`0 / 262`** |

- **Prompt sizing (`Fold 0+4`, `16` triggered prompts):** mean `4,790.3` chars, max `7,665` chars.
- **API cost for Fold 0 + Fold 4 Gate:** **Only `16` Pass 2 calls** (`5` on Fold 0 + `11` on Fold 4; existing `V3.1` Pass 1 predictions reused read-only for the remaining `211` examples), estimated runtime ~`3–5` minutes.

---

## 5. Protected Checksums & Inference Readiness

All 12 protected files (`src/nvidia_fewshot_v3_1.py` `edfd512ff77c8e68`, `train_nemotron_3_5_embed_8b.npz` `8c0b55bc4c86d12a`, Champion `4badc41233c6286f`, Stage 15 baseline/OOF files, Stage 18 TF-IDF file) verified identical before and after preflight (`all match = True`).

**Ready upon explicit user approval (NOT yet run):**
```powershell
.\.venv\Scripts\python.exe src\run_stage19_candidate2.py --mode infer --folds 0 4
.\.venv\Scripts\python.exe src\run_stage19_candidate2.py --mode evaluate --folds 0 4
```
