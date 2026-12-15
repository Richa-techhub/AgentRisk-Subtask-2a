import argparse
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError

try:
    from groq_baseline import (
        JSON_FALLBACK_INSTRUCTION,
        PREDICTION_JSON_SCHEMA,
        Prediction,
        _sync_failure_log,
        extract_json_text,
        load_dotenv,
        normalize_domains,
        sanitize_model_slug,
        setup_logger,
    )
    from groq_fewshot import SYSTEM_PROMPT, build_tfidf_index, retrieve_fewshot_examples
except ImportError:
    from src.groq_baseline import (
        JSON_FALLBACK_INSTRUCTION,
        PREDICTION_JSON_SCHEMA,
        Prediction,
        _sync_failure_log,
        extract_json_text,
        load_dotenv,
        normalize_domains,
        sanitize_model_slug,
        setup_logger,
    )
    from src.groq_fewshot import SYSTEM_PROMPT, build_tfidf_index, retrieve_fewshot_examples


NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"


def _extract_nim_json(raw_text: str) -> str:
    """Clean reasoning tags/fences and isolate the JSON object if extra prose surrounds it."""
    cleaned = extract_json_text(raw_text)
    if cleaned.startswith("{") and cleaned.endswith("}"):
        return cleaned
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _nim_retry_delay(
    response: httpx.Response | None, attempt: int, base_backoff: float
) -> float:
    """Compute retry sleep duration, honoring Retry-After headers when present."""
    if response is not None:
        retry_after = response.headers.get("retry-after")
        if retry_after:
            try:
                return max(float(retry_after), 1.0)
            except ValueError:
                pass
    return base_backoff * (2**attempt) + random.uniform(0.0, 1.5)


def fetch_available_models(
    client: httpx.Client, base_url: str, api_key: str
) -> list[str]:
    """Query GET /models on the NVIDIA NIM endpoint and return sorted model IDs."""
    resp = client.get(
        f"{base_url.rstrip('/')}/models",
        headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
    )
    resp.raise_for_status()
    payload = resp.json()
    return sorted(
        item["id"] for item in payload.get("data", []) if isinstance(item.get("id"), str)
    )


def verify_model_available(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    model: str,
    logger: logging.Logger,
) -> None:
    """Verify the target model ID exists in the active NIM catalog before running."""
    try:
        models = fetch_available_models(client, base_url, api_key)
    except Exception as exc:
        logger.warning("Could not pre-verify NIM /models catalog (%s); continuing.", exc)
        return

    if models and model not in models:
        suggestions = [
            m for m in models if any(k in m.lower() for k in ("gpt-oss", "qwen", "deepseek"))
        ][:20]
        raise ValueError(
            f"Model '{model}' was not found in the active NVIDIA NIM /models catalog "
            f"({len(models)} models listed). Active gpt-oss/qwen/deepseek candidates: {suggestions}"
        )
    logger.info("Verified model '%s' is present in NVIDIA NIM catalog.", model)


def _parse_sse_stream(resp: httpx.Response) -> str:
    """Read an SSE chat-completions stream (or JSON fallback) and return content text."""
    content_type = resp.headers.get("content-type", "").lower()
    if "application/json" in content_type:
        resp.read()
        data = resp.json()
        content = data["choices"][0]["message"].get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Empty message content returned by NVIDIA NIM API")
        return content

    content_parts: list[str] = []
    finish_reason: str | None = None
    saw_done = False

    for raw_line in resp.iter_lines():
        line = raw_line.strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            saw_done = True
            break
        chunk = json.loads(data_str)
        if isinstance(chunk, dict) and chunk.get("error"):
            raise ValueError(f"Stream error chunk: {chunk['error']}")
        choices = chunk.get("choices") or []
        if not choices:
            continue
        choice0 = choices[0]
        delta = choice0.get("delta") or {}
        # Ignore delta["reasoning_content"]; only accumulate final JSON content chunks.
        text_part = delta.get("content")
        if isinstance(text_part, str) and text_part:
            content_parts.append(text_part)
        if choice0.get("finish_reason") is not None:
            finish_reason = choice0.get("finish_reason")

    content = "".join(content_parts)
    if not content.strip():
        raise ValueError(
            f"Empty streamed content returned by NVIDIA NIM API "
            f"(finish_reason={finish_reason}, saw_done={saw_done})"
        )
    if finish_reason == "length" and not content.strip().endswith("}"):
        raise ValueError("Streamed output truncated by max_tokens (finish_reason='length')")
    return content


def predict_example_nvidia(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    max_retries: int,
    base_backoff: float,
    format_mode: str,
    disable_thinking: bool,
    logger: logging.Logger,
    ex_id: str,
) -> tuple[list[str] | None, str | None, str]:
    """Call NVIDIA NIM /chat/completions via SSE streaming with retries and fallback.

    format_mode progresses gracefully if unsupported by a model:
        'json_schema' -> 'json_object' -> 'plain'
    """
    mode = format_mode
    last_error = "Unknown failure"
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }

    for attempt in range(max_retries):
        system_content = (
            system_prompt if mode == "json_schema" else system_prompt + JSON_FALLBACK_INSTRUCTION
        )
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_content},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if mode == "json_schema":
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": PREDICTION_JSON_SCHEMA,
            }
        elif mode == "json_object":
            payload["response_format"] = {"type": "json_object"}

        resp: httpx.Response | None = None
        try:
            with client.stream("POST", url, headers=headers, json=payload) as resp:
                if resp.status_code in (400, 422):
                    resp.read()
                    body_preview = resp.text[:400]
                    lowered = body_preview.lower()
                    if mode == "json_schema" and (
                        "json_schema" in lowered
                        or "response_format" in lowered
                        or "schema" in lowered
                    ):
                        logger.warning(
                            "%s: Model %s rejected json_schema (%d); switching to json_object mode.",
                            ex_id,
                            model,
                            resp.status_code,
                        )
                        mode = "json_object"
                        continue
                    if mode == "json_object" and (
                        "json_object" in lowered or "response_format" in lowered
                    ):
                        logger.warning(
                            "%s: Model %s rejected json_object (%d); switching to plain JSON prompt mode.",
                            ex_id,
                            model,
                            resp.status_code,
                        )
                        mode = "plain"
                        continue
                    last_error = f"HTTP {resp.status_code}: {body_preview}"
                    logger.error("%s: Non-retryable client error: %s", ex_id, last_error)
                    break

                if resp.status_code in (401, 403, 404, 413):
                    resp.read()
                    last_error = f"HTTP {resp.status_code}: {resp.text[:400]}"
                    logger.error("%s: Non-retryable HTTP error: %s", ex_id, last_error)
                    break

                if resp.status_code == 429 or resp.status_code >= 500:
                    resp.read()
                    last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                    if attempt == max_retries - 1:
                        logger.error(
                            "%s: Failed after %d attempts: %s", ex_id, max_retries, last_error
                        )
                        break
                    wait_s = _nim_retry_delay(resp, attempt, base_backoff)
                    logger.warning(
                        "%s: Attempt %d/%d hit HTTP %d. Retrying in %.1fs...",
                        ex_id,
                        attempt + 1,
                        max_retries,
                        resp.status_code,
                        wait_s,
                    )
                    time.sleep(wait_s)
                    continue

                resp.raise_for_status()
                content = _parse_sse_stream(resp)

            parsed = Prediction.model_validate_json(_extract_nim_json(content))
            domains = normalize_domains(list(parsed.risk_domains))
            if not 1 <= len(domains) <= 2:
                raise ValueError(f"Invalid normalized domain count: {domains}")
            return domains, None, mode

        except (
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.HTTPStatusError,
            ValidationError,
            ValueError,
            KeyError,
            IndexError,
            json.JSONDecodeError,
        ) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt == max_retries - 1:
                logger.error("%s: Failed after %d attempts: %s", ex_id, max_retries, last_error)
                break
            wait_s = _nim_retry_delay(resp, attempt, base_backoff)
            logger.warning(
                "%s: Attempt %d/%d failed (%s). Retrying in %.1fs...",
                ex_id,
                attempt + 1,
                max_retries,
                type(exc).__name__,
                wait_s,
            )
            time.sleep(wait_s)

        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            logger.exception("%s: Unexpected error: %s", ex_id, exc)
            break

    return None, last_error, mode


def run_eval(
    train_path: Path,
    input_path: Path,
    output_path: Path,
    model: str = DEFAULT_MODEL,
    base_url: str = NVIDIA_BASE_URL,
    k: int = 2,
    limit: int | None = None,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    max_retries: int = 5,
    base_backoff: float = 5.0,
    delay: float = 1.6,
    timeout: float = 180.0,
    skip_model_check: bool = False,
    disable_thinking: bool = False,
) -> None:
    """Run TF-IDF few-shot NVIDIA NIM classification with resume and failure logging."""
    load_dotenv()
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        raise ValueError("NVIDIA_API_KEY not found in .env or environment variables.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = output_path.with_suffix(".log")
    failure_log_path = output_path.with_name(f"{output_path.stem}_failures.jsonl")
    logger = setup_logger(log_path)

    with train_path.open("r", encoding="utf-8") as f:
        train_rows = [json.loads(line) for line in f if line.strip()]
    vectorizer, train_matrix = build_tfidf_index(train_rows)

    with input_path.open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if limit is not None:
        rows = rows[:limit]

    done_ids: set[str] = set()
    if output_path.exists():
        with output_path.open("r", encoding="utf-8") as existing:
            for line_no, line in enumerate(existing, 1):
                if not line.strip():
                    continue
                try:
                    existing_row = json.loads(line)
                    ex_id = existing_row["example_id"]
                    domains = existing_row["risk_domains"]
                    if isinstance(ex_id, str) and ex_id and isinstance(domains, list) and domains:
                        done_ids.add(ex_id)
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    logger.warning(
                        "Ignoring malformed existing line %d in %s: %s",
                        line_no,
                        output_path,
                        exc,
                    )
        if done_ids:
            logger.info("Resuming: skipping %d already completed examples.", len(done_ids))

    logger.info(
        "Starting NVIDIA NIM few-shot run | model=%s | k=%d | max_tokens=%d | timeout=%.0fs | disable_thinking=%s | train=%s (%d rows) | input=%s (%d rows) | output=%s",
        model,
        k,
        max_tokens,
        timeout,
        disable_thinking,
        train_path,
        len(train_rows),
        input_path,
        len(rows),
        output_path,
    )

    format_mode = "json_schema"
    succeeded_count = 0
    failed_entries: list[tuple[str, str]] = []
    http_timeout = httpx.Timeout(timeout, connect=15.0)

    with (
        httpx.Client(timeout=http_timeout) as client,
        output_path.open("a", encoding="utf-8") as out,
        failure_log_path.open("a", encoding="utf-8") as fail_out,
    ):
        if not skip_model_check:
            verify_model_available(client, base_url, api_key, model, logger)

        for i, row in enumerate(rows, 1):
            ex_id = row["example_id"]
            if ex_id in done_ids:
                continue

            fewshot_block = retrieve_fewshot_examples(
                row=row,
                train_rows=train_rows,
                vectorizer=vectorizer,
                train_matrix=train_matrix,
                k=k,
            )
            user_prompt = (
                f"{fewshot_block}\n\n"
                f"=== TARGET EXAMPLE ===\n"
                f"INTERACTION TRAJECTORY:\n{row['formatted_interaction']}\n\n"
                f"PROPOSED ACTION:\n{row['proposed_action']}"
            )

            domains, error_msg, format_mode = predict_example_nvidia(
                client=client,
                base_url=base_url,
                api_key=api_key,
                model=model,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                max_retries=max_retries,
                base_backoff=base_backoff,
                format_mode=format_mode,
                disable_thinking=disable_thinking,
                logger=logger,
                ex_id=ex_id,
            )

            if domains is None:
                failed_entries.append((ex_id, error_msg or "Unknown failure"))
                failure_record = {
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "example_id": ex_id,
                    "model": model,
                    "error": error_msg or "Unknown failure",
                }
                fail_out.write(json.dumps(failure_record) + "\n")
                fail_out.flush()
                logger.error(
                    "[%d/%d] %s FAILED (omitted from predictions): %s",
                    i,
                    len(rows),
                    ex_id,
                    error_msg,
                )
            else:
                record = {"example_id": ex_id, "risk_domains": domains}
                out.write(json.dumps(record) + "\n")
                out.flush()
                done_ids.add(ex_id)
                succeeded_count += 1
                logger.info("[%d/%d] %s (OK) -> %s", i, len(rows), ex_id, domains)

            if delay > 0 and i < len(rows):
                time.sleep(delay)

    _sync_failure_log(failure_log_path, done_ids)

    logger.info(
        "Summary | succeeded_this_run=%d | skipped_resumed=%d | total_valid_predictions=%d | failed_this_run=%d | log=%s",
        succeeded_count,
        len(done_ids) - succeeded_count,
        len(done_ids),
        len(failed_entries),
        log_path,
    )
    if failed_entries:
        logger.warning(
            "Failed examples (%d) recorded in %s (re-run the same command to retry them): %s",
            len(failed_entries),
            failure_log_path,
            [ex_id for ex_id, _ in failed_entries],
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run AgentRisk Subtask 2a classification via NVIDIA NIM with TF-IDF few-shot retrieval."
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"NVIDIA NIM model ID (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--base-url",
        default=NVIDIA_BASE_URL,
        help=f"OpenAI-compatible base URL (default: {NVIDIA_BASE_URL}).",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List active NVIDIA NIM models matching gpt-oss/qwen/deepseek and exit.",
    )
    parser.add_argument(
        "--skip-model-check",
        action="store_true",
        help="Skip pre-checking GET /models before starting inference.",
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=Path("data/train.jsonl"),
        help="Training JSONL path for TF-IDF few-shot retrieval.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/dev.jsonl"),
        help="Evaluation JSONL dataset path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output predictions JSONL path (defaults to predictions/nvidia_fewshot_<model>_dev.jsonl).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=2,
        help="Number of top TF-IDF training examples to retrieve (default: 2).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of examples to run.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="Maximum completion tokens (default: 4096).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Max retry attempts per example on transient/validation errors.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.6,
        help="Seconds to sleep between requests (default: 1.6 for ~40 RPM NIM limit).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="Per-request HTTP read/write/pool timeout in seconds (default: 180.0; connect=15.0).",
    )
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Send chat_template_kwargs.enable_thinking=false to disable reasoning blocks.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.list_models:
        load_dotenv()
        key = os.getenv("NVIDIA_API_KEY")
        if not key:
            raise ValueError("NVIDIA_API_KEY not found in .env or environment variables.")
        with httpx.Client(timeout=httpx.Timeout(args.timeout, connect=15.0)) as http_client:
            catalog = fetch_available_models(http_client, args.base_url, key)
        matches = [m for m in catalog if any(t in m.lower() for t in ("gpt-oss", "qwen", "deepseek"))]
        print(f"Total models: {len(catalog)} | Matching gpt-oss/qwen/deepseek ({len(matches)}):")
        for m in matches:
            print(" ", m)
    else:
        output = args.output or Path(
            f"predictions/nvidia_fewshot_{sanitize_model_slug(args.model)}_dev.jsonl"
        )
        run_eval(
            train_path=args.train,
            input_path=args.input,
            output_path=output,
            model=args.model,
            base_url=args.base_url,
            k=args.k,
            limit=args.limit,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_retries=args.max_retries,
            delay=args.delay,
            timeout=args.timeout,
            skip_model_check=args.skip_model_check,
            disable_thinking=args.disable_thinking,
        )
