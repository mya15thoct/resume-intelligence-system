"""Gemini client: JSON output, retries, disk cache and a usage log."""
import base64
import hashlib
import json
import math
import random
import re
import threading
import time

from . import config

RETRY_STATUS = {408, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 6
TIMEOUT_S = 180

_lock = threading.Lock()
used = []  # one usage record per answer in this run, also for answers from the cache
_client = None


class LLMError(RuntimeError):
    pass


def generate_json(prompt: str, schema: dict, images: list[bytes] = (), *, task: str,
                  thinking: str = "", run: str = "") -> dict:
    """Return the model's JSON answer. Identical requests are served from the cache."""
    digest = hashlib.sha256()
    options = [f"{k}={v}" for k, v in (("thinking", thinking), ("run", run)) if v]
    for part in (config.MODEL, prompt, json.dumps(schema, sort_keys=True), *images, *options):
        data = part if isinstance(part, bytes) else part.encode("utf-8")
        digest.update(len(data).to_bytes(8, "big") + data)
    cached = config.CACHE_DIR / "llm" / f"{digest.hexdigest()}.json"
    if cached.exists():
        saved = json.loads(cached.read_text(encoding="utf-8"))
        used.append(saved["usage"])
        return saved["result"]

    parts = [{"type": "text", "text": prompt}]
    for image in images:
        data = base64.b64encode(image).decode("ascii")
        parts.append({"type": "image", "data": data, "mime_type": "image/jpeg"})
    result, usage = _with_retry(lambda: _create(parts, schema, task, thinking))
    used.append(usage)
    _write_atomic(cached, json.dumps({"result": result, "usage": usage}, ensure_ascii=False))
    return result


def embed(texts: list[str], *, query: bool = False) -> list[list[float]]:
    """Unit-length embeddings, cached per text."""
    kind = "RETRIEVAL_QUERY" if query else "RETRIEVAL_DOCUMENT"
    files = [
        config.CACHE_DIR / "embed" / (hashlib.sha256(
            "\0".join((config.EMBED_MODEL, kind, text)).encode("utf-8")).hexdigest() + ".json")
        for text in texts
    ]
    missing = [i for i, file in enumerate(files) if not file.exists()]
    for start in range(0, len(missing), 50):
        batch = missing[start:start + 50]

        def call():
            return _get_client().models.embed_content(
                model=config.EMBED_MODEL,
                contents=[texts[i] for i in batch],
                config={"task_type": kind, "output_dimensionality": 768},
            ).embeddings

        vectors = _with_retry(call)
        if len(vectors) != len(batch):
            raise LLMError(f"asked for {len(batch)} embeddings, got {len(vectors)}")
        for i, vector in zip(batch, vectors):
            length = math.sqrt(sum(x * x for x in vector.values)) or 1.0
            _write_atomic(files[i], json.dumps([x / length for x in vector.values]))
    return [json.loads(file.read_text(encoding="utf-8")) for file in files]


def _create(parts: list, schema: dict, task: str, thinking: str) -> tuple[dict, dict]:
    started = time.perf_counter()
    response = _get_client().interactions.create(
        model=config.MODEL,
        input=parts,
        response_format={"type": "text", "mime_type": "application/json", "schema": schema},
        store=False,
        **({"generation_config": {"thinking_level": thinking}} if thinking else {}),
        timeout=TIMEOUT_S,
    )
    usage = _usage(task, response, time.perf_counter() - started)
    return json.loads(response.output_text or ""), usage


def _with_retry(call):
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return call()
        except json.JSONDecodeError as error:
            reason, delay = f"the model returned invalid JSON ({error})", 1
        except LLMError:
            raise
        except Exception as error:  # the SDK raises several unrelated exception types
            reason = f"{type(error).__name__}: {error}"[:500]
            status = getattr(error, "status_code", None) or getattr(error, "code", None)
            if isinstance(status, int) and status not in RETRY_STATUS:
                raise LLMError(reason) from error
            if status == 429 and re.search(r"per ?day", str(error), re.IGNORECASE):
                raise LLMError(f"daily quota reached. {reason}") from error
            delay = _retry_delay(str(error)) or min(60, 2**attempt)
        if attempt < MAX_ATTEMPTS:
            time.sleep(delay + random.random())
    raise LLMError(f"gave up after {MAX_ATTEMPTS} attempts. {reason}")


def _write_atomic(path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f".{threading.get_ident()}.tmp")
    partial.write_text(text, encoding="utf-8")
    partial.replace(path)


def _retry_delay(message: str) -> float | None:
    match = re.search(r"retry(?:Delay)?\W+(?:in\W+)?(\d+(?:\.\d+)?)\s*s", message, re.IGNORECASE)
    return min(90.0, float(match.group(1))) if match else None


def _get_client():
    global _client
    with _lock:
        if _client is None:
            if not config.API_KEY:
                raise LLMError("GEMINI_API_KEY is missing. Copy .env.example to .env and fill it in.")
            from google import genai

            _client = genai.Client(
                api_key=config.API_KEY, http_options={"retry_options": {"attempts": 1}}
            )
        return _client


def _usage(task: str, response, seconds: float) -> dict:
    usage = getattr(response, "usage", None)
    record = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "task": task,
        "model": config.MODEL,
        "seconds": round(seconds, 2),  # the successful call only, without rate limit waits
        "input_tokens": getattr(usage, "total_input_tokens", None),
        "output_tokens": getattr(usage, "total_output_tokens", None),
        "thought_tokens": getattr(usage, "total_thought_tokens", None),
    }
    with _lock:
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with open(config.CACHE_DIR / "usage.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")
    return record
