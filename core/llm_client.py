"""The local LLM (a llama.cpp GGUF): `chat()` for every model call.

With MODEL_SERVER_URL set the call goes to the models container; otherwise the model runs in-process.
"""

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from dotenv import load_dotenv

from core import model_client

load_dotenv()

DEFAULT_LOCAL_MODEL = "Qwen2.5-7B-Instruct-Q4_K_M.gguf"

_LOCAL_LLAMA_MODEL: Any = None
_LOCAL_LLAMA_MODEL_PATH: Optional[str] = None
# One llama.cpp context is not thread-safe: concurrent questions and uploads take turns.
_LOCAL_LLAMA_LOCK = threading.Lock()


def _resolve_local_model_path(name: Optional[str] = None) -> str:
    """A GGUF path as given, or by file name in models/."""
    candidate = Path(name or os.getenv("LLM_MODEL") or DEFAULT_LOCAL_MODEL)
    for path in (candidate, Path(__file__).parent.parent / "models" / candidate.name):
        if path.is_file():
            return str(path.resolve())
    raise FileNotFoundError(f"Local GGUF model '{candidate}' not found; run scripts/download_models.py.")


def _cgroup_cpu_limit() -> Optional[float]:
    """The container's CPU limit (cgroup v2, then v1); os.cpu_count() reports the host's CPUs."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        return None if quota == "max" else int(quota) / int(period)
    except (OSError, ValueError):
        pass
    try:
        quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        return quota / period if quota > 0 else None
    except (OSError, ValueError):
        return None


def default_thread_count() -> int:
    """Threads when LOCAL_LLM_N_THREADS is unset: the container's CPUs, else physical cores minus one."""
    limit = _cgroup_cpu_limit()
    if limit:
        return max(1, int(limit))
    return max(1, (os.cpu_count() or 4) // 2 - 1)


def _get_local_llama_client(model_path: Optional[str] = None) -> Any:
    """Load the model once and cache it; falls back to CPU if GPU loading fails."""
    global _LOCAL_LLAMA_MODEL, _LOCAL_LLAMA_MODEL_PATH

    resolved_path = _resolve_local_model_path(model_path)
    if _LOCAL_LLAMA_MODEL is not None and _LOCAL_LLAMA_MODEL_PATH == resolved_path:
        return _LOCAL_LLAMA_MODEL

    from llama_cpp import Llama
    from core.device_utils import get_llama_gpu_layers

    threads = os.getenv("LOCAL_LLM_N_THREADS")
    kwargs: Dict[str, Any] = {
        "model_path": resolved_path,
        "n_ctx": int(os.getenv("LOCAL_LLM_N_CTX") or 8192),
        "n_threads": int(threads) if threads and threads.isdigit() else default_thread_count(),
        "verbose": False,
    }
    n_gpu_layers = get_llama_gpu_layers()
    if n_gpu_layers != 0:
        try:
            _LOCAL_LLAMA_MODEL = Llama(**kwargs, n_gpu_layers=n_gpu_layers)
            _LOCAL_LLAMA_MODEL_PATH = resolved_path
            print(f"[LOCAL LLM] Loaded on GPU (n_gpu_layers={n_gpu_layers}): {resolved_path}")
            return _LOCAL_LLAMA_MODEL
        except Exception as exc:
            print(f"[LOCAL LLM] GPU load failed ({exc}); using the CPU.")

    print(f"[LOCAL LLM] Initializing Llama model in CPU mode from: {resolved_path} (n_ctx={kwargs['n_ctx']})")
    _LOCAL_LLAMA_MODEL = Llama(**kwargs, n_gpu_layers=0)
    _LOCAL_LLAMA_MODEL_PATH = resolved_path
    return _LOCAL_LLAMA_MODEL


def warm_up_local_model() -> None:
    """Load the model now so the first question is not a cold start (the models container loads its own)."""
    if model_client.model_server_url():
        return
    with _LOCAL_LLAMA_LOCK:
        _get_local_llama_client()


def local_model_loaded() -> bool:
    if model_client.model_server_url():
        return model_client.model_loaded()
    return _LOCAL_LLAMA_MODEL is not None


_GRAMMAR_CACHE: Dict[str, Any] = {}

# Grammar key order: the relation is decided before the object is named (alphabetical order made
# the model pick a relation to fit a name it had already written).
_EXTRACTION_PROP_ORDER = ["relation", "subject_label", "subject_name", "object_label", "object_name", "properties"]


def _get_grammar(schema: Dict[str, Any], prop_order: Optional[List[str]] = None) -> Any:
    """A JSON schema compiled to a GBNF grammar (cached), or None if it cannot be compiled."""
    order = prop_order or _EXTRACTION_PROP_ORDER
    key = json.dumps({"schema": schema, "order": order}, sort_keys=True)
    if key in _GRAMMAR_CACHE:
        return _GRAMMAR_CACHE[key]

    grammar = None
    schema_json = json.dumps(schema, sort_keys=True)
    try:
        from llama_cpp import LlamaGrammar
        from llama_cpp.llama_grammar import json_schema_to_gbnf
        grammar = LlamaGrammar.from_string(json_schema_to_gbnf(schema_json, prop_order=order), verbose=False)
    except Exception as exc:
        print(f"[LOCAL LLM] prop_order grammar unavailable ({exc}); trying default order.")
        try:
            from llama_cpp import LlamaGrammar
            grammar = LlamaGrammar.from_json_schema(schema_json, verbose=False)
        except Exception as exc2:
            print(f"[LOCAL LLM] Could not compile JSON grammar ({exc2}); sampling unconstrained.")

    _GRAMMAR_CACHE[key] = grammar
    return grammar


def _call_local(
    model: str,
    messages: List[Dict[str, str]],
    system: Optional[str] = None,
    json_schema: Optional[Dict[str, Any]] = None,
    repeat_penalty: float = 1.1,
) -> str:
    """One model call, here or in the models container; one at a time per model."""
    if model_client.model_server_url():
        return model_client.chat(messages, system, json_schema, repeat_penalty)
    with _LOCAL_LLAMA_LOCK:
        llm, kwargs = _local_request(model, messages, system, json_schema, repeat_penalty)
        choices = llm.create_chat_completion(**kwargs).get("choices", [])
    if choices and "message" in choices[0]:
        # A reasoning model (Qwen3) emits <think>...</think> even with thinking off.
        return _REASONING_TAGS.sub("", choices[0]["message"].get("content", "") or "").strip()
    return ""


def _stream_local(
    model: str,
    messages: List[Dict[str, str]],
    system: Optional[str] = None,
    repeat_penalty: float = 1.0,
) -> Iterator[str]:
    """The reply in pieces as it is written. The lock is held until the reply ends or the reader stops."""
    if model_client.model_server_url():
        yield from model_client.stream(messages, system, repeat_penalty)
        return
    with _LOCAL_LLAMA_LOCK:
        llm, kwargs = _local_request(model, messages, system=system, repeat_penalty=repeat_penalty)
        # ponytail: Qwen3's <think> tags are not stripped from a stream; the default model (Qwen2.5) emits none.
        for chunk in llm.create_chat_completion(stream=True, **kwargs):
            piece = ((chunk.get("choices") or [{}])[0].get("delta") or {}).get("content")
            if piece:
                yield piece


def _local_request(
    model: str,
    messages: List[Dict[str, str]],
    system: Optional[str] = None,
    json_schema: Optional[Dict[str, Any]] = None,
    repeat_penalty: float = 1.1,
) -> Tuple[Any, Dict[str, Any]]:
    """The model and the create_chat_completion arguments; json_schema constrains decoding."""
    llm = _get_local_llama_client(model)

    formatted = ([{"role": "system", "content": system}] if system else []) + [
        {"role": m.get("role", "user"), "content": m.get("content", "")} for m in messages]
    # Qwen3 thinks by default; its soft switch turns that off.
    if "qwen3" in os.path.basename(str(model)).lower() and formatted and formatted[-1]["role"] == "user":
        formatted[-1]["content"] += " /no_think"

    # The reply gets whatever context the prompt leaves, so a long prompt shortens the reply
    # instead of failing.
    max_tokens = int(os.getenv("LOCAL_LLM_MAX_TOKENS") or 4096)
    try:
        prompt_tokens = sum(len(llm.tokenize(m["content"].encode("utf-8"))) for m in formatted)
        max_tokens = max(256, min(max_tokens, int(llm.n_ctx()) - prompt_tokens - 64))
    except Exception:
        pass

    kwargs: Dict[str, Any] = {
        "messages": formatted,
        "max_tokens": max_tokens,
        # Greedy by default: the same chunk yields the same facts on every build.
        "temperature": float(os.getenv("LOCAL_LLM_TEMPERATURE") or 0.0),
        "repeat_penalty": repeat_penalty,
    }
    if json_schema and (os.getenv("LOCAL_LLM_JSON_GRAMMAR") or "true").strip().lower() in ("1", "true", "yes"):
        grammar = _get_grammar(json_schema)
        if grammar is not None:
            kwargs["grammar"] = grammar
    return llm, kwargs


# --- Tolerant JSON parsing: replies may carry reasoning, fences, prose or be cut off ---

_REASONING_PREFIX = re.compile(r"^\s*(?:<?thought>?|<?think>?|model|assistant)\s*\n", re.IGNORECASE)
_REASONING_TAGS = re.compile(r"<(thought|think|reasoning)>.*?</\1>", re.DOTALL | re.IGNORECASE)


def strip_model_preamble(text: str) -> str:
    """Remove reasoning channels and markdown fences from a model reply."""
    cleaned = _REASONING_TAGS.sub("", (text or "").strip()).strip()
    cleaned = _REASONING_PREFIX.sub("", cleaned).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    return re.sub(r"\s*```$", "", cleaned).strip()


def _salvage_objects(fragment: str) -> List[Any]:
    """Every complete top-level {...} object in a possibly truncated text (braces in strings ignored)."""
    objects: List[Any] = []
    depth, start, in_string, escaped = 0, -1, False, False
    for i, ch in enumerate(fragment):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                try:
                    objects.append(json.loads(fragment[start:i + 1]))
                except json.JSONDecodeError:
                    pass
                start = -1
            elif depth < 0:
                depth = 0
    return objects


def parse_json_list(text: str) -> List[Any]:
    """A list of JSON objects from a model reply; [] when nothing parses."""
    cleaned = strip_model_preamble(text)
    if not cleaned:
        return []
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            return [parsed]
    except json.JSONDecodeError:
        pass
    # The answer follows any reasoning, so the last array start ('[' then '{') is tried first.
    for match in reversed(list(re.finditer(r"\[\s*\{", cleaned))):
        objects = _salvage_objects(cleaned[match.start():])
        if objects:
            return objects
    return _salvage_objects(cleaned)


def parse_json_object(text: str) -> Optional[Dict[str, Any]]:
    """A single JSON object from a model reply; None when absent."""
    cleaned = strip_model_preamble(text)
    if not cleaned or cleaned.strip().lower() == "null":
        return None
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    return next((obj for obj in _salvage_objects(cleaned) if isinstance(obj, dict)), None)


def _repeat_penalty_for(task: str) -> float:
    """1.1 for extraction (greedy JSON loops without it); 1.0 for answers, which repeat ids and numbers."""
    env = os.getenv("LOCAL_LLM_REPEAT_PENALTY")
    if env:
        return float(env)
    return 1.0 if task in ("inference", "query", "retrieve") else 1.1


def chat(
    messages: List[Dict[str, str]],
    system: Optional[str] = None,
    task: Optional[str] = None,
    json_schema: Optional[Dict[str, Any]] = None,
    max_retries: int = 1,
    retry_delay_seconds: float = 1.0,
    stream: bool = False,
) -> Union[str, Iterator[str]]:
    """
    One call to the local model. task 'build' (extraction, summaries) or 'inference' (answers,
    routing) sets the repeat penalty. stream=True yields the reply's pieces (no retry).
    """
    task = (task or "").strip().lower()
    model = os.getenv("LLM_MODEL") or DEFAULT_LOCAL_MODEL
    penalty = _repeat_penalty_for(task)
    if stream:
        return _stream_local(model=model, messages=messages, system=system, repeat_penalty=penalty)

    for attempt in range(1, max_retries + 2):
        try:
            return _call_local(model=model, messages=messages, system=system, json_schema=json_schema,
                               repeat_penalty=penalty)
        except Exception as exc:
            if attempt > max_retries:
                raise RuntimeError(f"LLM call (model: '{model}') failed after {attempt} attempt(s): {exc}") from exc
            time.sleep(retry_delay_seconds)
    raise AssertionError("unreachable")
