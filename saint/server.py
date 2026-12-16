from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from saint.binding import resolve_for_dispatch
from saint.capabilities import required_capabilities
from saint.config import Config
from saint.explain import format_decision
from saint.johnny import build_resolver, provide_telemetry
from saint.prefixes import UnknownPrefixError
from saint.router import SAINT_AUTO, decide_route, dispatch_non_streaming
from saint import savings as _savings
from saint import thinking as _thinking
from saint.backends import call_embeddings
from saint.dispatch import BedrockRuntime, dispatch_candidates, run_candidates
from saint.route_cache import Breaker, RouteCaches, TTLCache
from saint.sizing import estimate_request_tokens, requested_output_tokens
from saint.storage import LogRow, build_log_row, log_request, open_db
from saint import usage as _usage


# How long a /status johnny inventory stays fresh. `johnny status --json` shells out (~1 s),
# so it is cached on app.state rather than re-run per request; concurrent callers share one run.
_JOHNNY_INV_TTL_S = 5.0

# How long a /status static-seat probe stays fresh. Each probe is a real HTTP round trip (2 s
# timeout), and /status is polled while traffic routes, so the answers are cached on app.state
# rather than re-fetched per request. Concurrent callers may each probe once when it goes stale —
# a probe is idempotent and cheap next to a lock's stall.
_STATIC_UP_TTL_S = 10.0


def _johnny_inventory() -> tuple[dict, str | None, set]:
    """Best-effort johnny inventory: model -> {context, state, gpus}, the active profile, and the
    set of every GPU any seat holds. SYNC (it shells out to the johnny CLI, ~1 s) — async callers
    must run it with `asyncio.to_thread` so the event loop stays free. On any failure, ({}, None, set())."""
    import json as _json
    import subprocess as _sp

    inv: dict[str, dict[str, Any]] = {}
    profile = None
    all_gpus: set = set()
    try:
        from saint.johnny import JOHNNY_CLI_LOCK
        with JOHNNY_CLI_LOCK:                 # johnny must not run concurrently with itself
            p = _sp.run(["johnny", "status", "--json"], capture_output=True, text=True, timeout=5)
        if p.returncode == 0:
            jd = _json.loads(p.stdout)
            profile = jd.get("profile")
            for s in jd.get("seats", []):
                all_gpus.update(s.get("gpus") or [])
                if s.get("model"):
                    inv[s["model"]] = {"context": s.get("native_context"),
                                       "state": s.get("state"), "gpus": s.get("gpus") or []}
    except Exception:
        pass
    return inv, profile, all_gpus


def _is_billing(error_kind) -> bool:
    return bool(error_kind) and str(error_kind).startswith("BillingError")


def _billing_response(error_kind, anthropic: bool = False):
    """402 + a body the clients actually render (OpenAI or Anthropic error shape) + x-saint-error: billing.
    Callers (pi jobs, input) can then PAUSE instead of retrying/failing: no backend is unhealthy, the account is."""
    msg = str(error_kind).split(":", 1)[1].strip() if ":" in str(error_kind) else str(error_kind)
    headers = {"x-saint-error": "billing"}
    if anthropic:
        body = {"type": "error", "error": {"type": "billing_error", "message": msg}}
    else:
        body = {"error": {"message": f"SAINT: cloud provider billing/auth error - {msg}", "type": "billing_error", "code": "insufficient_credits"}}
    return JSONResponse(status_code=402, content=body, headers=headers)


def _is_capability(error_kind) -> bool:
    return bool(error_kind) and str(error_kind).startswith("CapabilityError")


def _capability_response(error_kind, anthropic: bool = False):
    """400: no backend SAINT can reach serves a modality this turn carries. Retrying cannot
    help (the deployment is the limit), so this is the client's request to resolve — a
    different model/pin, or dropping the attachment — not a router outage."""
    msg = str(error_kind).split(":", 1)[1].strip() if ":" in str(error_kind) else str(error_kind)
    if anthropic:
        from saint.anthropic_api import anthropic_error
        return anthropic_error(400, "invalid_request_error", msg)
    return JSONResponse(status_code=400, content={"error": {
        "message": msg, "type": "invalid_request_error", "code": "capability_unavailable"}})


def _is_pool_unavailable(error_kind) -> bool:
    return bool(error_kind) and str(error_kind).startswith("PoolUnavailable")


def _pool_response(error_kind, anthropic: bool = False):
    """503: a local_only pool had no ready member. Nothing was wrong with the request and no
    cloud tier will take it — the seats are merely loading/down — so say so with retry-after and
    let the client retry. Claude Code retries overloaded_error, which is exactly the behaviour
    we want while a seat warms up."""
    msg = str(error_kind).split("PoolUnavailable:", 1)[1].strip() if "PoolUnavailable:" in str(error_kind) else str(error_kind)
    if anthropic:
        from saint.anthropic_api import anthropic_error
        return anthropic_error(503, "overloaded_error", msg, headers={"retry-after": "5"})
    return JSONResponse(status_code=503, headers={"retry-after": "5"}, content={"error": {
        "message": msg, "type": "server_error", "code": "no_local_seat"}})

def _note_pool_member(caches, decision, eff) -> None:
    """Chat-completions surface: record which POOL MEMBER served this conversation so a sticky
    pool keeps it there next turn (the Messages surface does this in _refresh_affinity). Only
    pool dispatches write here — the classified path's affinity entry is written by decide_route."""
    member = getattr(eff, "pool_member", None)
    key = getattr(decision, "conversation_key", None)
    if not member or not key or caches is None or caches.conversations is None:
        return
    from dataclasses import replace as _replace
    from saint.route_cache import ConversationEntry
    entry = caches.conversations.get(key)
    caches.conversations.set(key, _replace(entry, backend=member) if entry is not None
                             else ConversationEntry(backend=member))

# Chat-completion kwargs we forward to the destination backend, beyond
# `model`/`messages`/`stream`/`tools`/`tool_choice` (which are handled explicitly).
# Anything not in this list is silently dropped. Add to v1.x as needed.
_FORWARDED_PARAMS = (
    "temperature",
    "top_p",
    "max_tokens",
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "response_format",
    "seed",
    "stream_options",
    "user",
    # vLLM/llama.cpp template knobs (enable_thinking, reasoning_effort …). Forwarded as
    # `extra_body` to OpenAI-compatible backends and dropped for anthropic/bedrock — see
    # backends._shape_request. Without this a client's `enable_thinking: false` never reached
    # the seat, so a 200-token review request came back all reasoning, no content (2026-08-27).
    "chat_template_kwargs",
)


def _explain_response(decision_text: str, model_field: str) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_field,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": decision_text},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


import re as _re

# /savings, /savings week, saint savings month, !savings, @savings … (case-insensitive)
_SAVINGS_RE = _re.compile(
    r"^\s*[/!@]?\s*(?:saint[\s-]+)?savings(?:[\s-]+report)?"
    r"(?:\s+(hour|day|week|month|year|all))?\s*$", _re.IGNORECASE)


def _savings_trigger(model_field: str, messages: list) -> str | None:
    """Return the requested period if this request is a savings-report ask, else None.

    Triggers on the reserved model (saint-savings[:period]) or a last-user-message
    sentinel. Period defaults to 'day'; an unknown period falls back to 'day'."""
    period = None
    if model_field == "saint-savings" or model_field.startswith("saint-savings:"):
        period = model_field.split(":", 1)[1] if ":" in model_field else "day"
    else:
        text = next((m.get("content", "") for m in reversed(messages)
                     if m.get("role") == "user"), "")
        if isinstance(text, str):
            m = _SAVINGS_RE.match(text)
            if m:
                period = (m.group(1) or "day")
    if period is None:
        return None
    period = period.strip().lower()
    return period if period in _savings.PERIODS else "day"


def _safe_log(db, row: LogRow) -> None:
    """Persist a log row. Failures here MUST NOT affect the response — log to stderr only."""
    try:
        log_request(db, row)
    except Exception as e:
        print(
            f"[router] log write failed for req#{row.request_id[:8]}: "
            f"{type(e).__name__}: {e}",
            file=sys.stderr, flush=True,
        )


def _usage_dict(response: Any) -> dict:
    """Usage dict from a dict OR a litellm pydantic ModelResponse (the old isinstance(dict)
    check silently dropped token accounting for real non-streaming responses)."""
    if isinstance(response, dict):
        return response.get("usage") or {}
    if hasattr(response, "model_dump"):
        return (response.model_dump().get("usage")) or {}
    return {}


def _cache_tokens(usage: dict) -> tuple[int | None, int | None]:
    """(cache_read, cache_write) tokens from litellm usage. Anthropic surfaces top-level
    cache_read_input_tokens/cache_creation_input_tokens; OpenAI implicit caching only
    populates prompt_tokens_details.cached_tokens."""
    ptd = usage.get("prompt_tokens_details") or {}
    read = usage.get("cache_read_input_tokens")
    if read is None:
        read = ptd.get("cached_tokens")
    if read is None:
        read = usage.get("cacheReadInputTokens")  # Bedrock Converse naming
    write = usage.get("cache_creation_input_tokens")
    if write is None:
        write = ptd.get("cache_creation_tokens")
    if write is None:
        write = usage.get("cacheWriteInputTokens")  # Bedrock Converse naming
    return read, write


def _provide_telemetry_for(eff, latency_ms, ttft_ms, tokens_in, tokens_out, success):
    """johnny telemetry when the seat actually served (module-level twin of the chat
    endpoint's closure, for other endpoints)."""
    if eff is not None and eff.state_at_dispatch == "johnny_ready" and eff.johnny_seat:
        provide_telemetry({
            "seat": eff.johnny_seat, "ts": int(time.time()),
            "latency_ms": latency_ms, "ttft_ms": ttft_ms,
            "tokens_in": tokens_in, "tokens_out": tokens_out, "success": success,
        })


def _emit_summary(decision, model_field: str, gen_ms: int,
                  cache_read=None, cache_write=None, served=None) -> None:
    out = decision.classifier_outcome
    if getattr(decision, "client_rule", None):
        cls_part = f"client:{decision.client_rule}"
    elif decision.classifier_result:
        cls_part = (f"classified={decision.classifier_result.domain}"
                    f"/{decision.classifier_result.complexity}")
        if out is not None and out.classifier_used in ("cache", "inherited"):
            cls_part += f" ({out.classifier_used})"
    else:
        cls_part = "pinned" if decision.pinned_backend else "skipped"
    cls_lat = (
        decision.classifier_result.latency_ms if decision.classifier_result else None
    )
    pc_part = ""
    if cache_read or cache_write:
        pc_part = f", pc r/w {cache_read or 0}/{cache_write or 0}"
    target = decision.backend
    if served and served != decision.backend:
        target = f"{decision.backend} ⤳ {served}"  # dispatch fallback took the hop
    print(
        f"[router] req#{decision.request_id[:8]} model={model_field} "
        f"urgency={decision.urgency} {cls_part} → {target} "
        f"(cls {cls_lat}ms gen {gen_ms}ms{pc_part})",
        flush=True,
    )


def _emit_decision_warnings(decision) -> None:
    """Emit any one-off stdout markers about routing oddities for this request.

    Currently:
    - multimodal content routed to default_on_failure
    - classifier fallback fired (oversize / primary_error)
    """
    rid = decision.request_id[:8]
    if decision.multimodal:
        print(
            f"[router] req#{rid}: multimodal content detected; "
            f"routing to default_on_failure ({decision.backend})",
            flush=True,
        )
    out = decision.classifier_outcome
    if out is not None and out.fallback_reason is not None:
        target = out.classifier_used or "(both failed)"
        if out.fallback_reason == "oversize":
            reason_detail = f"oversize: {out.input_chars} chars"
        else:
            reason_detail = out.fallback_reason
        print(
            f"[router] req#{rid}: classifier fallback ({reason_detail}) → {target}",
            flush=True,
        )


def _extract_forwarded(body: dict[str, Any]) -> dict[str, Any]:
    """Pull through known chat-completion kwargs (excluding handled-explicitly ones)."""
    return {k: body[k] for k in _FORWARDED_PARAMS if k in body}


# Starlette encodes header values as latin-1 and raises on anything outside it. Reasons and
# classifier notes are prose written by humans and other tools, so they carry em dashes,
# smart quotes and middots. Fold them rather than let one character 500 every response.
_HEADER_FOLD = str.maketrans({
    "\u2014": "-", "\u2013": "-", "\u2018": "'", "\u2019": "'",
    "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u00b7": "-",
})


def _header_safe(value: str) -> str:
    """An ASCII-only, single-line rendering of `value`, safe as an HTTP header value."""
    folded = str(value).translate(_HEADER_FOLD).replace("\n", " ").replace("\r", " ")
    return folded.encode("ascii", "ignore").decode("ascii").strip()


_RETRAIN_CACHE: dict[str, object] = {"mtime": None, "reason": None}


def _retrain_reason() -> str | None:
    """The retrain-needed reason if the drift monitor set the flag, else None. mtime-cached so
    it's a cheap stat per request (re-reads only when the flag file changes). Self-clearing:
    when the flag is removed (drift healthy again), this returns None and the header stops."""
    from saint.config import RETRAIN_FLAG_PATH
    path = os.path.expanduser(RETRAIN_FLAG_PATH)
    try:
        mt = os.path.getmtime(path)
    except OSError:
        _RETRAIN_CACHE["mtime"] = None
        _RETRAIN_CACHE["reason"] = None
        return None
    if mt != _RETRAIN_CACHE["mtime"]:
        try:
            reason = (json.load(open(path)).get("reason")
                      or "classifier drift — retrain suggested")
        except Exception:
            reason = "classifier drift — retrain suggested"
        _RETRAIN_CACHE["mtime"] = mt
        _RETRAIN_CACHE["reason"] = str(reason)[:200].replace("\n", " ")
    return _RETRAIN_CACHE["reason"]  # type: ignore[return-value]


def _thinking_applied(raw: str | None, kwargs: dict[str, Any] | None, backend,
                      client_ctk: Any) -> dict[str, str]:
    """The `X-Inference-Thinking-Applied` response header, as a (possibly empty) header dict.
    Nothing at all when the request carried no such header. Otherwise it reports what the HEADER
    contributed to the backend that SERVED the request — `none` when it contributed nothing,
    because the value was `default`/bad, the backend may not take template kwargs (cloud, or a
    remote OpenAI-compatible endpoint), or the client's own body already set every key."""
    if raw is None:
        return {}
    eligible = _thinking.thinking_eligible(backend) if backend is not None else False
    # Report the level the seat actually got: a backend's reasoning_effort_map may translate it (medium -> low).
    effort_map = dict(getattr(backend, "reasoning_effort_map", ()) or ()) if backend is not None else {}
    if eligible and effort_map and isinstance(kwargs, dict):
        effort = kwargs.get("reasoning_effort")
        if isinstance(effort, str) and effort.strip().lower() in effort_map:
            kwargs = {**kwargs, "reasoning_effort": effort_map[effort.strip().lower()]}
    return {_thinking.APPLIED_HEADER: _thinking.applied_thinking_header(
        kwargs if eligible else None, client_ctk)}


def _route_headers(decision, served: str, eff,
                   thinking: dict[str, str] | None = None) -> dict[str, str]:
    """Routing metadata surfaced on every response (OpenRouter-style, always on).
    Lets clients see why they got routed without reading the request log. `thinking` is
    `_thinking_applied(...)` for the backend that actually served."""
    h = {
        "x-saint-request-id": decision.request_id,
        "x-saint-backend": served,
        "x-saint-urgency": decision.urgency,
    }
    retrain = _retrain_reason()
    if retrain:
        h["x-saint-retrain"] = retrain
    if decision.classifier_result:
        h["x-saint-domain"] = decision.classifier_result.domain
        h["x-saint-complexity"] = decision.classifier_result.complexity
    if decision.classifier_outcome and decision.classifier_outcome.classifier_used:
        h["x-saint-classifier"] = decision.classifier_outcome.classifier_used
    if decision.pinned_backend:
        h["x-saint-pinned"] = decision.pinned_backend
    if served != decision.backend:
        h["x-saint-decided"] = decision.backend  # dispatch fallback changed the server
    if eff is not None and eff.state_at_dispatch:
        h["x-saint-state"] = eff.state_at_dispatch
    # which MODEL answered (the live johnny seat's served id, or the static backend's model) and on which physical seat —
    # `backend` alone is only the role; with chat = Gemma and coder/workers = Qwen (2026-10-14) clients want the model name
    if eff is not None and getattr(eff, "backend", None) is not None and getattr(eff.backend, "model", None):
        h["x-saint-model"] = eff.backend.model
    if eff is not None and getattr(eff, "johnny_seat", None):
        h["x-saint-seat"] = eff.johnny_seat
    if eff is not None and getattr(eff, "pool_member", None):
        h["x-saint-pool-member"] = eff.pool_member
    if eff is not None and getattr(eff, "spilled_from", None):
        h["x-saint-spill"] = f"{eff.spilled_from}->{eff.johnny_seat}"
    if eff is not None and getattr(eff, "seat_load", None) is not None:
        h["x-saint-seat-load"] = str(eff.seat_load)
    if eff is not None and getattr(eff, "drained", None):
        h["x-saint-drain"] = eff.drained
    h.update(thinking or {})
    return {k: _header_safe(v) for k, v in h.items()}




def _seat_maxlen(endpoint: str | None) -> int | None:
    """The seat's ACTUAL served context (vLLM max_model_len) from its /v1/models — the
    launched window, not the model's native maximum. None on any failure."""
    if not endpoint:
        return None
    import json as _json
    import urllib.request as _url
    probe = endpoint.replace("0.0.0.0", "127.0.0.1").rstrip("/")
    try:
        with _url.urlopen(f"{probe}/models", timeout=2) as r:
            data = _json.loads(r.read())
        return (data.get("data") or [{}])[0].get("max_model_len")
    except Exception:
        return None


def _seat_up(endpoint: str | None) -> bool:
    """Whether a seat's SERVER is running: GET <endpoint>/models (same URL rewriting as
    `_seat_maxlen`) and any HTTP response at all counts as up — including 401/403/404, since a
    seat launched with `--api-key` answers 401 to an unauthenticated /v1/models while serving
    fine. False only when it did not answer (connection refused, timeout, DNS failure) or with
    no endpoint at all. A static backend with no johnny binding has nothing else to say whether
    its server is running — without this /status calls a stopped seat "ready" (2026-12-16).
    Proxy env vars are ignored on purpose: a seat is by definition reachable directly, and
    http_proxy/HTTPS_PROXY in the router's environment would turn a live seat into "down"."""
    if not endpoint:
        return False
    import urllib.error as _uerr
    import urllib.request as _url
    probe = endpoint.replace("0.0.0.0", "127.0.0.1").rstrip("/")
    opener = _url.build_opener(_url.ProxyHandler({}))     # no proxy, ever
    try:
        with opener.open(f"{probe}/models", timeout=2) as r:
            return True                                   # answered -> the server is up
    except _uerr.HTTPError:
        return True                                       # 4xx/5xx: up, just not for us
    except Exception:
        return False


def _seat_health(endpoint: str | None, timeout: float = 2.0) -> dict[str, Any]:
    """Pass-through of a seat's own GET /health. vLLM (and llama.cpp) serve it at the server
    root, not under /v1: 200 + empty body when the engine is up. Returns the seat's status
    code and body verbatim; code None (+ error) when the seat did not answer at all."""
    if not endpoint:
        return {"url": None, "code": None, "body": None, "error": "no endpoint"}
    import urllib.error as _uerr
    import urllib.request as _url
    base = endpoint.replace("0.0.0.0", "127.0.0.1").rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    url = f"{base}/health"
    try:
        with _url.urlopen(url, timeout=timeout) as r:
            return {"url": url, "code": r.status, "body": r.read().decode(errors="replace")[:2000]}
    except _uerr.HTTPError as e:
        return {"url": url, "code": e.code, "body": e.read().decode(errors="replace")[:2000]}
    except Exception as e:  # connection refused / timeout / DNS
        return {"url": url, "code": None, "body": None, "error": str(e) or type(e).__name__}


class _MessageStartDedupe:
    """SSE relay filter: drop every `message_start` event after the first. litellm's
    Anthropic-Messages→chat-completions translation (OpenAI-compatible backends) emits the
    message_start event twice; Anthropic clients treat a second one as a new message.
    Splits on the blank line between SSE events; partial trailing bytes are held until
    the event completes (flush() at end-of-stream)."""

    def __init__(self):
        self._buf = b""
        self._seen_start = False

    def feed(self, chunk) -> bytes:
        data = chunk if isinstance(chunk, bytes) else str(chunk).encode()
        self._buf += data
        out = b""
        while b"\n\n" in self._buf:
            block, self._buf = self._buf.split(b"\n\n", 1)
            block += b"\n\n"
            if b"event: message_start" in block or b'"type": "message_start"' in block:
                if self._seen_start:
                    continue
                self._seen_start = True
            out += block
        return out

    def flush(self) -> bytes:
        tail, self._buf = self._buf, b""
        return tail


def build_app(cfg: Config, *, db_path: Path) -> FastAPI:
    app = FastAPI(title="saint", version="0.1.0")
    app.state.cfg = cfg
    app.state.db = open_db(db_path)
    # The report endpoints read the log from worker threads. They get a connection of their own (WAL: a reader
    # never blocks the writer on the event loop) and run one at a time, so a burst of report calls costs one
    # thread, not one per call. An in-memory log (tests) has no second connection to open: it shares the writer.
    import sqlite3 as _sqlite3
    import threading as _threading
    try:
        _is_file = str(db_path) not in ("", ":memory:") and os.path.exists(str(db_path))
        app.state.read_db = (_sqlite3.connect(str(db_path), isolation_level=None, check_same_thread=False)
                             if _is_file else app.state.db)
    except Exception:
        app.state.read_db = app.state.db
    _report_lock = _threading.Lock()

    def _usage_query_serial(params: dict) -> tuple[int, dict]:
        with _report_lock:
            return _usage.query(app.state.read_db, cfg, params)

    def _decode_rates_serial() -> dict:
        return _savings.local_decode_rates(app.state.read_db)
    app.state.resolver = build_resolver(cfg.johnny)  # None unless any backend is johnny-bound
    app.state.route_caches = RouteCaches(
        turns=(TTLCache(cfg.cache.turn_ttl_s, cfg.cache.turn_max_entries)
               if cfg.cache.turn_cache else None),
        conversations=(TTLCache(cfg.cache.conversation_ttl_s, cfg.cache.conversation_max_entries)
                       if cfg.cache.conversation_affinity else None),
    )
    app.state.breaker = Breaker(cfg.routing.breaker_failures, cfg.routing.breaker_cooldown_s)
    from collections import deque as _deque
    app.state.recent_decisions = _deque(maxlen=300)   # per-request routing outcomes for /decisions
    app.state.bedrock_state = BedrockRuntime()
    app.state.johnny_inv = None            # cached (time.monotonic(), (inv, profile, all_gpus)) for /status
    app.state.johnny_inv_lock = asyncio.Lock()   # makes concurrent /status callers share ONE subprocess run
    app.state.johnny_inv_task = None       # the in-flight background refresh (held so it is not collected)
    app.state.static_ups = None            # cached (time.monotonic(), {base_url: bool}) for /status probes
    if cfg.has_bedrock:
        from saint.bedrock_auth import apply_bedrock_auth_patch
        apply_bedrock_auth_patch()
    from saint.backends import register_model_info as _register_model_info
    _mi = _register_model_info(cfg.backends.values())
    if _mi:
        print(f"[saint] litellm model_info registered for {', '.join(_mi)}", flush=True)

    # Passive tool-call audit → netwatch (saint/toolwatch.py). Off by default; when the DSN env
    # var is missing we still build the sink (rows are dropped and counted in /status) rather
    # than refuse to start — an audit sidecar must never take the router down.
    from saint.toolwatch import ToolWatch as _ToolWatch
    _tw_dsn = os.environ.get(cfg.toolwatch.dsn_env) if cfg.toolwatch.enabled else None
    if cfg.toolwatch.enabled and not _tw_dsn:
        print(f"[saint] toolwatch enabled but {cfg.toolwatch.dsn_env} is unset — "
              "tool-call rows will be dropped", file=sys.stderr, flush=True)
    app.state.toolwatch = _ToolWatch(cfg.toolwatch, _tw_dsn)

    def _tw_emit(*, api, attr, request, backend, model, calls):
        """Toolwatch hook — audit only, so it can never change a response or a status code."""
        try:
            from saint import toolwatch as _tw
            _tw.emit(app.state.toolwatch, api=api, attr=attr,
                     client=_usage.client_label(cfg, request.headers.get("user-agent")),
                     peer=(request.client.host if request.client else None),
                     backend=backend, model=model, calls=calls,
                     max_command_chars=cfg.toolwatch.max_command_chars)
        except Exception:
            pass

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        ids = ["saint-auto", "saint-explain", *(f"saint-{name}" for name in cfg.backends)]
        return {
            "object": "list",
            "data": [
                {"id": mid, "object": "model", "owned_by": "saint", "created": 0}
                for mid in ids
            ],
        }

    @app.get("/health")
    async def health(seat: str | None = None, strict: bool = False) -> JSONResponse:
        """Pass-through of the local seats' own GET /health (vLLM / llama.cpp) — SAINT has no
        engine of its own to report on. Cloud backends are not probed.

        No query: probe every local backend, one probe per distinct seat (several backends
        share a port), all in parallel. 200 when every seat SAINT currently routes to answers
        200, else 503 with the per-seat codes so the caller sees which one. "Routes to" =
        johnny-bound and resolved `ready`. A johnny seat that is loading/absent is reported
        but not counted (not a routing target yet). Static pins with no johnny binding
        (experiment seats) are reported but only counted with ?strict=1 — or always, when no
        johnny resolver is configured and static is all there is.

        ?seat=<backend name>: relay that one seat's /health status code and body verbatim."""
        import asyncio as _aio
        resolver = app.state.resolver

        def _norm(url: str | None) -> str | None:
            if not url:
                return None
            return _re.sub(r"//(0\.0\.0\.0|localhost)(?=[:/]|$)", "//127.0.0.1", url).rstrip("/")

        local = {n: b for n, b in cfg.backends.items() if b.provider not in ("anthropic", "bedrock")}
        if seat:
            name = seat[6:] if seat.startswith("saint-") else seat
            if name not in cfg.backends:
                raise HTTPException(404, f"unknown backend '{seat}'")
            if name not in local:
                raise HTTPException(400, f"'{name}' is a cloud backend; nothing to pass through")
            local = {name: local[name]}

        # johnny resolutions, concurrently (the CLI transport is ~1 s per shell-out)
        targets = sorted({b.johnny_target for b in local.values() if b.johnny_bound and resolver})
        resolved = dict(zip(targets, await _aio.gather(
            *(_aio.to_thread(resolver.resolve, t) for t in targets))))

        def _endpoint(b) -> tuple[str | None, str]:
            if b.johnny_bound and resolver:
                res = resolved.get(b.johnny_target)
                if res and res.endpoint:
                    return res.endpoint, res.state
                return b.base_url, (res.state if res else "absent")
            return b.base_url, "static"

        if seat:
            b = next(iter(local.values()))
            ep, state = _endpoint(b)
            h = await _aio.to_thread(_seat_health, ep)
            code = h["code"] if h["code"] is not None else 503
            return JSONResponse({"backend": b.name, "state": state, **h}, status_code=code)

        count_static = strict or resolver is None
        rank = {"ready": 2, "static": 1}
        groups: dict[str, dict[str, Any]] = {}
        for name, b in local.items():
            ep, state = _endpoint(b)
            res = resolved.get(b.johnny_target) if (b.johnny_bound and resolver) else None
            key = _norm(ep) or f"<{name}>"
            g = groups.setdefault(key, {"endpoint": _norm(ep), "backends": [], "state": state})
            g["backends"].append(name)
            if res is not None and res.capabilities is not None \
                    and rank.get(state, 0) >= rank.get(g["state"], 0):
                g["capabilities"] = sorted(res.capabilities)   # what this seat can actually serve
            if rank.get(state, 0) > rank.get(g["state"], 0):   # a live-ready binding wins the group
                g["state"] = state
        results = await _aio.gather(*(_aio.to_thread(_seat_health, g["endpoint"]) for g in groups.values()))
        seats, ok = [], True
        for g, h in zip(groups.values(), results):
            counted = g["state"] == "ready" or (g["state"] == "static" and count_static)
            healthy = h["code"] == 200
            ok = ok and (healthy or not counted)
            seats.append({**g, **h, "ok": healthy, "counted": counted})
        return JSONResponse({"status": "ok" if ok else "degraded", "seats": seats},
                            status_code=200 if ok else 503)

    def _remember_decision(decision, *, served, session_id, model_field, latency_ms, usage, api,
                           eff=None, cache_read=None):
        """Keep the routing outcome of a request for clients that can't read response headers
        (Claude Code's status line polls GET /decisions/last?session=…)."""
        try:
            out = decision.classifier_outcome
            res = out.result if out else None
            app.state.recent_decisions.append({
                "ts": time.time(), "api": api, "request_id": decision.request_id[:8],
                "session_id": session_id, "model_field": model_field,
                "backend": served or decision.backend, "routed": decision.backend,
                "fallback": bool(served and served != decision.backend),
                "pinned": decision.pinned_backend, "urgency": decision.urgency,
                "domain": getattr(res, "domain", None), "complexity": getattr(res, "complexity", None),
                "classifier": out.classifier_used if out else None,
                "served_model": (eff.backend.model if eff is not None and getattr(eff, "backend", None)
                                 else (cfg.backends.get(served).model if served and cfg.backends.get(served) else None)),
                "cache_read": cache_read if cache_read is not None else (usage or {}).get("cache_read_input_tokens"),
                "latency_ms": latency_ms,
                "tokens_in": (usage or {}).get("input_tokens") or (usage or {}).get("prompt_tokens"),
                "tokens_out": (usage or {}).get("output_tokens") or (usage or {}).get("completion_tokens"),
            })
        except Exception:
            pass

    @app.get("/decisions/last")
    async def decisions_last(session: str | None = None) -> dict[str, Any]:
        """The newest routing decision, optionally for one client session (substring match on
        the session id SAINT saw — Claude Code's metadata.user_id embeds its session_id)."""
        items = list(app.state.recent_decisions)
        if session:
            for d in reversed(items):
                if d.get("session_id") and session in str(d["session_id"]):
                    return {"match": "session", **d}
        return {"match": "latest", **items[-1]} if items else {"match": "none"}

    @app.get("/decisions/recent")
    async def decisions_recent(n: int = 20) -> list[dict[str, Any]]:
        items = list(app.state.recent_decisions)
        return items[-max(1, min(n, 300)):]

    @app.get("/admin/drain")
    async def drain_list() -> dict[str, Any]:
        """Seats/ports/roles SAINT is steering new requests away from (`saint drain`)."""
        from saint.drain import drain_file, load_drain
        return {"draining": sorted(load_drain()), "file": str(drain_file())}

    @app.post("/admin/drain")
    async def drain_set(body: dict[str, Any]) -> dict[str, Any]:
        """{"seat": "<name|port|role>", "on": true|false} — takes effect on the next dispatch, no restart."""
        from saint.drain import set_drain
        seat = str(body.get("seat") or "").strip()
        if not seat:
            return {"error": "seat required"}
        return {"draining": sorted(set_drain([seat], bool(body.get("on", True))))}

    @app.get("/usage/v1")
    async def usage_v1(request: Request) -> JSONResponse:
        """`hybrid-usage/1` provider endpoint (docs/usage-api.md): this router's own usage —
        tokens split four ways, per backend with who bills it — for a spend report that also reads
        a cloud bill. Read-only aggregation of the request log; never returns prompt text. Open on
        a trusted LAN, or gated by SAINT_USAGE_TOKEN (contract §6)."""
        denied = _usage.auth_error(request.headers)
        if denied is not None:
            status, body = denied
            return JSONResponse(status_code=status, content=body)
        # A repeated parameter takes its FIRST value (the contract defines none as multi-valued,
        # and dict(QueryParams) would hand back the last).
        params: dict[str, str] = {}
        for key, value in request.query_params.multi_items():
            params.setdefault(key, value)
        # Off the event loop, one at a time: the aggregation is seconds of Python over the request log, and on
        # the loop it stalled every stream and /status behind it (2026-12-15).
        status, body = await asyncio.to_thread(_usage_query_serial, params)
        return JSONResponse(status_code=status, content=body)

    @app.get("/status")
    async def status() -> dict[str, Any]:
        """The full 'available choices' map for clients (e.g. input): every routable backend
        with its kind, live johnny state, model, context window, price, and a cost rank.
        Local seats are resolved live via johnny; cloud tiers come from config/auto-config."""
        # johnny inventory (best-effort): model -> {context, state} + the active profile. Cached
        # because the johnny CLI shell-out takes ~1 s; off the event loop via to_thread so /health
        # and everything else keep serving while it runs. The lock makes simultaneous callers share
        # one shell-out rather than each spawning their own.
        async def _refresh_inv():
            async with app.state.johnny_inv_lock:
                c = app.state.johnny_inv           # re-check: another caller may have just refreshed
                if c is None or (time.monotonic() - c[0]) >= _JOHNNY_INV_TTL_S:
                    c = (time.monotonic(), await asyncio.to_thread(_johnny_inventory))
                    app.state.johnny_inv = c
                return c

        cached = app.state.johnny_inv
        if cached is None:
            cached = await _refresh_inv()          # cold (once per process): wait for the first inventory
        elif (time.monotonic() - cached[0]) >= _JOHNNY_INV_TTL_S and not app.state.johnny_inv_lock.locked():
            # stale: answer with what we have and refresh in the background, one refresh at a time
            app.state.johnny_inv_task = asyncio.create_task(_refresh_inv())
        inv, profile, all_gpus = cached[1]

        # Electricity pricing for local seats: seat_watts × $/kWh ÷ (tok/s × 3.6) = $/Mtok.
        # seat_watts = its GPUs at full load + a per-seat share of the host's non-GPU base.
        # tok/s is measured from SAINT's own request log (johnny-bench perf could override once
        # populated). Inputs live in [energy] config — nothing hardcoded.
        en = cfg.energy
        total_gpus = len(all_gpus) or 1
        host_base = max(0.0, en.host_watts - total_gpus * en.gpu_watts)
        # Sustained throughput per local seat: p75 of the per-response decode rate over
        # SUBSTANTIAL responses (tokens_out>=128 amortizes TTFT; p75 trims queue-slowed
        # outliers) — reflects the decode rate you actually see, not a mean dragged down by
        # short replies. Needs >=5 samples, else the seat shows FREE without a cost.
        measured: dict[str, float] = await asyncio.to_thread(_decode_rates_serial)

        resolver = app.state.resolver
        # Resolve every johnny target and read every seat's max_model_len OFF the event loop,
        # concurrently: the CLI transport is ~1 s per shell-out and /status is called while real
        # traffic is routing (a cold resolve here would otherwise stall /health and completions).
        seats = [b for b in cfg.backends.values() if b.johnny_bound and not b.is_pool
                 and b.name not in ("local-embed", "local-classifier")]
        targets = sorted({b.johnny_target for b in seats})
        resolved = dict(zip(targets, await asyncio.gather(
            *(asyncio.to_thread(resolver.resolve, t) for t in targets)))) if resolver else {}
        eps = sorted({ep for ep in (
            (resolved.get(b.johnny_target).endpoint if resolved.get(b.johnny_target) else None) or b.base_url
            for b in seats) if ep})       # a seat with no endpoint at all is skipped: its lookup misses -> None
        maxlens = dict(zip(eps, await asyncio.gather(
            *(asyncio.to_thread(_seat_maxlen, ep) for ep in eps)))) if eps else {}

        # Static LOCAL seats — no johnny binding, so nothing else reports whether their server is
        # running. Probe each distinct base_url once, concurrently and off the loop, alongside the
        # maxlens reads above; cloud/remote backends are never probed (their reachability is not
        # this endpoint's job, and a probe would make /status as slow as the round trip to them).
        def _static_local(b) -> bool:
            if b.johnny_bound or b.is_pool or b.provider == "anthropic":
                return False
            host = (urlsplit(b.base_url or "").hostname or "").lower().strip("[]")
            if host == "localhost":
                return True
            # A literal address decides it, and only a literal one: an address that is loopback or
            # on a private network is this box's LAN (probing it costs no round trip to a provider);
            # 0.0.0.0 binds every interface, so it is local and _seat_up rewrites it to 127.0.0.1.
            # A non-IP hostname is NEVER local — not "192.168.evil.com", which a prefix test on the
            # host string would have waved through (2026-12-16 review).
            import ipaddress
            try:
                addr = ipaddress.ip_address(host)
            except ValueError:
                return False
            return addr.is_loopback or addr.is_private or addr.is_unspecified

        static_eps = sorted({b.base_url for b in cfg.backends.values()
                             if _static_local(b) and b.base_url})
        # Cached for _STATIC_UP_TTL_S so a polled /status doesn't re-probe every seat every time.
        # No lock: when it goes stale, concurrent callers each probe once — idempotent, and cheaper
        # than making the request wait on another caller's 2 s timeout.
        stale = (app.state.static_ups is None
                 or (time.monotonic() - app.state.static_ups[0]) >= _STATIC_UP_TTL_S)
        if static_eps and stale:
            app.state.static_ups = (time.monotonic(), dict(zip(
                static_eps, await asyncio.gather(
                    *(asyncio.to_thread(_seat_up, ep) for ep in static_eps)))))
        if app.state.static_ups is None:
            app.state.static_ups = (time.monotonic(), {})     # nothing to probe this pass
        ups = app.state.static_ups[1]

        choices: list[dict[str, Any]] = [
            {"id": "saint-auto", "kind": "router", "label": "auto", "aliases": [],
             "state": "ready", "context": None, "price_in": None, "price_out": None, "rank": 0},
        ]
        by_id: dict[str, dict[str, Any]] = {}
        for name, b in cfg.backends.items():
            if name in ("local-embed", "local-classifier"):
                continue                              # infra seats, not chat choices
            e: dict[str, Any] = {"id": f"saint-{name}", "backend": name,
                                 "aliases": list(b.aliases)}
            if b.is_pool:
                # A pool is not a seat — no model, no endpoint, no per-member resolve (that would
                # make this endpoint as slow as the pool has members). Its readiness is the members',
                # which /status already reports for them individually.
                e.update(kind="pool", members=list(b.pool), state="ready", rank=1)
                choices.append(e)
                by_id[e["id"]] = e
                continue            # state settled from the member entries after the loop
            if b.johnny_bound:
                res = resolved.get(b.johnny_target) if resolver else None
                model = res.model if (res and res.model) else b.model
                ep = res.endpoint if res else b.base_url
                ctx = maxlens.get(ep)                     # actual served window (max_model_len)
                if ctx is None:                           # fallback: johnny native, then static
                    ctx = (inv.get(model, {}).get("context") if model else None) or b.context
                n_gpus = len(inv.get(model, {}).get("gpus") or [])
                tok_s = b.tok_s or measured.get(name)     # johnny-bench figure from config, else log-measured
                n_gpus = b.gpus or n_gpus
                seat_watts = b.watts or (n_gpus * en.gpu_watts + host_base * n_gpus / total_gpus)
                elec = round(seat_watts * en.price_kwh / (tok_s * 3.6), 3) if tok_s else None
                e.update(kind="local", role=b.johnny_target, model=model, endpoint=ep,
                         state=(res.state if res else "absent"),
                         eta_s=(res.eta_s if res else None), context=ctx,
                         gpus=n_gpus, tok_s=(round(tok_s, 1) if tok_s else None),
                         price_in=0.0, price_out=0.0, elec_per_mtok=elec, rank=1)
            elif _static_local(b):
                # A static local seat: its /v1/models answer IS its state.
                e.update(kind="local", model=b.model, state=("ready" if ups.get(b.base_url) else "down"),
                         context=b.context, price_in=b.price_in, price_out=b.price_out,
                         rank=100 + (b.price_in or 0.0))
            else:
                e.update(kind=("cloud" if b.provider == "anthropic" else "backend"),
                         model=b.model, state="ready", context=b.context,
                         price_in=b.price_in, price_out=b.price_out,
                         rank=100 + (b.price_in or 0.0))   # cost-ascending for hotkeys
            choices.append(e)
            by_id[e["id"]] = e

        # A pool is ready when ANY member is: it walks its members, so one that answers is enough.
        # Read off the member entries (which may be johnny-bound or static) so no extra probes.
        for name, b in cfg.backends.items():
            if b.is_pool and name not in ("local-embed", "local-classifier"):
                by_id[f"saint-{name}"]["state"] = (
                    "ready" if any(by_id.get(f"saint-{m}", {}).get("state") == "ready"
                                   for m in b.pool) else "down")
        try:
            tw_stats = app.state.toolwatch.stats()
        except Exception:
            tw_stats = {"enabled": False}
        return {"profile": profile, "choices": choices, "toolwatch": tw_stats}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        body = await request.json()
        messages = body.get("messages", [])
        model_field = body.get("model", SAINT_AUTO)
        stream = bool(body.get("stream", False))
        tools = body.get("tools")
        tool_choice = body.get("tool_choice")
        extra = _extract_forwarded(body)

        # session_id (body field or x-session-id header) keys conversation affinity;
        # it is never forwarded upstream (absent from _FORWARDED_PARAMS).
        session_id = request.headers.get("x-session-id") or body.get("session_id")
        # hybrid-usage/1 attribution: recorded on the log row, never forwarded upstream. Computed
        # once per request — it labels the request, it does not route it.
        attr = _usage.attribution(request.headers, cfg)
        # X-Inference-Thinking: same family — never forwarded upstream, it only becomes template
        # kwargs, and only for the LOCAL seat that finally serves (backends._shape_request).
        thinking_raw = request.headers.get(_thinking.THINKING_HEADER)
        thinking_kwargs = _thinking.parse_thinking_header(thinking_raw)
        thinking_client_ctk = body.get("chat_template_kwargs")

        def _thinking_hdrs(eff_c) -> dict[str, str]:
            # The backend that ANSWERED decides — after spill / on_error / pool selection.
            return _thinking_applied(thinking_raw, thinking_kwargs,
                                     getattr(eff_c, "backend", None), thinking_client_ctk)

        # Reserved savings report — returned as the completion, no routing/LLM/cost (like
        # saint-explain). Two triggers, both a "prompt-time hint" the caller controls:
        #   - model field:  "saint-savings" or "saint-savings:<period>"
        #   - message text:  a line like "/savings", "/savings week", "saint savings month"
        _sv = _savings_trigger(model_field, messages)
        if _sv is not None:
            rep = _savings.compute(app.state.db, cfg, period=_sv)
            return _explain_response(_savings.render(rep, color=True), model_field)

        try:
            from saint.anthropic_api import hoist_routing_directive
            messages = hoist_routing_directive(messages)   # `::coder …` works where `!` is taken
            body["messages"] = messages
            decision = await decide_route(
                cfg=cfg, model_field=model_field, messages=messages,
                caches=app.state.route_caches, session_id=session_id,
                client_user_agent=request.headers.get("user-agent"),
            )
        except UnknownPrefixError as e:
            return JSONResponse(
                status_code=400,
                content={"error": {"message": str(e), "type": "invalid_request_error"}},
            )

        _emit_decision_warnings(decision)

        if decision.mode == "explain":
            text = format_decision(decision, cfg, resolver=app.state.resolver)
            return _explain_response(text, model_field)

        breaker = app.state.breaker
        candidates = dispatch_candidates(cfg, decision.backend, breaker,
                                         required=decision.required_capabilities,
                                         pinned=decision.pinned_backend is not None)

        def _provide(eff, latency_ms, ttft_ms, tokens_in, tokens_out, success):
            # Provide telemetry only when the johnny seat actually served the request.
            if eff.state_at_dispatch == "johnny_ready" and eff.johnny_seat:
                provide_telemetry({
                    "seat": eff.johnny_seat, "ts": int(time.time()),
                    "latency_ms": latency_ms, "ttft_ms": ttft_ms,
                    "tokens_in": tokens_in, "tokens_out": tokens_out, "success": success,
                })

        def _log_state(eff, served: str) -> str | None:
            return "dispatch_fallback" if served != decision.backend else eff.state_at_dispatch

        rid = decision.request_id[:8]

        if stream:
            from fastapi.responses import StreamingResponse

            from saint.router import dispatch_streaming

            # Acquire the stream + first chunk inside the attempt: failover is only
            # possible BEFORE anything is flushed to the client. Mid-stream errors keep
            # the existing in-stream error-chunk behavior.
            started = time.monotonic()

            async def _attempt_stream(eff_c):
                upstream_c = await dispatch_streaming(
                    cfg, decision, messages,
                    tools=tools, tool_choice=tool_choice,
                    extra_params=extra or None,
                    effective_backend=eff_c.backend,
                    thinking_kwargs=thinking_kwargs,
                )
                try:
                    first = await upstream_c.__anext__()
                except StopAsyncIteration:
                    first = None  # empty-but-successful stream
                return upstream_c, first

            result, error_kind, _ = await run_candidates(
                cfg=cfg, candidates=candidates, rid=rid,
                resolver=app.state.resolver, breaker=breaker, attempt=_attempt_stream,
                bedrock_state=app.state.bedrock_state,
                required=decision.required_capabilities,
                conversation_key=decision.conversation_key, caches=app.state.route_caches,
                size=(estimate_request_tokens(body), requested_output_tokens(body)),
            )

            if result is None:
                _safe_log(app.state.db, build_log_row(
                    decision=decision, model_field=model_field,
                    backend_latency_ms=int((time.monotonic() - started) * 1000),
                    success=False, error_kind=error_kind,
                    tokens_in=None, tokens_out=None,
                    prompt_storage_mode=cfg.logging.prompt_storage,
                    **attr,
                ))
                if _is_billing(error_kind): return _billing_response(error_kind)
                if _is_capability(error_kind): return _capability_response(error_kind)
                if _is_pool_unavailable(error_kind): return _pool_response(error_kind)
                raise HTTPException(status_code=502, detail=f"backend error: {error_kind}")

            upstream, first_chunk = result.value
            first_chunk_ts = time.monotonic() if first_chunk is not None else None
            eff_final, served_final = result.eff, result.backend
            _note_pool_member(app.state.route_caches, decision, eff_final)

            async def gen():
                tokens_in_total = 0
                tokens_out_total = 0
                cache_read_total = 0
                cache_write_total = 0
                error_kind_local: str | None = None
                success_local = False
                import json as _json
                from saint.toolwatch import OpenAIToolTracker as _OpenAIToolTracker
                tw_tracker = _OpenAIToolTracker()

                def _emit(chunk):
                    nonlocal tokens_in_total, tokens_out_total, cache_read_total, cache_write_total
                    if hasattr(chunk, "model_dump"):
                        chunk_dict = chunk.model_dump()
                    elif isinstance(chunk, dict):
                        chunk_dict = chunk
                    else:
                        chunk_dict = dict(chunk)
                    tw_tracker.feed_chunk(chunk_dict)   # audit; never raises
                    usage = chunk_dict.get("usage") or {}
                    tokens_in_total = max(tokens_in_total, usage.get("prompt_tokens", 0) or 0)
                    tokens_out_total = max(tokens_out_total, usage.get("completion_tokens", 0) or 0)
                    c_read, c_write = _cache_tokens(usage)
                    cache_read_total = max(cache_read_total, c_read or 0)
                    cache_write_total = max(cache_write_total, c_write or 0)
                    return f"data: {_json.dumps(chunk_dict)}\n\n"

                try:
                    if first_chunk is not None:
                        yield _emit(first_chunk)
                        async for chunk in upstream:
                            yield _emit(chunk)
                    yield "data: [DONE]\n\n"
                    success_local = True
                except Exception as e:
                    success_local = False
                    error_kind_local = type(e).__name__
                    import json as _json
                    err_payload = {"error": {"type": error_kind_local, "message": str(e)}}
                    yield f"data: {_json.dumps(err_payload)}\n\n"
                finally:
                    elapsed_ms = int((time.monotonic() - started) * 1000)
                    ttft_ms = int((first_chunk_ts - started) * 1000) if first_chunk_ts else None
                    _safe_log(app.state.db, build_log_row(
                        decision=decision, model_field=model_field,
                        backend_latency_ms=elapsed_ms,
                        success=success_local, error_kind=error_kind_local,
                        tokens_in=tokens_in_total or None,
                        tokens_out=tokens_out_total or None,
                        prompt_storage_mode=cfg.logging.prompt_storage,
                        johnny_seat=eff_final.johnny_seat,
                        state_at_dispatch=_log_state(eff_final, served_final),
                        cache_read_tokens=cache_read_total or None,
                        cache_write_tokens=cache_write_total or None,
                        backend_override=served_final,
                        spilled_from=getattr(eff_final, "spilled_from", None), seat_load=getattr(eff_final, "seat_load", None),
                        **attr,
                    ))
                    _provide(eff_final, elapsed_ms, ttft_ms, tokens_in_total or None,
                             tokens_out_total or None, success_local)
                    # Toolwatch: finalise in the finally so a client disconnect still records
                    # the tool calls that were already relayed.
                    _tw_emit(api="openai", attr=attr, request=request,
                             backend=served_final, model=model_field,
                             calls=tw_tracker.finish())
                    _emit_summary(decision, model_field, elapsed_ms,
                                  cache_read=cache_read_total or None,
                                  cache_write=cache_write_total or None,
                                  served=served_final)

            return StreamingResponse(gen(), media_type="text/event-stream",
                                     headers=_route_headers(decision, served_final, eff_final,
                                                            _thinking_hdrs(eff_final)))

        started = time.monotonic()

        async def _attempt(eff_c):
            return await dispatch_non_streaming(
                cfg, decision, messages, tools=tools, tool_choice=tool_choice,
                extra_params=extra or None, effective_backend=eff_c.backend,
                thinking_kwargs=thinking_kwargs,
            )

        result, error_kind, last_eff = await run_candidates(
            cfg=cfg, candidates=candidates, rid=rid,
            resolver=app.state.resolver, breaker=breaker, attempt=_attempt,
            bedrock_state=app.state.bedrock_state,
            required=decision.required_capabilities,
            conversation_key=decision.conversation_key, caches=app.state.route_caches,
            size=(estimate_request_tokens(body), requested_output_tokens(body)),
        )
        success = result is not None
        served = result.backend if result else None
        eff = result.eff if result else last_eff
        response = result.value if result else None
        if success:
            _note_pool_member(app.state.route_caches, decision, eff)

        backend_latency_ms = int((time.monotonic() - started) * 1000)

        usage = _usage_dict(response)
        cache_read, cache_write = _cache_tokens(usage)
        _remember_decision(decision, served=(result.backend if result else None),
                           session_id=session_id, model_field=model_field,
                           latency_ms=backend_latency_ms, usage=usage, api="chat",
                           eff=eff, cache_read=cache_read)
        _safe_log(app.state.db, build_log_row(
            decision=decision, model_field=model_field,
            backend_latency_ms=backend_latency_ms,
            success=success, error_kind=None if success else error_kind,
            tokens_in=usage.get("prompt_tokens"),
            tokens_out=usage.get("completion_tokens"),
            prompt_storage_mode=cfg.logging.prompt_storage,
            johnny_seat=eff.johnny_seat if eff else None,
            state_at_dispatch=_log_state(eff, served) if served else None,
            cache_read_tokens=cache_read, cache_write_tokens=cache_write,
            backend_override=served,
            spilled_from=getattr(eff, "spilled_from", None), seat_load=getattr(eff, "seat_load", None),
            **attr,
        ))
        # non-streaming: TTFT not separable -> total latency only
        if eff is not None:
            _provide(eff, backend_latency_ms, None, usage.get("prompt_tokens"),
                     usage.get("completion_tokens"), success)
        _emit_summary(decision, model_field, backend_latency_ms,
                      cache_read=cache_read, cache_write=cache_write, served=served)

        if not success:
            if _is_billing(error_kind): return _billing_response(error_kind)
            if _is_capability(error_kind): return _capability_response(error_kind)
            if _is_pool_unavailable(error_kind): return _pool_response(error_kind)
            raise HTTPException(status_code=502, detail=f"backend error: {error_kind}")
        payload = response if isinstance(response, dict) else response.model_dump()
        from saint.toolwatch import calls_from_openai_payload
        _tw_emit(api="openai", attr=attr, request=request, backend=served, model=model_field,
                 calls=calls_from_openai_payload(payload))
        return JSONResponse(content=payload,
                            headers=_route_headers(decision, served, eff, _thinking_hdrs(eff)))

    @app.post("/v1/messages")
    async def anthropic_messages_endpoint(request: Request) -> Any:
        from saint.anthropic_api import (
            anthropic_error,
            anthropic_usage,
            build_dispatch_params,
            detect_multimodal,
            last_user_text,
            messages_model_field,
            openai_view,
            strip_prefix_from_messages,
        )
        from saint.backends import call_backend_messages

        body = await request.json()
        # hybrid-usage/1 attribution: recorded on the log row, never forwarded upstream.
        attr = _usage.attribution(request.headers, cfg)
        # X-Inference-Thinking: same family — never forwarded upstream, it only becomes template
        # kwargs on the LOCAL seat that finally serves. The Messages surface has no
        # chat_template_kwargs field (build_dispatch_params whitelists params, so a client-sent one
        # is dropped like any other unknown key), so nothing of the client's competes with the
        # header here; the precedence question only arises on /v1/chat/completions.
        thinking_raw = request.headers.get(_thinking.THINKING_HEADER)
        thinking_kwargs = _thinking.parse_thinking_header(thinking_raw)
        client_model = body.get("model") or ""
        if body.get("max_tokens") is None:
            return anthropic_error(400, "invalid_request_error", "max_tokens is required")
        from saint.anthropic_api import hoist_routing_directive
        if os.environ.get("SAINT_DEBUG_LAST_USER"):   # shape of the client's last user turn (directive debugging)
            for _m in reversed(body.get("messages", [])):
                if _m.get("role") == "user":
                    _c = _m.get("content")
                    _shape = repr(_c[:300]) if isinstance(_c, str) else [
                        (b.get("type"), (b.get("text") or "")[:120]) for b in _c if isinstance(b, dict)]
                    print(f"[router] last-user shape: {_shape}", file=sys.stderr, flush=True)
                    break
        body["messages"] = hoist_routing_directive(body.get("messages", []))   # `::opus` → `@opus` up front
        stream = bool(body.get("stream", False))

        session_id = (request.headers.get("x-session-id")
                      or (body.get("metadata") or {}).get("user_id"))
        try:
            decision = await decide_route(
                cfg=cfg, model_field=messages_model_field(cfg, client_model),
                messages=openai_view(body),
                caches=app.state.route_caches, session_id=session_id,
                multimodal_override=detect_multimodal(body.get("messages", [])),
                # openai_view neutralizes tool_result blocks, so an image riding back inside a
                # tool result would go undetected — capabilities come from the RAW body.
                required_override=required_capabilities(body.get("messages", [])),
                client_user_agent=request.headers.get("user-agent"),
            )
        except UnknownPrefixError as e:
            return anthropic_error(400, "invalid_request_error", str(e))

        _emit_decision_warnings(decision)

        if decision.mode == "explain":
            text = format_decision(decision, cfg, resolver=app.state.resolver)
            return JSONResponse(content={
                "id": f"msg_{decision.request_id[:12]}", "type": "message",
                "role": "assistant", "model": client_model,
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 0, "output_tokens": 0},
            })

        breaker = app.state.breaker
        candidates = dispatch_candidates(cfg, decision.backend, breaker,
                                         required=decision.required_capabilities,
                                         pinned=decision.pinned_backend is not None)
        params = build_dispatch_params(body)
        if decision.parsed.raw:  # strip !/@ routing prefixes before the backend sees them
            params["messages"] = strip_prefix_from_messages(params["messages"],
                                                            decision.parsed.raw)
        rid = decision.request_id[:8]

        def _params_for(eff_c):
            # Signed thinking is HMAC-bound to the minting model; strip on a backend switch.
            from saint.thinking import (fold_system_role_messages, sanitize_thinking_blocks,
                                        shape_thinking_param, should_strip, strip_signed_thinking)
            provider = eff_c.backend.provider or ""
            p = shape_thinking_param(params, provider, eff_c.backend.model or "")
            msgs = p["messages"]
            if should_strip(provider, decision.prev_backend, decision.backend):
                msgs = strip_signed_thinking(msgs)
            if provider in ("anthropic", "bedrock"):
                msgs = sanitize_thinking_blocks(msgs)   # empty/unsigned blocks 400 at Anthropic
                msgs = fold_system_role_messages(msgs, provider, eff_c.backend.model or "")
            out_p = p if msgs is p["messages"] else {**p, "messages": msgs}
            if os.environ.get("SAINT_DEBUG_DISPATCH"):   # exact outbound Messages params, for shape bugs
                try:
                    import json as _j
                    with open(f"/tmp/saint-dispatch-{rid}.json", "w") as fh:
                        _j.dump({"backend": eff_c.backend.name, "params": out_p}, fh, default=str)
                except Exception:
                    pass
            return out_p

        def _thinking_hdrs(eff_c) -> dict[str, str]:
            # The backend that ANSWERED decides — after spill / on_error / pool selection.
            return _thinking_applied(thinking_raw, thinking_kwargs,
                                     getattr(eff_c, "backend", None), None)

        def _refresh_affinity(served: str, eff=None):
            # Record the backend that actually minted this turn's thinking, so later
            # turns (even pinned ones, which decide_route leaves label-less) know the
            # continuity backend for the thinking-signature guard. For a pool the member
            # that served is what sticky pools key on, so record that, not the pool name.
            caches = app.state.route_caches
            if not decision.conversation_key or caches.conversations is None:
                return
            from saint.route_cache import ConversationEntry
            target = getattr(eff, "pool_member", None) or served
            entry = caches.conversations.get(decision.conversation_key)
            if entry is None:
                caches.conversations.set(decision.conversation_key,
                                         ConversationEntry(backend=target))
            elif entry.backend != target:
                from dataclasses import replace as _replace
                caches.conversations.set(decision.conversation_key,
                                         _replace(entry, backend=target))

        def _log_state(eff, served: str) -> str | None:
            return "dispatch_fallback" if served != decision.backend else eff.state_at_dispatch

        def _inclusive_input(usage: dict) -> int | None:
            # Anthropic's input_tokens EXCLUDES cache reads/writes; the log's tokens_in includes
            # them (chat path, savings.cloud_bill and usage.py subtract them back out). Before
            # 2026-10-20 messages rows logged the exclusive number, so cached requests read as 0.
            parts = [usage.get(k) for k in ("input_tokens", "cache_read_input_tokens",
                                             "cache_creation_input_tokens")]
            if all(v is None for v in parts):
                return None
            return sum(v for v in parts if isinstance(v, int))

        def _log_messages_row(*, served, eff, latency_ms, success, error_kind, usage,
                              backend_override):
            _remember_decision(decision, served=served, session_id=session_id,
                               model_field=client_model, latency_ms=latency_ms, usage=usage,
                               api="messages", eff=eff)
            _safe_log(app.state.db, build_log_row(
                decision=decision, model_field=client_model or "anthropic-messages",
                backend_latency_ms=latency_ms,
                success=success, error_kind=error_kind,
                tokens_in=_inclusive_input(usage),
                tokens_out=usage.get("output_tokens"),
                prompt_storage_mode=cfg.logging.prompt_storage,
                johnny_seat=eff.johnny_seat if eff else None,
                state_at_dispatch=_log_state(eff, served) if served else None,
                cache_read_tokens=usage.get("cache_read_input_tokens"),
                cache_write_tokens=usage.get("cache_creation_input_tokens"),
                backend_override=backend_override,
                spilled_from=getattr(eff, "spilled_from", None), seat_load=getattr(eff, "seat_load", None),
                **attr,
            ))

        started = time.monotonic()

        if stream:
            from fastapi.responses import StreamingResponse

            from saint.anthropic_api import SseUsageTracker

            async def _attempt_stream(eff_c):
                upstream_c = await call_backend_messages(eff_c.backend,
                                                         params=_params_for(eff_c),
                                                         stream=True,
                                                         thinking_kwargs=thinking_kwargs)
                it = upstream_c.__aiter__()
                try:
                    first = await it.__anext__()
                except StopAsyncIteration:
                    first = None
                return it, first

            result, error_kind, last_eff = await run_candidates(
                cfg=cfg, candidates=candidates, rid=rid,
                resolver=app.state.resolver, breaker=breaker, attempt=_attempt_stream,
                bedrock_state=app.state.bedrock_state,
                required=decision.required_capabilities,
                conversation_key=decision.conversation_key, caches=app.state.route_caches,
                size=(estimate_request_tokens(body), requested_output_tokens(body)),
            )
            if result is None:
                _log_messages_row(served=None, eff=last_eff,
                                  latency_ms=int((time.monotonic() - started) * 1000),
                                  success=False, error_kind=error_kind, usage={},
                                  backend_override=None)
                if _is_billing(error_kind): return _billing_response(error_kind, anthropic=True)
                if _is_capability(error_kind): return _capability_response(error_kind, anthropic=True)
                if _is_pool_unavailable(error_kind): return _pool_response(error_kind, anthropic=True)
                return anthropic_error(502, "api_error", f"backend error: {error_kind}")

            upstream, first_chunk = result.value
            first_chunk_ts = time.monotonic() if first_chunk is not None else None

            async def gen():
                tracker = SseUsageTracker()
                from saint.toolwatch import AnthropicToolTracker as _AnthropicToolTracker
                tw_tracker = _AnthropicToolTracker()   # same bytes, audit only, never raises
                dedupe = _MessageStartDedupe()   # litellm's messages→completion translation emits
                                                 # message_start twice; Anthropic clients expect one
                success_local = False
                error_kind_local: str | None = None
                try:
                    if first_chunk is not None:
                        tracker.feed(first_chunk)
                        tw_tracker.feed(first_chunk)
                        out0 = dedupe.feed(first_chunk)
                        if out0:
                            yield out0
                        async for chunk in upstream:
                            tracker.feed(chunk)
                            tw_tracker.feed(chunk)
                            out = dedupe.feed(chunk)   # ORIGINAL bytes, minus a repeated message_start
                            if out:
                                yield out
                        tail = dedupe.flush()
                        if tail:
                            yield tail
                    success_local = True
                except Exception as e:
                    success_local = False
                    error_kind_local = type(e).__name__
                    import json as _json
                    err = {"type": "error",
                           "error": {"type": "api_error", "message": str(e)}}
                    yield f"event: error\ndata: {_json.dumps(err)}\n\n".encode()
                finally:
                    elapsed_ms = int((time.monotonic() - started) * 1000)
                    ttft = (int((first_chunk_ts - started) * 1000)
                            if first_chunk_ts else None)
                    if success_local:
                        _refresh_affinity(result.backend, result.eff)
                    _log_messages_row(served=result.backend, eff=result.eff,
                                      latency_ms=elapsed_ms, success=success_local,
                                      error_kind=error_kind_local, usage=tracker.usage,
                                      backend_override=result.backend)
                    _provide_telemetry_for(result.eff, elapsed_ms, ttft,
                                           tracker.usage.get("input_tokens"),
                                           tracker.usage.get("output_tokens"),
                                           success_local)
                    # Toolwatch: finalised in the finally, so a client disconnect mid-stream
                    # still records the tool calls that were already relayed.
                    _tw_emit(api="anthropic", attr=attr, request=request,
                             backend=result.backend, model=client_model,
                             calls=tw_tracker.calls)
                    _emit_summary(decision, client_model or "anthropic-messages",
                                  elapsed_ms,
                                  cache_read=tracker.usage.get("cache_read_input_tokens"),
                                  cache_write=tracker.usage.get("cache_creation_input_tokens"),
                                  served=result.backend)

            return StreamingResponse(
                gen(), media_type="text/event-stream",
                headers=_route_headers(decision, result.backend, result.eff,
                                       _thinking_hdrs(result.eff)))

        async def _attempt(eff_c):
            return await call_backend_messages(eff_c.backend, params=_params_for(eff_c),
                                               stream=False, thinking_kwargs=thinking_kwargs)

        result, error_kind, last_eff = await run_candidates(
            cfg=cfg, candidates=candidates, rid=rid,
            resolver=app.state.resolver, breaker=breaker, attempt=_attempt,
            bedrock_state=app.state.bedrock_state,
            required=decision.required_capabilities,
            conversation_key=decision.conversation_key, caches=app.state.route_caches,
            size=(estimate_request_tokens(body), requested_output_tokens(body)),
        )
        latency_ms = int((time.monotonic() - started) * 1000)

        if result is None:
            _log_messages_row(served=None, eff=last_eff, latency_ms=latency_ms,
                              success=False, error_kind=error_kind, usage={},
                              backend_override=None)
            if _is_billing(error_kind): return _billing_response(error_kind, anthropic=True)
            if _is_capability(error_kind): return _capability_response(error_kind, anthropic=True)
            if _is_pool_unavailable(error_kind): return _pool_response(error_kind, anthropic=True)
            return anthropic_error(502, "api_error", f"backend error: {error_kind}")

        usage = anthropic_usage(result.value)
        _refresh_affinity(result.backend, result.eff)
        _log_messages_row(served=result.backend, eff=result.eff, latency_ms=latency_ms,
                          success=True, error_kind=None, usage=usage,
                          backend_override=result.backend)
        _provide_telemetry_for(result.eff, latency_ms, None, usage.get("input_tokens"),
                               usage.get("output_tokens"), True)
        _emit_summary(decision, client_model or "anthropic-messages", latency_ms,
                      cache_read=usage.get("cache_read_input_tokens"),
                      cache_write=usage.get("cache_creation_input_tokens"),
                      served=result.backend)
        payload = (result.value if isinstance(result.value, dict)
                   else result.value.model_dump())
        from saint.toolwatch import calls_from_anthropic_payload
        _tw_emit(api="anthropic", attr=attr, request=request, backend=result.backend,
                 model=client_model, calls=calls_from_anthropic_payload(payload))
        return JSONResponse(content=payload,
                            headers=_route_headers(decision, result.backend, result.eff,
                                                   _thinking_hdrs(result.eff)))

    @app.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(request: Request) -> Any:
        """Anthropic count_tokens for Anthropic-native clients (Claude Code calls it for
        context accounting and 404s otherwise). Counts with the local chat seat's tokenizer
        (vLLM /tokenize) — a close-enough estimate for every backend — and falls back to a
        chars/4 estimate when no local seat answers. Never routes or bills."""
        from saint.anthropic_api import anthropic_error, openai_view
        from saint.config import resolve_backend
        body = await request.json()
        msgs = openai_view(body)
        for t in body.get("tools") or []:      # tool schemas are part of the prompt
            msgs.append({"role": "system", "content": json.dumps(t)[:20000]})
        text_len = sum(len(m["content"]) if isinstance(m.get("content"), str)
                       else len(json.dumps(m.get("content") or "")) for m in msgs)
        estimate = max(1, text_len // 4)
        for name in ("local-chat", "local-coder"):
            b = resolve_backend(cfg, name)
            if b is None or not b.base_url:
                continue
            try:
                import httpx
                url = b.base_url.rstrip("/") + "/tokenize"
                async with httpx.AsyncClient(timeout=10.0) as client:
                    plain = [{"role": m["role"], "content": m["content"] if isinstance(m.get("content"), str)
                              else json.dumps(m.get("content") or "")} for m in msgs]
                    r = await client.post(url, json={"model": b.model, "messages": plain})
                    if r.status_code == 200 and isinstance(r.json().get("count"), int):
                        return JSONResponse(content={"input_tokens": int(r.json()["count"])})
            except Exception:
                continue
        return JSONResponse(content={"input_tokens": estimate})

    @app.post("/v1/embeddings")
    async def embeddings(request: Request) -> Any:
        eb_name = cfg.routing.embeddings_backend
        if not eb_name:
            return JSONResponse(status_code=404, content={"error": {
                "message": "routing.embeddings_backend is not configured",
                "type": "invalid_request_error"}})
        body = await request.json()
        eff = resolve_for_dispatch(cfg, eb_name, app.state.resolver)
        started = time.monotonic()
        try:
            response = await call_embeddings(eff.backend, body.get("input"))
            success, error_kind = True, None
        except Exception as e:
            success, error_kind = False, type(e).__name__
            response = None
        latency_ms = int((time.monotonic() - started) * 1000)
        usage = _usage_dict(response)
        _safe_log(app.state.db, LogRow(
            request_id=str(__import__("uuid").uuid4()), model_field="saint-embeddings",
            prefixes_raw=None, pinned_backend=None, urgency_used="normal",
            classifier_used=None, classifier_fallback_reason=None,
            classifier_input_chars=None, classifier_input_truncated_from=None,
            classifier_latency_ms=None, classifier_domain=None,
            classifier_complexity=None, classifier_reason=None,
            backend_chosen=eb_name, backend_latency_ms=latency_ms,
            tokens_in=usage.get("prompt_tokens"), tokens_out=None,
            success=success, error_kind=error_kind,
            prompt_content=None,  # embedding inputs are bulky and never training data
            prompt_storage_mode="none",
            johnny_seat=eff.johnny_seat, state_at_dispatch=eff.state_at_dispatch,
            **_usage.attribution(request.headers, cfg),
        ))
        if not success:
            if _is_billing(error_kind): return _billing_response(error_kind)
            raise HTTPException(status_code=502, detail=f"backend error: {error_kind}")
        payload = response if isinstance(response, dict) else response.model_dump()
        return JSONResponse(content=payload, headers={
            "x-saint-backend": eb_name,
            "x-saint-state": eff.state_at_dispatch or "static",
        })

    return app
