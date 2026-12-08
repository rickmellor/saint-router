"""johnny integration — the resolver + telemetry-provide (over CLI/HTTP, never import).

SAINT asks johnny "where is this role/seat, what model, is it ready?" via a focused
`resolve` call (cached, short TTL), and may trigger a non-blocking ensure-load. It also
*provides* normalized per-request telemetry to johnny's ingest spool (johnny owns that
schema). Two transports behind one protocol: CLI (subprocess `johnny`) and HTTP (johnnyd).
Any johnny failure returns None / is swallowed — SAINT degrades to its static baseline.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.parse import quote

from saint.capabilities import parse_capabilities
from saint.config import JohnnyConfig


@dataclass(frozen=True)
class Resolution:
    seat: str | None
    endpoint: str | None
    model: str | None
    state: str  # ready | loading | absent | failed
    eta_s: float | None
    queue_depth: int | None
    capabilities: frozenset[str] | None = None  # what the live seat serves; None = johnny didn't say


def _parse(d: dict) -> Resolution:
    return Resolution(
        seat=d.get("seat"), endpoint=d.get("endpoint"), model=d.get("model"),
        state=d.get("state", "absent"), eta_s=d.get("eta_s"), queue_depth=d.get("queue_depth"),
        capabilities=parse_capabilities(d.get("capabilities")),
    )


class JohnnyResolver(Protocol):
    def resolve(self, target: str) -> Resolution | None: ...
    def ensure_load(self, target: str) -> None: ...


# johnny is not safe to run concurrently with itself: under parallel invocations it can fail to
# list the running seats and answer "absent" for a seat that is up (seen 2026-12-07/08, right
# after resolve moved off the event loop, which had serialized every call until then). So every
# johnny CLI call SAINT makes goes through this one lock.
JOHNNY_CLI_LOCK = threading.Lock()

# A not-ready answer is kept only this long: a seat that finishes loading is noticed quickly, and
# a wrong "absent" heals in seconds instead of a full TTL.
_NOT_READY_TTL_S = 2.0


def _seat_alive(endpoint: str | None, timeout: float = 1.0) -> bool:
    """Does the seat itself answer GET /health with 200? `endpoint` is its OpenAI base url
    (http://host:port/v1); vLLM and llama.cpp both serve /health at the server root."""
    if not endpoint:
        return False
    base = endpoint.replace("0.0.0.0", "127.0.0.1").rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    try:
        with urllib.request.urlopen(base + "/health", timeout=timeout) as r:  # noqa: S310
            return r.status == 200
    except Exception:
        return False


class _CachingResolver:
    """Stale-while-revalidate caching shared by both transports.

    `resolve` is called from the event loop (routing, /status) and `_fetch` is slow (~1 s per
    johnny shell-out), so a TTL lapse must never block: the first caller after the TTL gets the
    STALE value at once and a background daemon thread refreshes that one target. Only a cold
    miss (no entry at all) fetches inline, which is what a process does once at startup.
    """

    def __init__(self, ttl: float):
        self.ttl = ttl
        # `cache` stays the public attribute it always was (target -> (monotonic ts, Resolution)):
        # readers want the last-known resolution without triggering a shell-out. Same lock as
        # `_inflight`; entries are only added on a successful fetch and dropped on a failed refresh.
        self.cache: dict[str, tuple[float, Resolution]] = {}
        self._inflight: set[str] = set()
        self._lock = threading.Lock()

    def _fetch(self, target: str) -> Resolution | None:
        raise NotImplementedError

    def _fetch_confirmed(self, target: str) -> Resolution | None:
        """_fetch, but a not-ready answer is asked for a second time before it is believed:
        one bad johnny answer must not take a healthy seat out of routing."""
        res = self._fetch(target)
        if res is not None and res.state != "ready":
            time.sleep(0.3)
            again = self._fetch(target)
            if again is not None:
                res = again
        return res

    def _fresh(self, entry: tuple[float, Resolution]) -> bool:
        ttl = self.ttl if entry[1].state == "ready" else min(self.ttl, _NOT_READY_TTL_S)
        return (time.monotonic() - entry[0]) <= ttl

    def resolve(self, target: str) -> Resolution | None:
        with self._lock:
            entry = self.cache.get(target)
            if entry is not None:
                if self._fresh(entry):
                    return entry[1]                   # fresh
                if target not in self._inflight:      # stale: hand back the old value at once and
                    self._inflight.add(target)        # revalidate in the background, once per target
                    threading.Thread(target=self._refresh, args=(target,), daemon=True).start()
                return entry[1]
        # Cold: the caller needs an answer now, so this one fetch stays inline (off the event loop
        # already, because every async caller goes through asyncio.to_thread).
        res = self._fetch_confirmed(target)
        if res is not None:
            with self._lock:
                self.cache[target] = (time.monotonic(), res)
        return res

    def _refresh(self, target: str) -> None:
        try:
            res = self._fetch_confirmed(target)
        except Exception:                         # _fetch swallows already; belt and braces for a thread
            res = None
        with self._lock:
            old = self.cache.get(target)
        # johnny says the seat is gone (or said nothing), but we were routing to it a moment ago:
        # ask the SEAT. johnny answers "absent" in bursts for seats that are serving (its seat listing
        # fails under host load, 2026-12-08); the seat's own /health is the ground truth. A seat that
        # still answers keeps its last ready resolution, re-stamped so johnny is asked again in
        # _NOT_READY_TTL_S rather than a full TTL.
        kept = False
        if (res is None or res.state != "ready") and old is not None and old[1].state == "ready" \
                and _seat_alive(old[1].endpoint):
            res, kept = old[1], True
        with self._lock:
            self._inflight.discard(target)
            if res is None:
                self.cache.pop(target, None)   # failed: drop it, so the next call reports the failure
            elif kept:
                self.cache[target] = (time.monotonic() - max(0.0, self.ttl - _NOT_READY_TTL_S), res)
            else:
                self.cache[target] = (time.monotonic(), res)


class CliResolver(_CachingResolver):
    """v0 transport: shell out to the `johnny` CLI."""

    def __init__(self, cli_path: str = "johnny", ttl: float = 1.0):
        super().__init__(ttl)
        self.cli = cli_path

    def _fetch(self, target: str) -> Resolution | None:
        try:
            with JOHNNY_CLI_LOCK:
                p = subprocess.run([self.cli, "resolve", target, "--json"], capture_output=True, text=True, timeout=5)
            if p.returncode != 0 or not p.stdout.strip():
                return None
            return _parse(json.loads(p.stdout))
        except Exception:
            return None

    def ensure_load(self, target: str) -> None:
        try:
            subprocess.run([self.cli, "up", target, "--json"], capture_output=True, text=True, timeout=10)
        except Exception:
            pass


class HttpResolver(_CachingResolver):
    """v1 transport: johnnyd HTTP."""

    def __init__(self, base_url: str, ttl: float = 1.0):
        super().__init__(ttl)
        self.base = base_url.rstrip("/")

    def _fetch(self, target: str) -> Resolution | None:
        try:
            with urllib.request.urlopen(f"{self.base}/resolve?target={quote(target)}", timeout=5) as r:  # noqa: S310
                return _parse(json.loads(r.read()))
        except Exception:
            return None

    def ensure_load(self, target: str) -> None:
        try:
            data = json.dumps({"model": target}).encode()
            req = urllib.request.Request(self.base + "/up", data=data, headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10).read()  # noqa: S310
        except Exception:
            pass


def build_resolver(johnny: JohnnyConfig | None) -> JohnnyResolver | None:
    if johnny is None:
        return None
    if johnny.transport == "http" and johnny.base_url:
        return HttpResolver(johnny.base_url, ttl=johnny.resolve_cache_ttl_s)
    return CliResolver(johnny.cli_path, ttl=johnny.resolve_cache_ttl_s)


# --- seat load (for spill decisions) ---
_LOAD_TTL_S = 1.0
_load_cache: dict[str, tuple[float, int | None]] = {}


def seat_load(endpoint: str | None, timeout: float = 0.5) -> int | None:
    """Requests in flight on a vLLM or llama.cpp seat, read from its Prometheus /metrics (endpoint is
    the OpenAI base url, e.g. http://127.0.0.1:8006/v1). Cached ~1 s. vLLM: num_requests_running +
    num_requests_waiting (labelled lines). llama.cpp: requests_processing + requests_deferred (these
    lines carry no labels, and the `# HELP`/`# TYPE` lines must not match). vLLM wins when present.
    None when unreadable (neither format, seat down) — callers must treat None as "unknown",
    never as idle."""
    if not endpoint:
        return None
    base = endpoint.rstrip("/")
    base = base[:-3] if base.endswith("/v1") else base
    hit = _load_cache.get(base)
    if hit and (time.monotonic() - hit[0]) <= _LOAD_TTL_S:
        return hit[1]
    load: int | None = None
    try:
        with urllib.request.urlopen(base + "/metrics", timeout=timeout) as r:  # noqa: S310
            running = waiting = None
            processing = deferred = None
            for line in r.read().decode("utf-8", "replace").splitlines():
                if line.startswith("vllm:num_requests_running{") and running is None:
                    running = float(line.rsplit(" ", 1)[-1])
                elif line.startswith("vllm:num_requests_waiting{") and waiting is None:
                    waiting = float(line.rsplit(" ", 1)[-1])
                elif line.startswith("llamacpp:requests_processing ") and processing is None:
                    processing = float(line.rsplit(" ", 1)[-1])
                elif line.startswith("llamacpp:requests_deferred ") and deferred is None:
                    deferred = float(line.rsplit(" ", 1)[-1])
            if running is not None:
                load = int(running + (waiting or 0))
            elif processing is not None:
                load = int(processing + (deferred or 0))
    except Exception:
        load = None
    _load_cache[base] = (time.monotonic(), load)
    return load


# --- telemetry provide: SAINT provides, johnny accepts (append-only spool) ---
def _ingest_dir() -> Path:
    base = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
    return Path(base) / "johnny" / "ingest"


def provide_telemetry(record: dict) -> None:
    """Append one normalized JSONL record to johnny's ingest spool. Best-effort + non-fatal
    (same discipline as _safe_log): a failure here never affects the response."""
    try:
        d = _ingest_dir()
        d.mkdir(parents=True, exist_ok=True)
        line = json.dumps({**record, "source": "proxy"}) + "\n"
        with open(d / "saint.jsonl", "a") as f:  # O_APPEND keeps small line writes atomic on local fs
            f.write(line)
    except Exception as e:  # pragma: no cover - defensive
        print(f"[saint] telemetry provide failed: {type(e).__name__}: {e}", file=sys.stderr)
