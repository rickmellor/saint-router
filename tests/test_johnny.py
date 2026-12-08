"""Tests for the johnny integration (add-johnny-integration)."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

import pytest

from saint import johnny as J
from saint.binding import resolve_for_dispatch
from saint.config import load_config
from saint.johnny import Resolution
from saint.storage import SCHEMA_VERSION, _load_migration, open_db, schema_version


@pytest.fixture(autouse=True)
def _no_real_seat_probe(monkeypatch):
    """The resolver asks a seat's own /health before it believes johnny's "absent". Tests must never
    reach a real seat for that (this machine has one on :8002): silent unless a test says otherwise."""
    monkeypatch.setattr(J, "_seat_alive", lambda ep, timeout=1.0: False)

_CELLS = "\n".join(f'"{d},{c}" = "cloud-small"' for d in ("code", "general") for c in ("trivial", "medium", "hard"))


def _write_config(tmp_path: Path, *, while_loading: bool = True, johnny_block: bool = True,
                  johnny_only_backend: bool = True) -> Path:
    coder_wl = '\nwhile_loading = "cloud-small"' if while_loading else ""
    vision = (
        '\n[backends.managed-vision]\njohnny_seat = "vision"\njohnny_only = true\n'
        if johnny_only_backend else ""
    )
    routing_wl = '\nwhile_loading = "cloud-small"' if while_loading else ""
    jblock = (
        '\n[johnny]\ntransport = "cli"\ncli_path = "johnny"\nresolve_cache_ttl_s = 1.0\nensure_load = true\n'
        if johnny_block else ""
    )
    toml = f"""
[server]
host = "127.0.0.1"
port = 4000

[backends.cloud-small]
provider = "anthropic"
model = "claude-haiku"
api_key_env = "ANTHROPIC_API_KEY"

[backends.local-coder]
provider = "openai"
model = "static-x"
base_url = "http://127.0.0.1:1234/v1"
johnny_role = "coder"{coder_wl}
{vision}
[classifier]
backend = "cloud-small"

[routing]
default_urgency = "normal"
default_on_failure = "cloud-small"{routing_wl}

[routing.policy.normal]
{_CELLS}
[routing.policy.urgent]
{_CELLS}
[routing.policy.patient]
{_CELLS}
{jblock}
[logging]
db_path = "/tmp/saint-test.db"
prompt_storage = "none"
"""
    p = tmp_path / "config.toml"
    p.write_text(toml)
    return p


class _Stub:
    def __init__(self, res: Resolution | None):
        self.res = res
        self.loaded: list[str] = []
        self.resolve_calls = 0

    def resolve(self, target: str):
        self.resolve_calls += 1
        return self.res

    def ensure_load(self, target: str):
        self.loaded.append(target)


# --- config ---
def test_johnny_binding_parsed(tmp_path: Path):
    cfg = load_config(_write_config(tmp_path))
    b = cfg.backends["local-coder"]
    assert b.johnny_bound and b.johnny_target == "coder"
    assert cfg.backends["managed-vision"].johnny_only is True
    assert cfg.johnny is not None and cfg.johnny.transport == "cli"


def test_bound_without_johnny_block_rejected(tmp_path: Path):
    with pytest.raises(ValueError, match="block is required"):
        load_config(_write_config(tmp_path, johnny_block=False))


def test_non_johnny_only_requires_static(tmp_path: Path):
    # a bound backend missing base_url + not johnny_only -> rejected
    toml = _write_config(tmp_path).read_text().replace(
        'base_url = "http://127.0.0.1:1234/v1"\n', ""
    )
    p = tmp_path / "c2.toml"
    p.write_text(toml)
    with pytest.raises(ValueError, match="static base_url"):
        load_config(p)


# --- binding / routing ---
def test_ready_overrides_static(tmp_path: Path):
    cfg = load_config(_write_config(tmp_path))
    stub = _Stub(Resolution("coder@boxA", "http://127.0.0.1:8002/v1", "qwen3-coder", "ready", None, 0))
    eff = resolve_for_dispatch(cfg, "local-coder", stub)
    assert eff.state_at_dispatch == "johnny_ready"
    assert eff.backend.base_url == "http://127.0.0.1:8002/v1"
    assert eff.backend.model == "qwen3-coder"
    assert eff.johnny_seat == "coder@boxA"


def test_loading_serves_while_loading_and_triggers_load(tmp_path: Path):
    cfg = load_config(_write_config(tmp_path))
    stub = _Stub(Resolution("coder@boxA", None, None, "loading", 40, None))
    eff = resolve_for_dispatch(cfg, "local-coder", stub)
    assert eff.backend.name == "cloud-small"
    assert eff.state_at_dispatch == "while_loading"
    assert stub.loaded == ["coder"]  # non-blocking ensure-load fired


def test_unreachable_falls_to_static_baseline_when_no_while_loading(tmp_path: Path):
    cfg = load_config(_write_config(tmp_path, while_loading=False))
    stub = _Stub(None)  # johnny unreachable
    eff = resolve_for_dispatch(cfg, "local-coder", stub)
    assert eff.backend.name == "local-coder"
    assert eff.state_at_dispatch == "static_baseline"


def test_unreachable_prefers_static_baseline_over_while_loading(tmp_path: Path):
    # Unreachable != loading: the profile's fixed port is still the best guess, so a
    # johnny outage must not reroute local traffic to while_loading (often a cloud backend).
    cfg = load_config(_write_config(tmp_path))  # while_loading = cloud-small configured
    stub = _Stub(None)  # johnny unreachable
    eff = resolve_for_dispatch(cfg, "local-coder", stub)
    assert eff.backend.name == "local-coder"
    assert eff.state_at_dispatch == "static_baseline"


def test_johnny_only_no_static_floor_uses_default(tmp_path: Path):
    cfg = load_config(_write_config(tmp_path, while_loading=False))
    stub = _Stub(Resolution(None, None, None, "absent", None, None))
    eff = resolve_for_dispatch(cfg, "managed-vision", stub)
    assert eff.backend.name == "cloud-small"  # default_on_failure
    assert eff.state_at_dispatch == "fallback"


def test_standalone_unbound_backend_makes_no_johnny_call(tmp_path: Path):
    cfg = load_config(_write_config(tmp_path))
    stub = _Stub(Resolution("x", "y", "z", "ready", None, None))
    eff = resolve_for_dispatch(cfg, "cloud-small", stub)  # cloud-small is unbound
    assert eff.state_at_dispatch is None and eff.johnny_seat is None
    assert stub.resolve_calls == 0  # never asks johnny for an unbound backend


# --- storage migration ---
def test_migration_v1_to_v2_roundtrip(tmp_path: Path):
    db_path = tmp_path / "log.sqlite"
    conn = sqlite3.connect(db_path)
    conn.executescript(_load_migration("0001_init.sql"))
    conn.execute("PRAGMA user_version = 1")
    conn.close()
    conn2 = open_db(db_path)  # should migrate 1 -> current
    assert schema_version(conn2) == SCHEMA_VERSION
    cols = {r[1] for r in conn2.execute("PRAGMA table_info(requests)")}
    assert "johnny_seat" in cols and "state_at_dispatch" in cols


# --- telemetry provide ---
def test_provide_telemetry_spool(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    from saint import johnny as J

    J.provide_telemetry({"seat": "coder@boxA", "latency_ms": 12, "ttft_ms": 40})
    spool = tmp_path / "state" / "johnny" / "ingest" / "saint.jsonl"
    assert spool.exists()
    import json
    rec = json.loads(spool.read_text().strip())
    assert rec["seat"] == "coder@boxA" and rec["source"] == "proxy"


def test_provide_telemetry_non_fatal(monkeypatch, capsys):
    # unwritable ingest dir -> must not raise, only stderr
    monkeypatch.setenv("XDG_STATE_HOME", "/proc/cannot-write-here")
    from saint import johnny as J

    J.provide_telemetry({"seat": "x"})  # should not raise


# --- local_only never escapes (2026-12-01: saint-local-text was served by cloud Haiku while its seat read "absent") ---

def _local_only(tmp_path: Path, *, static: bool = True):
    p = _write_config(tmp_path)                     # while_loading = cloud-small, the escape that leaked
    s = p.read_text().replace('johnny_role = "coder"', 'johnny_role = "coder"\nlocal_only = true', 1)
    if not static:                                  # the validator needs johnny_only for a bound backend with no baseline
        s = s.replace('base_url = "http://127.0.0.1:1234/v1"\n', "", 1).replace('local_only = true', 'local_only = true\njohnny_only = true', 1)
    p.write_text(s)
    return load_config(p)


@pytest.mark.parametrize("state", ["loading", "absent"])
def test_local_only_seat_not_ready_stays_local_instead_of_while_loading(tmp_path: Path, state):
    cfg = _local_only(tmp_path)
    eff = resolve_for_dispatch(cfg, "local-coder", _Stub(Resolution("coder@boxA", None, None, state, 40, None)))
    assert eff.backend.name == "local-coder"
    assert eff.backend.provider == "openai" and eff.backend.base_url == "http://127.0.0.1:1234/v1"
    assert eff.state_at_dispatch == "static_baseline"


def test_local_only_without_a_static_endpoint_is_pool_empty_never_cloud(tmp_path: Path):
    cfg = _local_only(tmp_path, static=False)
    eff = resolve_for_dispatch(cfg, "local-coder", _Stub(Resolution("coder@boxA", None, None, "absent", 40, None)))
    assert eff.backend.name == "local-coder" and eff.state_at_dispatch == "pool_empty"


def test_without_local_only_the_while_loading_escape_is_unchanged(tmp_path: Path):
    cfg = load_config(_write_config(tmp_path))
    eff = resolve_for_dispatch(cfg, "local-coder", _Stub(Resolution("coder@boxA", None, None, "absent", 40, None)))
    assert eff.backend.name == "cloud-small" and eff.state_at_dispatch == "while_loading"


# --- resolve caching: stale-while-revalidate, so a TTL lapse never blocks the event loop ---

def _res(seat: str) -> Resolution:
    return Resolution(seat, "http://127.0.0.1:8002/v1", "qwen3-coder", "ready", None, 0)


class _Gate:
    """A hold on _fetch: the fetch waits here until `release()` (with a deadline, so a test that
    forgets to release fails instead of hanging). Set at construction = never blocks."""

    def __init__(self, open_at_start: bool = False):
        self._ev = threading.Event()
        self.entered = threading.Event()
        if open_at_start:
            self._ev.set()

    def wait(self) -> None:
        self.entered.set()
        assert self._ev.wait(timeout=5), "_fetch blocked forever; the test never released it"

    def release(self) -> None:
        self._ev.set()


class _FakeResolver(J._CachingResolver):
    """_fetch with a counter and a per-call gate, so a test can hold a refresh mid-flight."""

    def __init__(self, ttl: float, results: list[Resolution | None] | None = None):
        super().__init__(ttl)
        self.results = results if results is not None else [_res("a"), _res("b")]
        self.calls = 0
        self.gate: _Gate | None = None       # set before the call that should block

    def _fetch(self, target: str) -> Resolution | None:
        i = self.calls
        self.calls += 1
        g = self.gate
        if g is not None:
            self.gate = None                 # a hold is for one call only
            g.wait()
        return self.results[min(i, len(self.results) - 1)]


def _await(predicate, what: str, deadline: float = 5.0):
    """Poll until predicate() is true; fail loudly instead of hanging."""
    end = time.monotonic() + deadline
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(f"timed out after {deadline}s waiting for {what}")


def test_fresh_entry_does_not_fetch():
    r = _FakeResolver(ttl=30.0)
    assert r.resolve("coder").seat == "a"
    assert r.calls == 1
    assert r.resolve("coder").seat == "a"
    assert r.calls == 1                       # still inside the TTL: no shell-out


def _warm(r: _FakeResolver, target: str = "coder") -> None:
    """One cold fetch, inline, so the entry exists and is already stale (these resolvers use ttl=0)."""
    assert r.resolve(target) is not None


def test_stale_returns_immediately_then_refreshes():
    r = _FakeResolver(ttl=0.0, results=[_res("old"), _res("new")])
    _warm(r)
    assert r.calls == 1

    g = _Gate()
    r.gate = g                                # hold the background refresh mid-flight
    t0 = time.monotonic()
    assert r.resolve("coder").seat == "old"   # stale: the old value, at once
    assert time.monotonic() - t0 < 0.2, "a stale resolve blocked the caller"
    assert g.entered.wait(timeout=5)          # the refresh really is running
    assert r.calls == 2 and r._inflight       # …on another thread, not on the caller's

    g.release()
    _await(lambda: not r._inflight, "the background refresh to finish")
    assert r.resolve("coder").seat == "new"   # the refreshed value is what callers see now


def test_two_stale_calls_start_only_one_fetch():
    r = _FakeResolver(ttl=0.0, results=[_res("old"), _res("new")])
    _warm(r)

    g = _Gate()
    r.gate = g
    assert r.resolve("coder").seat == "old"
    assert g.entered.wait(timeout=5)
    assert r.resolve("coder").seat == "old"   # a refresh is already in flight for this target
    assert r.resolve("coder").seat == "old"
    assert r.calls == 2                       # one cold + one refresh, never two
    g.release()
    _await(lambda: not r._inflight, "the refresh to drain")


def test_failed_refresh_drops_the_entry():
    r = _FakeResolver(ttl=0.0, results=[_res("old"), None])
    _warm(r)

    g = _Gate()
    r.gate = g
    assert r.resolve("coder").seat == "old"
    assert g.entered.wait(timeout=5)
    g.release()
    _await(lambda: not r._inflight, "the failed refresh to finish")
    assert r.resolve("coder") is None         # entry dropped -> cold path reports the failure


def test_cold_call_fetches_synchronously():
    r = _FakeResolver(ttl=30.0)
    res = r.resolve("coder")
    assert res is not None and res.seat == "a"
    assert r.calls == 1                       # no thread, no second call: answered inline


def test_cold_failure_returns_none_and_caches_nothing():
    r = _FakeResolver(ttl=30.0, results=[None])
    assert r.resolve("coder") is None
    assert r.calls == 1
    assert r.resolve("coder") is None
    assert r.calls == 2                       # a failure is not cached; the next call retries


# --- a single not-ready answer is confirmed before it is believed, and is not kept for long ---

def _res_state(state):
    from saint.johnny import Resolution
    return Resolution(seat="s", endpoint="http://x/v1", model="m", state=state, eta_s=None,
                      queue_depth=None, capabilities=None)


class _ScriptedResolver:
    def __new__(cls, answers, ttl=30.0):
        from saint.johnny import _CachingResolver

        class R(_CachingResolver):
            def __init__(self):
                super().__init__(ttl)
                self.answers = list(answers)
                self.calls = 0

            def _fetch(self, target):
                self.calls += 1
                return _res_state(self.answers.pop(0)) if self.answers else _res_state("ready")
        return R()


def test_one_absent_answer_is_asked_again_and_the_ready_one_wins():
    r = _ScriptedResolver(["absent", "ready"])
    assert r.resolve("worker1").state == "ready"
    assert r.calls == 2


def test_a_confirmed_not_ready_answer_is_kept_only_briefly(monkeypatch):
    import saint.johnny as j
    monkeypatch.setattr(j, "_NOT_READY_TTL_S", 0.05)
    r = _ScriptedResolver(["absent", "absent"])
    assert r.resolve("worker1").state == "absent"       # both asks said absent: believed
    assert r._fresh(r.cache["worker1"])
    import time as _t
    _t.sleep(0.1)
    assert not r._fresh(r.cache["worker1"])             # ...but stale long before the 30 s TTL


def test_a_refresh_that_says_absent_keeps_a_seat_that_still_answers(monkeypatch):
    import time as _t
    import saint.johnny as j
    monkeypatch.setattr(j, "_seat_alive", lambda ep, timeout=1.0: True)
    r = _ScriptedResolver(["ready", "absent", "absent"], ttl=0.0)
    assert r.resolve("worker1").state == "ready"         # cold
    assert r.resolve("worker1").state == "ready"         # stale -> background refresh says absent twice
    deadline = _t.time() + 5
    while "worker1" in r._inflight or r.calls < 3:
        assert _t.time() < deadline, "refresh never finished"
        _t.sleep(0.02)
    assert r.cache["worker1"][1].state == "ready"        # the seat answered /health: still ready


def test_a_refresh_that_says_absent_is_believed_when_the_seat_is_silent(monkeypatch):
    import time as _t
    import saint.johnny as j
    monkeypatch.setattr(j, "_seat_alive", lambda ep, timeout=1.0: False)
    r = _ScriptedResolver(["ready", "absent", "absent"], ttl=0.0)
    r.resolve("worker1"); r.resolve("worker1")
    deadline = _t.time() + 5
    while "worker1" in r._inflight or r.calls < 3:
        assert _t.time() < deadline, "refresh never finished"
        _t.sleep(0.02)
    assert r.cache["worker1"][1].state == "absent"
