import asyncio
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from saint.config import BackendConfig
from saint.server import build_app
from tests.test_router import _cfg


class _ModelsServer(ThreadingHTTPServer):
    """A stand-in vLLM seat: answers GET /v1/models with 200 + an OpenAI model list, and counts
    the probes so a test can see exactly which endpoints /status reached for. Loopback only,
    daemon threads, closed in the test's finally block."""

    def __init__(self, status_code: int = 200):
        super().__init__(("127.0.0.1", 0), self._Handler)
        self.port = self.server_address[1]
        self.url = f"http://localhost:{self.port}/v1"
        self.status_code = status_code      # what do_GET answers; 401 == --api-key, no auth sent
        self.probed: list[str] = []
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):                      # noqa: N802 (http.server's name)
            self.server.probed.append(self.path)
            if self.server.status_code != 200:   # a seat launched with --api-key
                self.send_response(self.server.status_code)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            body = b'{"data":[{"id":"lite2","object":"model","max_model_len":131072}]}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):             # keep pytest output quiet
            pass

    def probe(self, endpoint):
        """Real probe: fetch endpoint/models and report whether the SERVER answered (any HTTP
        status, 401 included — like saint.server._seat_up, so a patched _seat_up behaves the
        same, including for a closed port)."""
        import urllib.error
        import urllib.request
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(f"{(endpoint or '').replace('0.0.0.0', '127.0.0.1').rstrip('/')}/models",
                             timeout=2):
                return True
        except urllib.error.HTTPError:
            return True
        except Exception:
            return False


def test_v1_models_lists_virtual_and_backends(tmp_path):
    cfg = _cfg()
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    data = resp.json()
    ids = {m["id"] for m in data["data"]}
    expected = {"saint-auto", "saint-explain"} | {f"saint-{name}" for name in cfg.backends}
    assert ids == expected


def test_chat_completions_pinned_backend(tmp_path):
    cfg = _cfg()
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    backend_response = {
        "id": "x", "object": "chat.completion", "created": 0,
        "model": "claude-opus-4-7",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello"},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
    }
    with patch("saint.backends.litellm.acompletion",
               AsyncMock(return_value=backend_response)):
        resp = client.post("/v1/chat/completions", json={
            "model": "saint-cloud-large",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
        })
    assert resp.status_code == 200
    body = resp.json()
    assert body["choices"][0]["message"]["content"] == "hello"


def test_chat_completions_explain_mode(tmp_path):
    cfg = _cfg()
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    payload = json.dumps({"domain": "code", "complexity": "medium", "reason": "."})
    with patch("saint.classifier.call_backend",
               AsyncMock(return_value={"choices": [{"message": {"content": payload}}]})):
        resp = client.post("/v1/chat/completions", json={
            "model": "saint-explain",
            "messages": [{"role": "user", "content": "rewrite x"}],
        })
    assert resp.status_code == 200
    content = resp.json()["choices"][0]["message"]["content"]
    assert "Routing decision" in content


def test_chat_completions_unknown_prefix_returns_400(tmp_path):
    cfg = _cfg()
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    resp = client.post("/v1/chat/completions", json={
        "model": "saint-auto",
        "messages": [{"role": "user", "content": "!doesnotexist hi"}],
    })
    assert resp.status_code == 400
    assert "doesnotexist" in resp.json()["error"]["message"]


class _FakeStreamChunks:
    """Async iterator yielding fake litellm chunks."""

    def __init__(self, chunks: list[dict]):
        self._chunks = list(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._chunks:
            raise StopAsyncIteration
        return self._chunks.pop(0)


def test_chat_completions_streaming(tmp_path):
    cfg = _cfg()
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    chunks = [
        {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
         "choices": [{"index": 0, "delta": {"content": "Hel"}, "finish_reason": None}]},
        {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
         "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": None}]},
        {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
         "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]
    with patch("saint.backends.litellm.acompletion",
               AsyncMock(return_value=_FakeStreamChunks(chunks))):
        with client.stream("POST", "/v1/chat/completions", json={
            "model": "saint-cloud-large",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        }) as resp:
            text = "".join(part for part in resp.iter_text())
    assert "data: " in text
    assert "Hel" in text
    assert "data: [DONE]" in text


def test_stdout_summary_line(tmp_path, capsys):
    cfg = _cfg()
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    backend_response = {
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }
    with patch("saint.backends.litellm.acompletion",
               AsyncMock(return_value=backend_response)):
        client.post("/v1/chat/completions", json={
            "model": "saint-cloud-large",
            "messages": [{"role": "user", "content": "hi"}],
        })
    captured = capsys.readouterr()
    assert "[router]" in captured.out
    assert "cloud-large" in captured.out


def _sqlite_row(tmp_path, query):
    import sqlite3
    conn = sqlite3.connect(tmp_path / "log.sqlite")
    return conn.execute(query).fetchone()


def test_cache_tokens_logged_non_streaming_dict_and_pydantic(tmp_path):
    cfg = _cfg()
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    usage = {"prompt_tokens": 9000, "completion_tokens": 50,
             "cache_read_input_tokens": 8712, "cache_creation_input_tokens": 130}
    dict_resp = {
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                     "finish_reason": "stop"}],
        "usage": usage,
    }

    from pydantic import BaseModel

    class _Pydanticish(BaseModel):  # shaped like litellm's ModelResponse
        choices: list
        usage: dict

    for mock_resp in (dict_resp, _Pydanticish(**dict_resp)):
        with patch("saint.backends.litellm.acompletion", AsyncMock(return_value=mock_resp)):
            client.post("/v1/chat/completions", json={
                "model": "saint-cloud-large",
                "messages": [{"role": "user", "content": "hi"}],
            })
        row = _sqlite_row(tmp_path,
            "SELECT cache_read_tokens, cache_write_tokens, tokens_in FROM requests "
            "ORDER BY id DESC LIMIT 1")
        assert row == (8712, 130, 9000)


def test_cache_tokens_logged_streaming_final_chunk(tmp_path):
    cfg = _cfg()
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    chunks = [
        {"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 5000, "completion_tokens": 7,
                   "prompt_tokens_details": {"cached_tokens": 4200,
                                             "cache_creation_tokens": 300}}},
    ]
    with patch("saint.backends.litellm.acompletion",
               AsyncMock(return_value=_FakeStreamChunks(chunks))):
        with client.stream("POST", "/v1/chat/completions", json={
            "model": "saint-cloud-large",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        }) as resp:
            "".join(resp.iter_text())
    row = _sqlite_row(tmp_path,
        "SELECT cache_read_tokens, cache_write_tokens FROM requests ORDER BY id DESC LIMIT 1")
    assert row == (4200, 300)


def test_turn_cache_end_to_end(tmp_path):
    cfg = _cfg()
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    payload = json.dumps({"domain": "code", "complexity": "medium", "reason": "."})
    clf = AsyncMock(return_value={"choices": [{"message": {"content": payload}}]})
    backend_response = {
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }
    req = {"model": "saint-auto",
           "messages": [{"role": "user", "content": "refactor the widget parser to stream tokens please"}]}
    with patch("saint.classifier.call_backend", clf), \
         patch("saint.backends.litellm.acompletion", AsyncMock(return_value=backend_response)):
        client.post("/v1/chat/completions", json=req)
        client.post("/v1/chat/completions", json=req)
    assert clf.call_count == 1
    row = _sqlite_row(tmp_path,
        "SELECT classifier_used, classifier_latency_ms FROM requests ORDER BY id DESC LIMIT 1")
    assert row == ("cache", 0)


def test_session_id_header_inheritance_end_to_end(tmp_path):
    cfg = _cfg()
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    payload = json.dumps({"domain": "code", "complexity": "hard", "reason": "."})
    clf = AsyncMock(return_value={"choices": [{"message": {"content": payload}}]})
    backend_response = {
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }
    hdr = {"x-session-id": "pi-session-1"}
    with patch("saint.classifier.call_backend", clf), \
         patch("saint.backends.litellm.acompletion", AsyncMock(return_value=backend_response)):
        client.post("/v1/chat/completions", headers=hdr, json={
            "model": "saint-auto",
            "messages": [{"role": "user",
                          "content": "explore the saint-router repo and refactor decide_route"}]})
        # different first message, same session id → same conversation; short follow-up inherits
        client.post("/v1/chat/completions", headers=hdr, json={
            "model": "saint-auto",
            "messages": [{"role": "user", "content": "yes, do that"}]})
    assert clf.call_count == 1
    row = _sqlite_row(tmp_path,
        "SELECT classifier_used, backend_chosen FROM requests ORDER BY id DESC LIMIT 1")
    assert row == ("inherited", "cloud-large")  # policy.normal[code,hard]


# --- dispatch failover / breaker / headers / embeddings ---
def _cfg_with_fallback():
    from dataclasses import replace
    cfg = _cfg()
    backends = dict(cfg.backends)
    backends["cloud-large"] = replace(backends["cloud-large"], on_error="local-small")
    return replace(cfg, backends=backends)


_OK = {"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop"}],
       "usage": {"prompt_tokens": 3, "completion_tokens": 1}}


def test_dispatch_failover_non_streaming(tmp_path):
    cfg = _cfg_with_fallback()
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    mock = AsyncMock(side_effect=[RuntimeError("boom"), RuntimeError("boom"), _OK])
    with patch("saint.backends.litellm.acompletion", mock):
        resp = client.post("/v1/chat/completions", json={
            "model": "saint-cloud-large",
            "messages": [{"role": "user", "content": "hi"}]})
    assert resp.status_code == 200
    assert mock.call_count == 3  # primary + retry, then fallback
    assert resp.headers["x-saint-backend"] == "local-small"
    assert resp.headers["x-saint-decided"] == "cloud-large"
    row = _sqlite_row(tmp_path,
        "SELECT backend_chosen, state_at_dispatch, success FROM requests ORDER BY id DESC LIMIT 1")
    assert row == ("local-small", "dispatch_fallback", 1)


def test_dispatch_all_candidates_fail_502(tmp_path):
    cfg = _cfg_with_fallback()
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    with patch("saint.backends.litellm.acompletion", AsyncMock(side_effect=RuntimeError("boom"))):
        resp = client.post("/v1/chat/completions", json={
            "model": "saint-cloud-large",
            "messages": [{"role": "user", "content": "hi"}]})
    assert resp.status_code == 502
    row = _sqlite_row(tmp_path, "SELECT success, error_kind FROM requests ORDER BY id DESC LIMIT 1")
    assert row == (0, "RuntimeError")


def test_breaker_skips_primary_after_threshold(tmp_path):
    from dataclasses import replace
    cfg = _cfg_with_fallback()
    cfg = replace(cfg, routing=replace(cfg.routing, breaker_failures=2, retry_same_backend=True))
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    req = {"model": "saint-cloud-large", "messages": [{"role": "user", "content": "hi"}]}
    # request 1: primary fails twice (breaker opens at 2), fallback serves
    m1 = AsyncMock(side_effect=[RuntimeError("boom"), RuntimeError("boom"), _OK])
    with patch("saint.backends.litellm.acompletion", m1):
        assert client.post("/v1/chat/completions", json=req).status_code == 200
    # request 2: breaker open -> straight to fallback (single call)
    m2 = AsyncMock(return_value=_OK)
    with patch("saint.backends.litellm.acompletion", m2):
        resp = client.post("/v1/chat/completions", json=req)
    assert resp.status_code == 200
    assert m2.call_count == 1
    assert resp.headers["x-saint-backend"] == "local-small"


def test_streaming_failover_before_first_chunk(tmp_path):
    cfg = _cfg_with_fallback()
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    chunks = [
        {"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]
    mock = AsyncMock(side_effect=[RuntimeError("boom"), RuntimeError("boom"),
                                  _FakeStreamChunks(chunks)])
    with patch("saint.backends.litellm.acompletion", mock):
        with client.stream("POST", "/v1/chat/completions", json={
            "model": "saint-cloud-large",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        }) as resp:
            headers = dict(resp.headers)
            text = "".join(resp.iter_text())
    assert "hi" in text and "data: [DONE]" in text
    assert headers["x-saint-backend"] == "local-small"
    row = _sqlite_row(tmp_path,
        "SELECT backend_chosen, state_at_dispatch FROM requests ORDER BY id DESC LIMIT 1")
    assert row == ("local-small", "dispatch_fallback")


def test_route_headers_on_classified_request(tmp_path):
    cfg = _cfg()
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    payload = json.dumps({"domain": "code", "complexity": "medium", "reason": "."})
    with patch("saint.classifier.call_backend",
               AsyncMock(return_value={"choices": [{"message": {"content": payload}}]})), \
         patch("saint.backends.litellm.acompletion", AsyncMock(return_value=_OK)):
        resp = client.post("/v1/chat/completions", json={
            "model": "saint-auto",
            "messages": [{"role": "user", "content": "write me a widget parser"}]})
    assert resp.headers["x-saint-backend"] == "local-coder"
    assert resp.headers["x-saint-model"] == cfg.backends["local-coder"].model   # the model that answered, not just the role
    assert resp.headers["x-saint-domain"] == "code"
    assert resp.headers["x-saint-complexity"] == "medium"
    assert "x-saint-decided" not in resp.headers  # no fallback hop taken


def test_header_safe_folds_non_ascii():
    from saint.server import _header_safe
    assert _header_safe("drift \u2014 retrain") == "drift - retrain"
    assert _header_safe("embedding head \u00b7 conf 0.92") == "embedding head - conf 0.92"
    assert _header_safe("line\nbreak") == "line break"


def test_retrain_header_with_non_ascii_reason_does_not_break_the_response(tmp_path,
                                                                          monkeypatch):
    """A drift flag written with an em dash must not 500 every response (starlette encodes
    header values as latin-1). Regression: the flag's reason reached the header verbatim."""
    import saint.config as _sc
    import saint.server as _ss

    flag = tmp_path / "retrain-needed.flag"
    flag.write_text(json.dumps({
        "reason": "classifier drift: routing agreement 63% on 30 recent deferrals "
                  "\u2014 run: saint classifier train"}))
    monkeypatch.setattr(_sc, "RETRAIN_FLAG_PATH", str(flag), raising=False)
    monkeypatch.setitem(_ss._RETRAIN_CACHE, "mtime", None)
    monkeypatch.setitem(_ss._RETRAIN_CACHE, "reason", None)

    cfg = _cfg()
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    with patch("saint.backends.litellm.acompletion", AsyncMock(return_value=_OK)):
        resp = client.post("/v1/chat/completions", json={
            "model": "saint-local-chat",
            "messages": [{"role": "user", "content": "Say OK."}]})
    assert resp.status_code == 200
    hdr = resp.headers["x-saint-retrain"]
    hdr.encode("latin-1")                      # the thing that used to raise
    assert "63%" in hdr and "\u2014" not in hdr


def test_embeddings_endpoint_routes_and_logs(tmp_path):
    from dataclasses import replace
    cfg = _cfg()
    cfg = replace(cfg, routing=replace(cfg.routing, embeddings_backend="local-small"))
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    emb = {"object": "list", "data": [{"object": "embedding", "index": 0,
                                       "embedding": [0.1, 0.2]}],
           "model": "nomic", "usage": {"prompt_tokens": 5, "total_tokens": 5}}
    with patch("saint.backends.litellm.aembedding", AsyncMock(return_value=emb)) as m:
        resp = client.post("/v1/embeddings", json={"model": "anything", "input": "hello"})
    assert resp.status_code == 200
    assert resp.json()["data"][0]["embedding"] == [0.1, 0.2]
    assert resp.headers["x-saint-backend"] == "local-small"
    assert m.call_args.kwargs["input"] == "hello"
    row = _sqlite_row(tmp_path,
        "SELECT model_field, backend_chosen, tokens_in, prompt_content FROM requests "
        "ORDER BY id DESC LIMIT 1")
    assert row == ("saint-embeddings", "local-small", 5, None)


def test_embeddings_endpoint_unconfigured_404(tmp_path):
    cfg = _cfg()  # embeddings_backend unset
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    resp = client.post("/v1/embeddings", json={"input": "hello"})
    assert resp.status_code == 404


# ---- GET /health: pass-through of the seats' own vLLM /health -------------------------------

def _health_stub(table):
    """_seat_health replacement: table maps endpoint -> (code | None, body)."""
    def fake(endpoint, timeout=2.0):
        code, body = table.get(endpoint, (None, None))
        out = {"url": f"{(endpoint or '').rstrip('/')}/health", "code": code, "body": body}
        if code is None:
            out["error"] = "connection refused"
        return out
    return fake


def test_health_all_seats_up_is_200(tmp_path):
    cfg = _cfg()          # four local backends, all static on http://x; one cloud (not probed)
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    with patch("saint.server._seat_health", _health_stub({"http://x": (200, "")})):
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert len(body["seats"]) == 1                        # one probe per distinct endpoint
    seat = body["seats"][0]
    assert set(seat["backends"]) == {"local-large", "local-small", "local-coder", "cloud-small"}
    assert seat["ok"] is True and seat["counted"] is True and seat["state"] == "static"
    assert "cloud-large" not in seat["backends"]


def test_health_static_seat_down_is_503(tmp_path):
    cfg = _cfg()
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    with patch("saint.server._seat_health", _health_stub({})):
        resp = client.get("/health")
    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "degraded"
    assert body["seats"][0]["ok"] is False and body["seats"][0]["code"] is None


def test_health_single_seat_relays_code_and_body(tmp_path):
    cfg = _cfg()
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    with patch("saint.server._seat_health", _health_stub({"http://x": (200, "")})):
        resp = client.get("/health", params={"seat": "saint-local-coder"})
    assert resp.status_code == 200
    assert resp.json()["backend"] == "local-coder"
    assert resp.json()["code"] == 200
    with patch("saint.server._seat_health", _health_stub({"http://x": (500, "engine dead")})):
        resp = client.get("/health", params={"seat": "local-coder"})
    assert resp.status_code == 500
    assert resp.json()["body"] == "engine dead"
    with patch("saint.server._seat_health", _health_stub({})):
        resp = client.get("/health", params={"seat": "local-coder"})
    assert resp.status_code == 503


def test_health_single_seat_rejects_cloud_and_unknown(tmp_path):
    cfg = _cfg()
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    assert client.get("/health", params={"seat": "cloud-large"}).status_code == 400
    assert client.get("/health", params={"seat": "nope"}).status_code == 404


def test_seat_health_strips_v1_and_maps_wildcard_host():
    from saint.server import _seat_health
    seen = {}

    class _Resp:
        status = 200
        def read(self): return b""
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(url, timeout):
        seen["url"] = url
        return _Resp()

    with patch("urllib.request.urlopen", fake_urlopen):
        out = _seat_health("http://0.0.0.0:8002/v1")
    assert seen["url"] == "http://127.0.0.1:8002/health"
    assert out == {"url": "http://127.0.0.1:8002/health", "code": 200, "body": ""}
    assert _seat_health(None)["code"] is None


def test_health_with_johnny_counts_ready_seats_and_static_only_when_strict(tmp_path):
    """local-coder bound to johnny role `coder` → live endpoint, counted. local-large loading →
    reported, not counted. Static pins (local-small, cloud-small on http://x) advisory unless
    ?strict=1. localhost / 0.0.0.0 collapse onto one probe per seat."""
    from dataclasses import replace
    from saint.johnny import Resolution
    cfg = _cfg()
    cfg.backends["local-coder"] = replace(cfg.backends["local-coder"], johnny_role="coder")
    cfg.backends["local-large"] = replace(cfg.backends["local-large"], johnny_role="large")

    class FakeResolver:
        def resolve(self, target):
            return {"coder": Resolution(seat="s1", endpoint="http://0.0.0.0:8002/v1", model="m",
                                        state="ready", eta_s=None, queue_depth=None),
                    "large": Resolution(seat=None, endpoint=None, model=None,
                                        state="loading", eta_s=30, queue_depth=None)}[target]

    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    app.state.resolver = FakeResolver()
    client = TestClient(app)
    table = {"http://127.0.0.1:8002/v1": (200, ""), "http://x": (None, None)}   # static seat down
    with patch("saint.server._seat_health", _health_stub(table)):
        resp = client.get("/health")
        strict = client.get("/health", params={"strict": 1})
    assert resp.status_code == 200
    by_ep = {s["endpoint"]: s for s in resp.json()["seats"]}
    assert by_ep["http://127.0.0.1:8002/v1"]["counted"] is True and by_ep["http://127.0.0.1:8002/v1"]["ok"] is True
    assert by_ep["http://x"]["counted"] is False and by_ep["http://x"]["ok"] is False
    assert by_ep["http://x"]["state"] == "loading" or by_ep["http://x"]["state"] == "static"
    assert strict.status_code == 503 and strict.json()["status"] == "degraded"


# --------------------------------------------------------------------------- /status

def _inv_stub(*, calls: list, delay_s: float = 0.0):
    """Stand-in for saint.server._johnny_inventory: counts invocations, optionally slow (sync,
    like the real one — /status runs it in a worker thread)."""
    def _fake():
        calls.append(time.monotonic())
        if delay_s:
            time.sleep(delay_s)
        return ({"glm-4.7-flash": {"context": 131072, "state": "ready", "gpus": ["GPU 0"]}},
                "coder", {"GPU 0"})
    return _fake


def test_status_caches_johnny_inventory_for_the_ttl(tmp_path):
    """Two /status calls inside the TTL shell out to johnny ONCE; invalidating the cache
    (app.state.johnny_inv = None) makes the next one refresh again."""
    app = build_app(_cfg(), db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    calls: list[float] = []
    with patch("saint.server._johnny_inventory", _inv_stub(calls=calls)):
        assert client.get("/status").status_code == 200
        assert client.get("/status").status_code == 200
        assert len(calls) == 1, "inventory re-run inside the TTL"
        assert app.state.johnny_inv is not None and app.state.johnny_inv[1][1] == "coder"

        app.state.johnny_inv = None                     # invalidate (stale/forced refresh)
        assert client.get("/status").json()["profile"] == "coder"
        assert len(calls) == 2, "inventory not refreshed after invalidation"


@pytest.mark.anyio
async def test_status_does_not_block_the_event_loop(tmp_path):
    """The ~1 s johnny shell-out must not stall the loop: with the inventory patched to sleep
    0.5 s, /status and a 0.05 s marker start together and the marker must finish FIRST — only
    true if the sleep ran off the loop (asyncio.to_thread) instead of inside the handler."""
    import httpx

    app = build_app(_cfg(), db_path=tmp_path / "log.sqlite")
    calls: list[float] = []
    order: list[str] = []

    async def _marker():
        await asyncio.sleep(0.05)
        order.append("marker")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        with patch("saint.server._johnny_inventory", _inv_stub(calls=calls, delay_s=0.5)):
            async with asyncio.timeout(10):                       # per-test deadline
                t0 = time.monotonic()
                marker = asyncio.create_task(_marker())
                resp = await client.get("/status")
                order.append("status")
                await marker
                assert resp.status_code == 200
                assert order == ["marker", "status"], order
                assert time.monotonic() - t0 >= 0.4, "the inventory sleep was skipped, not off-loop"


def test_status_response_shape_is_unchanged(tmp_path):
    """The cache must not change the response: same keys, and the inventory still feeds
    profile / per-seat context and GPU count."""
    app = build_app(_cfg(), db_path=tmp_path / "log.sqlite")
    client = TestClient(app)
    calls: list[float] = []
    with patch("saint.server._johnny_inventory", _inv_stub(calls=calls)):
        body = client.get("/status").json()
    assert set(body) == {"profile", "choices", "toolwatch"}
    assert body["profile"] == "coder"
    ids = {c["id"] for c in body["choices"]}
    assert "saint-auto" in ids and "saint-cloud-large" in ids
    cloud = next(c for c in body["choices"] if c["id"] == "saint-cloud-large")
    assert cloud["kind"] == "cloud" and cloud["rank"] >= 100


def _static_cfg(status_code: int = 200):
    """_cfg() plus two static LOCAL seats with no johnny binding: local-lite2 answers /v1/models
    on a real loopback HTTP server (status_code: 401 == a seat launched with --api-key),
    local-dead2 points at a port nothing listens on."""
    from dataclasses import replace
    cfg = _cfg()
    srv = _ModelsServer(status_code=status_code)
    port_up = srv.port
    with socket.socket() as s:                  # a port nothing listens on
        s.bind(("127.0.0.1", 0))
        port_down = s.getsockname()[1]
    cfg.backends["local-lite2"] = BackendConfig(
        name="local-lite2", provider="openai", model="lite2", api_key_env=None, api_key="x",
        base_url=f"http://localhost:{port_up}/v1", aliases=(), timeout_s=5)
    cfg.backends["local-dead2"] = BackendConfig(
        name="local-dead2", provider="openai", model="dead2", api_key_env=None, api_key="x",
        base_url=f"http://127.0.0.1:{port_down}/v1", aliases=(), timeout_s=5)
    cfg.backends["poolup"] = BackendConfig(
        name="poolup", provider=None, model=None, api_key_env=None, api_key=None, base_url=None,
        aliases=(), timeout_s=60, pool=("local-lite2", "local-dead2"))
    cfg.backends["pooldown"] = BackendConfig(
        name="pooldown", provider=None, model=None, api_key_env=None, api_key=None, base_url=None,
        aliases=(), timeout_s=60, pool=("local-dead2",))
    # a REMOTE static openai-provider backend (RFC5737 doc range): kind "backend", never probed.
    cfg.backends["cloud-remote"] = BackendConfig(
        name="cloud-remote", provider="openai", model="gpt-x", api_key_env=None, api_key="k",
        base_url="https://api.deepseek.com/v1", aliases=(), timeout_s=5)
    cfg.routing.policy["normal"] = {}        # every cell defaults to default_on_failure: never route here
    return cfg, srv


def _status_states(client) -> dict[str, str]:
    calls: list[float] = []
    with patch("saint.server._johnny_inventory", _inv_stub(calls=calls)):
        body = client.get("/status").json()
    assert body["profile"] == "coder"                 # the inventory stub still ran -> full path
    return {c["id"]: c["state"] for c in body["choices"]}


def test_status_static_local_seat_reports_down_when_stopped(tmp_path):
    """A static local seat with no johnny binding is ready only if its /v1/models answers 200:
    local-lite2 (server up) ready, local-dead2 (closed port) down — not the old unconditional
    "ready" that made a stopped seat look routable."""
    cfg, srv = _static_cfg()
    try:
        app = build_app(cfg, db_path=tmp_path / "log.sqlite")
        states = _status_states(TestClient(app))
        assert states["saint-local-lite2"] == "ready" and states["saint-local-dead2"] == "down"
        assert next(c for c in TestClient(app).get("/status").json()["choices"]
                    if c["id"] == "saint-local-lite2")["kind"] == "local"
    finally:
        srv.shutdown()


def test_status_pool_state_is_any_member_ready(tmp_path):
    """A pool is ready when ANY member entry is ready (it walks its members), down when none is
    — read off the member entries, so johnny-bound and static members need no extra probe."""
    cfg, srv = _static_cfg()
    try:
        app = build_app(cfg, db_path=tmp_path / "log.sqlite")
        states = _status_states(TestClient(app))
        assert states["saint-poolup"] == "ready"      # one member up is enough
        assert states["saint-pooldown"] == "down"     # its only member is stopped
    finally:
        srv.shutdown()


def test_status_cloud_backend_stays_ready_and_is_never_probed(tmp_path):
    """Probing is for local seats only: cloud/remote backends keep state="ready" and must not be
    reached for (a 2 s probe per cloud backend would stall /status for no reason). A johnny-bound
    backend is judged by its resolution, not by a probe of its static base_url."""
    from dataclasses import replace
    from saint.johnny import Resolution
    cfg, srv = _static_cfg()
    cfg.backends["local-coder"] = replace(cfg.backends["local-coder"], johnny_role="coder")

    class FakeResolver:
        def resolve(self, target):
            return Resolution(seat="s1", endpoint=f"http://127.0.0.1:{srv.port}/v1", model="glm",
                              state="loading", eta_s=None, queue_depth=None)

    def _no_cloud_probe(endpoint):
        assert "deepseek.com" not in (endpoint or ""), f"remote backend probed: {endpoint}"
        return srv.probe(endpoint)

    try:
        app = build_app(cfg, db_path=tmp_path / "log.sqlite")
        app.state.resolver = FakeResolver()
        with patch("saint.server._seat_up", side_effect=_no_cloud_probe) as probe:
            states = _status_states(TestClient(app))
        assert states["saint-cloud-large"] == "ready" and states["saint-cloud-remote"] == "ready"
        assert states["saint-local-coder"] == "loading"    # johnny's answer, not a probe's
        probed = {c.args[0] for c in probe.call_args_list}
        assert cfg.backends["cloud-remote"].base_url not in probed, probed
        assert len(probed) == 2 and srv.url in probed and cfg.backends["local-dead2"].base_url in probed
        assert states["saint-local-lite2"] == "ready" and states["saint-local-dead2"] == "down"
    finally:
        srv.shutdown()


def test_status_static_seat_answering_401_is_ready(tmp_path):
    """A seat launched with --api-key answers 401 to an unauthenticated /v1/models while serving
    fine: an HTTP answer at all means the server is UP, so it stays "ready". Only a seat that does
    not answer at all (closed port) is "down"."""
    cfg, srv = _static_cfg(status_code=401)
    try:
        app = build_app(cfg, db_path=tmp_path / "log.sqlite")
        states = _status_states(TestClient(app))
        assert states["saint-local-lite2"] == "ready", "401 from a live seat read as down"
        assert states["saint-local-dead2"] == "down"
    finally:
        srv.shutdown()


def test_status_probes_static_seats_once_per_ttl(tmp_path):
    """The probe answers are cached for _STATIC_UP_TTL_S like the johnny inventory: two /status
    calls inside the TTL probe each endpoint ONCE, and invalidating the cache re-probes."""
    from saint.server import _STATIC_UP_TTL_S
    cfg, srv = _static_cfg()
    calls: list[str] = []

    def _counted(endpoint):
        calls.append(endpoint)
        return srv.probe(endpoint)

    try:
        app = build_app(cfg, db_path=tmp_path / "log.sqlite")
        with patch("saint.server._seat_up", side_effect=_counted):
            states = _status_states(TestClient(app))
            assert states["saint-local-lite2"] == "ready" and states["saint-local-dead2"] == "down"
            states = _status_states(TestClient(app))
            assert states["saint-local-lite2"] == "ready" and states["saint-local-dead2"] == "down"
            assert len(calls) == 2, f"probed {len(calls)} times inside the {_STATIC_UP_TTL_S} s TTL"
            app.state.static_ups = None                 # invalidate -> next /status re-probes
            _status_states(TestClient(app))
            assert len(calls) == 4, "cache invalidation did not trigger a re-probe"
    finally:
        srv.shutdown()


def test_status_locality_is_decided_by_the_host_address(tmp_path):
    """Only a literal loopback/private address (or "localhost") is a local seat to probe: ::1 and
    10.0.0.5 are, and a HOSTNAME that merely looks like one is not — "192.168.evil.com" resolves
    wherever its DNS says, so probing it would put a round trip (and a 2 s timeout) on /status."""
    from dataclasses import replace
    cfg, srv = _static_cfg()
    cfg.backends["lan-seat"] = replace(cfg.backends["local-dead2"], name="lan-seat",
                                       base_url="http://10.0.0.5:9/v1")
    cfg.backends["v6-seat"] = replace(cfg.backends["local-dead2"], name="v6-seat",
                                      base_url="http://[::1]:9/v1")
    cfg.backends["evil"] = replace(cfg.backends["local-dead2"], name="evil",
                                   base_url="http://192.168.evil.com/v1")
    seen: list[str] = []

    def _probe(endpoint):
        seen.append(endpoint or "")
        return False

    try:
        app = build_app(cfg, db_path=tmp_path / "log.sqlite")
        with patch("saint.server._seat_up", side_effect=_probe):
            states = _status_states(TestClient(app))
        assert {"http://10.0.0.5:9/v1", "http://[::1]:9/v1", cfg.backends["local-dead2"].base_url} <= set(seen), seen
        assert cfg.backends["evil"].base_url not in seen, "a hostname was probed as if local"
        assert states["saint-lan-seat"] == "down" and states["saint-v6-seat"] == "down"
        assert states["saint-evil"] == "ready"          # not probed -> the unconditional cloud-style "ready"
    finally:
        srv.shutdown()


def test_status_johnny_seat_falls_back_to_config_context(tmp_path):
    """A johnny-bound seat whose served window is unknown (the probe finds no max_model_len) and whose
    model johnny has no context for reports the backend config's `context`, not null: saint-agent
    sizes a job's window from this number (2026-12-16: the llama.cpp uncensored seat showed null)."""
    from dataclasses import replace
    from saint.johnny import Resolution
    cfg = _cfg()
    cfg.backends["local-coder"] = replace(cfg.backends["local-coder"], johnny_role="coder", context=131072)

    class FakeResolver:
        def resolve(self, target):
            return Resolution(seat="s1", endpoint="http://0.0.0.0:8122/v1", model="not-in-inventory",
                              state="ready", eta_s=None, queue_depth=None)

    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    app.state.resolver = FakeResolver()
    calls: list[float] = []
    with patch("saint.server._johnny_inventory", _inv_stub(calls=calls)), \
         patch("saint.server._seat_maxlen", return_value=None):
        entries = {e["id"]: e for e in TestClient(app).get("/status").json()["choices"]}
    assert entries["saint-local-coder"]["context"] == 131072
