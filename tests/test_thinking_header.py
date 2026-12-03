"""`X-Inference-Thinking` - a client's thinking request on a LOCAL seat.

Same header family as X-Inference-Origin/-Job/-Session (saint/usage.py): SAINT reads it, it is
never forwarded upstream. Its value becomes vLLM `chat_template_kwargs`, merged PER KEY between
the backend's config defaults and the client's own body value, and only for an OpenAI-compatible
backend on a LOCAL host - a cloud provider rejects the key and somebody else's OpenAI-compatible
endpoint is not ours to reconfigure. The response answers with what the header actually
contributed: `X-Inference-Thinking-Applied`.

Parsing, mapping, precedence and eligibility are pure functions in saint/thinking.py; the
endpoint tests below only wire them up.
"""
import json
import os
from dataclasses import replace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from saint.config import BackendConfig
from saint.server import build_app
from saint.thinking import (applied_thinking_header, merge_thinking_kwargs, parse_thinking_header,
                            reset_bad_value_log, thinking_eligible)
from tests.test_router import _cfg

APPLIED = "x-inference-thinking-applied"

_LOCAL = "http://127.0.0.1:8002/v1"
_REMOTE = "https://routellm.abacus.ai/v1"


def _backend(name="seat", provider="openai", base_url=_LOCAL, ctk=(), **kw):
    return BackendConfig(name=name, provider=provider, model="m", api_key_env=None, api_key="x",
                         base_url=base_url, aliases=(), timeout_s=10, chat_template_kwargs=ctk, **kw)


# --- 1. mapping ---------------------------------------------------------------

def test_off_maps_to_enable_thinking_false():
    assert parse_thinking_header("off") == {"enable_thinking": False}


@pytest.mark.parametrize("level", ["low", "medium", "high", "xhigh"])
def test_levels_map_to_enable_thinking_plus_effort(level):
    assert parse_thinking_header(level) == {"enable_thinking": True, "reasoning_effort": level}


@pytest.mark.parametrize("raw,want", [
    ("  HIGH\t", {"enable_thinking": True, "reasoning_effort": "high"}),
    ("XHigh", {"enable_thinking": True, "reasoning_effort": "xhigh"}),
    (" MeDiUm ", {"enable_thinking": True, "reasoning_effort": "medium"}),
    ("OFF", {"enable_thinking": False}),
])
def test_case_and_whitespace_are_ignored(raw, want):
    assert parse_thinking_header(raw) == want


@pytest.mark.parametrize("raw", [None, "", "   ", "default", "DEFAULT"])
def test_default_empty_and_absent_apply_nothing(raw):
    assert parse_thinking_header(raw) is None


def test_bad_value_applies_nothing_and_logs_once_per_process(capsys):
    reset_bad_value_log()
    capsys.readouterr()
    for _ in range(5):
        assert parse_thinking_header("sideways") is None
    out = capsys.readouterr().out
    warned = [ln for ln in out.splitlines() if "sideways" in ln]
    assert len(warned) == 1
    assert "x-inference-thinking" in warned[0]
    reset_bad_value_log()                       # a fresh process would warn about it again
    capsys.readouterr()
    assert parse_thinking_header("sideways") is None
    assert "sideways" in capsys.readouterr().out


def test_the_bad_value_warning_set_stays_bounded(capsys):
    """The set is keyed by client-supplied text, so it is capped — and a value already warned
    about never warns twice inside one cap."""
    reset_bad_value_log()
    capsys.readouterr()
    for i in range(250):
        parse_thinking_header(f"junk-{i}")
    out = capsys.readouterr().out
    assert len([ln for ln in out.splitlines() if "junk-" in ln]) <= 100
    reset_bad_value_log()
    capsys.readouterr()
    assert parse_thinking_header("off") is not None      # a good value never warns
    assert capsys.readouterr().out == ""


def test_a_different_bad_value_warns_separately(capsys):
    reset_bad_value_log()
    capsys.readouterr()
    assert parse_thinking_header("turbo") is None
    assert parse_thinking_header("ultra") is None
    out = capsys.readouterr().out
    assert len([ln for ln in out.splitlines() if "turbo" in ln]) == 1
    assert len([ln for ln in out.splitlines() if "ultra" in ln]) == 1


# --- 2. precedence: client body > header > backend default, per key -----------

def test_merge_header_fills_what_the_backend_default_left_out():
    assert merge_thinking_kwargs({"reasoning_effort": "medium"},
                                 {"enable_thinking": True}, None) == {
        "reasoning_effort": "medium", "enable_thinking": True}


def test_merge_beats_the_backend_default_per_key():
    assert merge_thinking_kwargs({"reasoning_effort": "medium", "add_generation_prompt": True},
                                 {"reasoning_effort": "high"}, None) == {
        "reasoning_effort": "high", "add_generation_prompt": True}


def test_merge_client_body_beats_the_header_per_key():
    assert merge_thinking_kwargs({}, {"enable_thinking": True, "reasoning_effort": "medium"},
                                 {"reasoning_effort": "high"}) == {
        "enable_thinking": True, "reasoning_effort": "high"}


def test_merge_client_body_beats_everything_and_defaults_survive():
    assert merge_thinking_kwargs({"enable_thinking": False, "add_generation_prompt": True},
                                 {"enable_thinking": True, "reasoning_effort": "low"},
                                 {"enable_thinking": True}) == {
        "enable_thinking": True, "add_generation_prompt": True, "reasoning_effort": "low"}


def test_merge_no_header_is_the_old_two_layer_rule():
    assert merge_thinking_kwargs({"reasoning_effort": "medium"}, None,
                                 {"enable_thinking": False}) == {
        "reasoning_effort": "medium", "enable_thinking": False}


def test_merge_does_not_mutate_the_backend_defaults():
    defaults = {"reasoning_effort": "medium"}
    out = merge_thinking_kwargs(defaults, {"reasoning_effort": "high"}, None)
    assert defaults == {"reasoning_effort": "medium"} and out is not defaults


def test_shape_request_three_layer_merge():
    from saint.backends import _shape_request
    b = _backend(ctk=(("reasoning_effort", "medium"),))
    k = _shape_request(b, {"model": "m", "messages": []},
                       {"enable_thinking": True, "reasoning_effort": "high"})
    assert k["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True,
                                                       "reasoning_effort": "high"}


def test_shape_request_client_body_key_still_wins_over_the_header():
    from saint.backends import _shape_request
    b = _backend(ctk=(("reasoning_effort", "medium"),))
    k = _shape_request(b, {"model": "m", "messages": [],
                           "chat_template_kwargs": {"reasoning_effort": "low"}},
                       {"enable_thinking": True, "reasoning_effort": "high"})
    assert k["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True,
                                                       "reasoning_effort": "low"}


def test_shape_request_non_dict_client_value_untouched_and_header_not_applied():
    from saint.backends import _shape_request
    b = _backend(ctk=(("reasoning_effort", "medium"),))
    k = _shape_request(b, {"model": "m", "messages": [], "chat_template_kwargs": ["nope"]},
                       {"enable_thinking": False})
    assert k["extra_body"] == {"chat_template_kwargs": ["nope"]}


def test_shape_request_without_header_kwargs_is_unchanged():
    from saint.backends import _shape_request
    k = _shape_request(_backend(ctk=(("reasoning_effort", "medium"),)),
                       {"model": "m", "messages": [], "chat_template_kwargs": {}})
    assert k["extra_body"] == {"chat_template_kwargs": {"reasoning_effort": "medium"}}


# --- applied-string ----------------------------------------------------------

@pytest.mark.parametrize("header,want", [
    ({"enable_thinking": False}, "enable_thinking=false"),
    ({"enable_thinking": True, "reasoning_effort": "high"}, "reasoning_effort=high"),
    (None, "none"),
    ({}, "none"),
])
def test_applied_string(header, want):
    assert applied_thinking_header(header, None) == want


def test_applied_string_reports_only_what_the_header_contributed():
    # header `medium` against a body that already pinned reasoning_effort: only enable_thinking
    # is the header's doing.
    assert applied_thinking_header({"enable_thinking": True, "reasoning_effort": "medium"},
                                   {"reasoning_effort": "high"}) == "enable_thinking=true"
    # ...and when the body set BOTH keys, the header contributed nothing.
    assert applied_thinking_header({"enable_thinking": True, "reasoning_effort": "medium"},
                                   {"reasoning_effort": "high", "enable_thinking": False}) == "none"
    # a non-dict client value is passed through untouched, so the header never applied.
    assert applied_thinking_header({"enable_thinking": False}, ["nope"]) == "none"
    assert applied_thinking_header({"enable_thinking": False}, {}) == "enable_thinking=false"


# --- 3. eligibility: only an OpenAI-compatible backend on a LOCAL host --------

@pytest.mark.parametrize("url", [
    "http://localhost:8002/v1", "http://127.0.0.1:8002/v1", "http://127.9.9.9:8000/v1",
    "http://[::1]:8002/v1", "http://192.168.1.40:8000/v1", "http://10.0.0.5:8000/v1",
    "http://172.16.0.9:8000/v1", "http://box.home.arpa:8000/v1", "http://fourteen:8002/v1",
    "http://0.0.0.0:8002/v1",                       # a seat bound to every interface is local
])
def test_local_openai_backends_are_eligible(url):
    assert thinking_eligible(_backend(base_url=url))


@pytest.mark.parametrize("provider", ["anthropic", "bedrock"])
def test_cloud_providers_are_not_eligible(provider):
    assert not thinking_eligible(_backend(provider=provider, base_url=None))
    assert not thinking_eligible(_backend(provider=provider, base_url=_LOCAL))


@pytest.mark.parametrize("url", [
    _REMOTE, "https://api.fireworks.ai/inference/v1", "https://vllm.example.com/v1",
    "http://8.8.8.8:8000/v1", "http://169.254.10.10:8000/v1",
])
def test_remote_openai_compatible_endpoints_are_not_eligible(url):
    assert not thinking_eligible(_backend(base_url=url))


def test_missing_provider_or_url_is_not_eligible():
    assert not thinking_eligible(_backend(provider=None, base_url=_LOCAL))
    assert not thinking_eligible(_backend(base_url=None, johnny_only=True))
    assert not thinking_eligible(_backend(base_url="not a url"))


async def test_ineligible_backends_never_receive_the_kwargs():
    from saint.backends import call_backend
    for b in (_backend(provider="anthropic", base_url=None),
              _backend(provider="bedrock", base_url=None, aws_region="us-east-1"),
              _backend(base_url=_REMOTE)):
        acompletion = AsyncMock(return_value={"choices": []})
        with patch("saint.backends.litellm.acompletion", acompletion):
            await call_backend(b, messages=[{"role": "user", "content": "hi"}], stream=False,
                               thinking_kwargs={"enable_thinking": True, "reasoning_effort": "low"})
        kw = acompletion.call_args.kwargs
        assert "chat_template_kwargs" not in kw.get("extra_body", {})
        assert "chat_template_kwargs" not in kw


async def test_eligible_backend_receives_them_on_the_chat_path():
    from saint.backends import call_backend
    acompletion = AsyncMock(return_value={"choices": []})
    with patch("saint.backends.litellm.acompletion", acompletion):
        await call_backend(_backend(), messages=[{"role": "user", "content": "hi"}], stream=False,
                           thinking_kwargs={"enable_thinking": False})
    assert acompletion.call_args.kwargs["extra_body"]["chat_template_kwargs"] == {
        "enable_thinking": False}


async def test_eligible_backend_receives_them_on_the_messages_path():
    from saint.backends import call_backend_messages
    acreate = AsyncMock(return_value={"id": "msg_01", "content": []})
    with patch("saint.backends.litellm.anthropic.messages.acreate", acreate):
        await call_backend_messages(_backend(), params={"max_tokens": 50, "messages": []},
                                    stream=False, thinking_kwargs={"enable_thinking": False})
    assert acreate.call_args.kwargs["extra_body"]["chat_template_kwargs"] == {
        "enable_thinking": False}


def test_a_cloud_messages_backend_never_gets_them():
    """The Messages surface reaches an openai seat through litellm's bridge, which has no
    chat_template_kwargs field at all — the header must not appear there either."""
    from saint.backends import _shape_request
    for b in (_backend(provider="anthropic", base_url=None), _backend(base_url=_REMOTE)):
        k = _shape_request(b, {"model": "m", "max_tokens": 50, "messages": []},
                           {"enable_thinking": False})
        assert "chat_template_kwargs" not in k
        assert "chat_template_kwargs" not in k.get("extra_body", {})


# --- 4. endpoints -------------------------------------------------------------

_CHAT_OK = {"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}}
_MSG_OK = {"id": "msg_01", "type": "message", "role": "assistant", "model": "m",
           "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn",
           "usage": {"input_tokens": 5, "output_tokens": 2}}


class _FakeChunks:
    """Minimal stand-in for litellm's CustomStreamWrapper."""

    def __init__(self, chunks):
        self._it = iter(chunks)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration


def _cfg_local_seat(local=True, base_url=None):
    """The shared test config with `local-coder` pointed at a real-looking seat URL (the stock
    fixture's `http://x` is neither local nor remote — eligibility needs an honest host)."""
    cfg = _cfg()
    backends = dict(cfg.backends)
    backends["local-coder"] = replace(backends["local-coder"],
                                      base_url=base_url or (_LOCAL if local else _REMOTE))
    return replace(cfg, backends=backends)


def _client(cfg, tmp_path):
    app = build_app(cfg, db_path=tmp_path / "log.sqlite")
    return TestClient(app)


def _chat_body(**extra):
    return {"model": "saint-local-coder", "messages": [{"role": "user", "content": "hi"}], **extra}


def test_chat_completions_applies_header_and_reports_it(tmp_path):
    client = _client(_cfg_local_seat(), tmp_path)
    acompletion = AsyncMock(return_value=_CHAT_OK)
    with patch("saint.backends.litellm.acompletion", acompletion):
        resp = client.post("/v1/chat/completions", json=_chat_body(),
                           headers={"x-inference-thinking": "high"})
    assert resp.status_code == 200
    assert acompletion.call_args.kwargs["extra_body"]["chat_template_kwargs"] == {
        "enable_thinking": True, "reasoning_effort": "high"}
    assert resp.headers[APPLIED] == "reasoning_effort=high"


def test_chat_completions_off(tmp_path):
    client = _client(_cfg_local_seat(), tmp_path)
    acompletion = AsyncMock(return_value=_CHAT_OK)
    with patch("saint.backends.litellm.acompletion", acompletion):
        resp = client.post("/v1/chat/completions", json=_chat_body(),
                           headers={"X-Inference-Thinking": " off "})
    assert acompletion.call_args.kwargs["extra_body"]["chat_template_kwargs"] == {
        "enable_thinking": False}
    assert resp.headers[APPLIED] == "enable_thinking=false"


def test_chat_completions_client_body_beats_the_header_per_key(tmp_path):
    client = _client(_cfg_local_seat(), tmp_path)
    acompletion = AsyncMock(return_value=_CHAT_OK)
    with patch("saint.backends.litellm.acompletion", acompletion):
        resp = client.post("/v1/chat/completions",
                           json=_chat_body(chat_template_kwargs={"reasoning_effort": "low"}),
                           headers={"x-inference-thinking": "medium"})
    assert acompletion.call_args.kwargs["extra_body"]["chat_template_kwargs"] == {
        "enable_thinking": True, "reasoning_effort": "low"}
    assert resp.headers[APPLIED] == "enable_thinking=true"


def test_the_header_beats_the_backend_default_per_key(tmp_path):
    cfg = _cfg_local_seat()
    backends = dict(cfg.backends)
    backends["local-coder"] = replace(backends["local-coder"],
                                      chat_template_kwargs=(("reasoning_effort", "low"),))
    client = _client(replace(cfg, backends=backends), tmp_path)
    acompletion = AsyncMock(return_value=_CHAT_OK)
    with patch("saint.backends.litellm.acompletion", acompletion):
        resp = client.post("/v1/chat/completions", json=_chat_body(),
                           headers={"x-inference-thinking": "high"})
    assert acompletion.call_args.kwargs["extra_body"]["chat_template_kwargs"] == {
        "enable_thinking": True, "reasoning_effort": "high"}
    assert resp.headers[APPLIED] == "reasoning_effort=high"


def test_chat_completions_non_dict_client_value_untouched(tmp_path):
    client = _client(_cfg_local_seat(), tmp_path)
    acompletion = AsyncMock(return_value=_CHAT_OK)
    with patch("saint.backends.litellm.acompletion", acompletion):
        resp = client.post("/v1/chat/completions", json=_chat_body(chat_template_kwargs=["nope"]),
                           headers={"x-inference-thinking": "off"})
    assert acompletion.call_args.kwargs["extra_body"]["chat_template_kwargs"] == ["nope"]
    assert resp.headers[APPLIED] == "none"


@pytest.mark.parametrize("value", ["default", "", "sideways"])
def test_chat_completions_reports_none_for_default_empty_and_bad(tmp_path, value):
    reset_bad_value_log()
    client = _client(_cfg_local_seat(), tmp_path)
    with patch("saint.backends.litellm.acompletion", AsyncMock(return_value=_CHAT_OK)):
        resp = client.post("/v1/chat/completions", json=_chat_body(),
                           headers={"x-inference-thinking": value})
    assert resp.headers[APPLIED] == "none"


def test_chat_completions_without_the_header_emits_nothing(tmp_path):
    client = _client(_cfg_local_seat(), tmp_path)
    acompletion = AsyncMock(return_value=_CHAT_OK)
    with patch("saint.backends.litellm.acompletion", acompletion):
        resp = client.post("/v1/chat/completions", json=_chat_body())
    assert APPLIED not in resp.headers
    assert "chat_template_kwargs" not in acompletion.call_args.kwargs.get("extra_body", {})


def test_chat_completions_streaming_carries_kwargs_and_the_response_header(tmp_path):
    client = _client(_cfg_local_seat(), tmp_path)
    chunks = [{"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]},
              {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
    acompletion = AsyncMock(return_value=_FakeChunks(chunks))
    with patch("saint.backends.litellm.acompletion", acompletion):
        with client.stream("POST", "/v1/chat/completions",
                           json={**_chat_body(), "stream": True},
                           headers={"x-inference-thinking": "low"}) as resp:
            headers = dict(resp.headers)
            text = "".join(resp.iter_text())
    assert "hi" in text and "data: [DONE]" in text
    assert acompletion.call_args.kwargs["extra_body"]["chat_template_kwargs"] == {
        "enable_thinking": True, "reasoning_effort": "low"}
    assert headers[APPLIED] == "reasoning_effort=low"


def test_chat_completions_streaming_without_the_header_emits_nothing(tmp_path):
    client = _client(_cfg_local_seat(), tmp_path)
    chunks = [{"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}]}]
    with patch("saint.backends.litellm.acompletion",
               AsyncMock(return_value=_FakeChunks(chunks))):
        with client.stream("POST", "/v1/chat/completions",
                           json={**_chat_body(), "stream": True}) as resp:
            headers = dict(resp.headers)
            resp.read()
    assert APPLIED not in headers


def test_messages_endpoint_applies_header_and_reports_it(tmp_path):
    client = _client(_cfg_local_seat(), tmp_path)
    acreate = AsyncMock(return_value=_MSG_OK)
    with patch("saint.backends.litellm.anthropic.messages.acreate", acreate):
        resp = client.post("/v1/messages",
                           json={"model": "saint-local-coder", "max_tokens": 50,
                                 "messages": [{"role": "user", "content": "hi"}]},
                           headers={"x-inference-thinking": "xhigh"})
    assert resp.status_code == 200
    kw = acreate.call_args.kwargs
    assert kw["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True,
                                                        "reasoning_effort": "xhigh"}
    assert resp.headers[APPLIED] == "reasoning_effort=xhigh"


def test_messages_endpoint_off(tmp_path):
    client = _client(_cfg_local_seat(), tmp_path)
    acreate = AsyncMock(return_value=_MSG_OK)
    with patch("saint.backends.litellm.anthropic.messages.acreate", acreate):
        resp = client.post("/v1/messages",
                           json={"model": "saint-local-coder", "max_tokens": 50,
                                 "messages": [{"role": "user", "content": "hi"}]},
                           headers={"x-inference-thinking": "off"})
    assert acreate.call_args.kwargs["extra_body"]["chat_template_kwargs"] == {
        "enable_thinking": False}
    assert resp.headers[APPLIED] == "enable_thinking=false"


def test_messages_endpoint_streaming_carries_kwargs_and_the_response_header(tmp_path):
    client = _client(_cfg_local_seat(), tmp_path)
    sse = [b'event: message_start\ndata: {"type":"message_start","message":{"usage":'
           b'{"input_tokens":5,"output_tokens":0}}}\n\n',
           b'event: message_stop\ndata: {"type":"message_stop"}\n\n']

    class _Bytes:
        def __init__(self, chunks):
            self._it = iter(chunks)

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self._it)
            except StopIteration:
                raise StopAsyncIteration

    acreate = AsyncMock(return_value=_Bytes(sse))
    with patch("saint.backends.litellm.anthropic.messages.acreate", acreate):
        with client.stream("POST", "/v1/messages",
                           json={"model": "saint-local-coder", "max_tokens": 50, "stream": True,
                                 "messages": [{"role": "user", "content": "hi"}]},
                           headers={"x-inference-thinking": "medium"}) as resp:
            headers = dict(resp.headers)
            raw = b"".join(resp.iter_bytes())
    assert b"message_stop" in raw
    assert acreate.call_args.kwargs["extra_body"]["chat_template_kwargs"] == {
        "enable_thinking": True, "reasoning_effort": "medium"}
    assert headers[APPLIED] == "reasoning_effort=medium"


def test_messages_endpoint_without_the_header_emits_nothing(tmp_path):
    client = _client(_cfg_local_seat(), tmp_path)
    acreate = AsyncMock(return_value=_MSG_OK)
    with patch("saint.backends.litellm.anthropic.messages.acreate", acreate):
        resp = client.post("/v1/messages",
                           json={"model": "saint-local-coder", "max_tokens": 50,
                                 "messages": [{"role": "user", "content": "hi"}]})
    assert APPLIED not in resp.headers
    assert "chat_template_kwargs" not in acreate.call_args.kwargs.get("extra_body", {})


def test_the_header_is_never_forwarded_upstream(tmp_path):
    """Like its X-Inference family: SAINT reads it, nothing else sees it."""
    client = _client(_cfg_local_seat(), tmp_path)
    acompletion = AsyncMock(return_value=_CHAT_OK)
    acreate = AsyncMock(return_value=_MSG_OK)
    with patch("saint.backends.litellm.acompletion", acompletion), \
         patch("saint.backends.litellm.anthropic.messages.acreate", acreate):
        client.post("/v1/chat/completions", json=_chat_body(),
                    headers={"x-inference-thinking": "medium"})
        client.post("/v1/messages", json={"model": "saint-local-coder", "max_tokens": 50,
                                          "messages": [{"role": "user", "content": "hi"}]},
                    headers={"x-inference-thinking": "medium"})
    for mock in (acompletion, acreate):
        flat = json.dumps(mock.call_args.kwargs, default=str)
        assert "inference-thinking" not in flat.lower()
        assert "reasoning_effort" in flat       # ...but its effect did go upstream


def test_cloud_backend_ignores_the_header_entirely(tmp_path):
    client = _client(_cfg(), tmp_path)          # cloud-large = anthropic
    acreate = AsyncMock(return_value=_MSG_OK)
    with patch("saint.backends.litellm.anthropic.messages.acreate", acreate):
        resp = client.post("/v1/messages",
                           json={"model": "saint-cloud-large", "max_tokens": 50,
                                 "messages": [{"role": "user", "content": "hi"}]},
                           headers={"x-inference-thinking": "off"})
    assert resp.headers[APPLIED] == "none"
    assert "chat_template_kwargs" not in acreate.call_args.kwargs
    assert "chat_template_kwargs" not in acreate.call_args.kwargs.get("extra_body", {})


def test_remote_openai_compatible_backend_ignores_the_header(tmp_path):
    client = _client(_cfg_local_seat(local=False), tmp_path)
    acompletion = AsyncMock(return_value=_CHAT_OK)
    with patch("saint.backends.litellm.acompletion", acompletion):
        resp = client.post("/v1/chat/completions", json=_chat_body(),
                           headers={"x-inference-thinking": "high"})
    assert resp.headers[APPLIED] == "none"
    assert "chat_template_kwargs" not in acompletion.call_args.kwargs.get("extra_body", {})


def test_a_bedrock_backend_ignores_the_header(tmp_path):
    cfg = _cfg()
    backends = dict(cfg.backends)
    backends["bedrock-sonnet"] = BackendConfig(
        name="bedrock-sonnet", provider="bedrock", model="global.anthropic.claude-sonnet-5",
        api_key_env=None, api_key=None, base_url=None, aliases=(), timeout_s=60,
        aws_region="us-east-1")
    client = _client(replace(cfg, backends=backends), tmp_path)
    acreate = AsyncMock(return_value=_MSG_OK)
    with patch("saint.backends.litellm.anthropic.messages.acreate", acreate):
        resp = client.post("/v1/messages",
                           json={"model": "saint-bedrock-sonnet", "max_tokens": 50,
                                 "messages": [{"role": "user", "content": "hi"}]},
                           headers={"x-inference-thinking": "off"})
    assert resp.headers[APPLIED] == "none"
    assert "chat_template_kwargs" not in acreate.call_args.kwargs.get("extra_body", {})


def test_the_backend_that_FELL_BACK_to_cloud_decides(tmp_path):
    """The seat is down, on_error serves from an anthropic backend: that one is not eligible,
    so the header reports none even though the request asked for a level."""
    cfg = _cfg_local_seat()
    backends = dict(cfg.backends)
    backends["local-coder"] = replace(backends["local-coder"], on_error="cloud-large",
                                      base_url=_LOCAL)
    client = _client(replace(cfg, backends=backends), tmp_path)
    def _seat_down(**kw):
        if str(kw.get("model", "")).startswith("anthropic/"):
            return _CHAT_OK
        raise RuntimeError("seat down")

    acompletion = AsyncMock(side_effect=_seat_down)
    with patch("saint.backends.litellm.acompletion", acompletion):
        resp = client.post("/v1/chat/completions", json=_chat_body(),
                           headers={"x-inference-thinking": "high"})
    assert resp.headers["x-saint-backend"] == "cloud-large"
    assert resp.headers[APPLIED] == "none"


# --- 5. one real end-to-end call (needs a live seat; the gate does not) -------

_E2E_URL = "http://localhost:8002/v1"
_E2E_MODEL = "Qwen3.8-Flash-Next-MXFP4-FP8-GPTQ"


@pytest.mark.skipif(os.environ.get("SAINT_E2E") != "1",
                    reason="needs a real seat on localhost:8002 (run with SAINT_E2E=1)")
def test_e2e_off_really_suppresses_the_thinking_block(tmp_path):
    cfg = _cfg_local_seat(base_url=_E2E_URL)
    backends = dict(cfg.backends)
    backends["local-coder"] = replace(backends["local-coder"], model=_E2E_MODEL, api_key="local",
                                      timeout_s=60)
    client = _client(replace(cfg, backends=backends), tmp_path)
    client.timeout = httpx.Timeout(60.0)        # the seat may take a while to warm up
    resp = client.post("/v1/messages",
                       json={"model": "saint-local-coder", "max_tokens": 64,
                             "messages": [{"role": "user",
                                           "content": "Reply with exactly: thinking-off-ok"}]},
                       headers={"x-inference-thinking": "off"})
    assert resp.status_code == 200, resp.text[:500]
    assert resp.headers[APPLIED] == "enable_thinking=false"
    blocks = [b.get("type") for b in resp.json()["content"]]
    assert "thinking" not in blocks, blocks
