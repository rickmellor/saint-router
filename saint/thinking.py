"""Signed-thinking stripping on a backend switch.

A Claude thinking block carries a `signature` — an HMAC bound to the exact model that
minted it. If a conversation's history is replayed to a DIFFERENT backend (after a routing
reclassification or a dispatch-fallback hop), the receiving Bedrock/Anthropic backend 400s
on the foreign signature. Turn-pinning (conversation affinity) keeps a turn on its minting
backend as an optimization; this is the correctness floor when a switch happens anyway.

Two wire shapes (both handled):
1. typed content blocks: `{"type": "thinking"|"redacted_thinking", ...}` inside a message's
   content list — the /v1/messages (Anthropic) path.
2. top-level assistant keys: `thinking_blocks` / `reasoning_content` — the OpenAI chat
   completions path (litellm surfaces signed thinking there as message-level fields).

Fail-closed: when continuity can't be confirmed (no affinity entry, or the previous
backend differs), strip — losing reasoning context is cheap; a 400 is not.
"""

from __future__ import annotations

from typing import Any

_SIGNATURE_VALIDATING = ("anthropic", "bedrock")
_THINKING_BLOCK_TYPES = ("thinking", "redacted_thinking")
_TOP_LEVEL_THINKING_KEYS = ("thinking_blocks", "reasoning_content")


def should_strip(effective_provider: str, prev_backend: str | None,
                 effective_backend_name: str) -> bool:
    """Strip iff the target validates signatures AND turn continuity is unconfirmed."""
    if effective_provider not in _SIGNATURE_VALIDATING:
        return False
    return prev_backend is None or prev_backend != effective_backend_name


def strip_signed_thinking(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove signed thinking from assistant history (copy-on-write; returns the input
    object unchanged when nothing needed stripping)."""
    changed = False
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") != "assistant":
            out.append(m)
            continue
        new_m = m
        # shape 2: top-level keys
        present = [k for k in _TOP_LEVEL_THINKING_KEYS if k in m]
        if present:
            new_m = {k: v for k, v in m.items() if k not in _TOP_LEVEL_THINKING_KEYS}
            changed = True
        # shape 1: typed content blocks
        content = new_m.get("content")
        if isinstance(content, list):
            filtered = [b for b in content
                        if not (isinstance(b, dict)
                                and b.get("type") in _THINKING_BLOCK_TYPES)]
            if len(filtered) != len(content):
                new_m = {**new_m, "content": filtered}
                changed = True
        out.append(new_m)
    return out if changed else messages


# Models that accept `thinking: {"type": "adaptive"}` (Claude 5 family). Anything else gets the
# param removed — Claude Code sends adaptive for every request, and Haiku 4.5 400s on it.
_ADAPTIVE_OK = ("claude-opus-5", "claude-sonnet-5", "claude-fable-5", "claude-mythos-5")


def shape_thinking_param(params: dict, provider: str, model: str) -> dict:
    """Make the request-level `thinking` param acceptable to the target:
    - non-Anthropic backends: drop it (a local seat's thinking is its own template knob; with
      it present, litellm's bridge re-routes through the OpenAI Responses API, which vLLM only
      half-implements — Claude Code's tool history 400'd there, 2026-08-27);
    - Anthropic/Bedrock models outside the Claude 5 family: drop `adaptive` (400 otherwise)."""
    th = params.get("thinking")
    if not isinstance(th, dict):
        return params
    if provider not in _SIGNATURE_VALIDATING:
        return {k: v for k, v in params.items() if k != "thinking"}
    if th.get("type") == "adaptive" and not any(t in (model or "") for t in _ADAPTIVE_OK):
        return {k: v for k, v in params.items() if k != "thinking"}
    return params


def sanitize_thinking_blocks(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop thinking blocks that can never validate at Anthropic: empty text or no
    signature. A local seat's turn (via litellm's bridge) leaves `{"type":"thinking",
    "thinking":""}` in the client's history; Anthropic rejects the whole request
    ("each thinking block must contain thinking"). Copy-on-write like strip_signed_thinking."""
    changed = False
    out: list[dict[str, Any]] = []
    for m in messages:
        content = m.get("content")
        if m.get("role") == "assistant" and isinstance(content, list):
            keep = []
            for b in content:
                if isinstance(b, dict) and b.get("type") == "thinking" \
                        and (not (b.get("thinking") or "").strip() or not b.get("signature")):
                    changed = True
                    continue
                if isinstance(b, dict) and b.get("type") == "redacted_thinking" and not b.get("data"):
                    changed = True
                    continue
                keep.append(b)
            if len(keep) != len(content):
                m = {**m, "content": keep}
            if not keep:                       # an assistant turn can't be empty — leave a stub
                m = {**m, "content": [{"type": "text", "text": "…"}]}
                changed = True
        out.append(m)
    return out if changed else messages


# ---------------------------------------------------------------- X-Inference-Thinking

# A client's `X-Inference-Thinking` request header (same family as X-Inference-Origin/-Job/-Session,
# saint/usage.py) is how it asks a LOCAL seat for a thinking level without spelling the vLLM
# `chat_template_kwargs` extension: `off` kills thinking, a level names one. Like its family it is
# bookkeeping for SAINT — it is NEVER forwarded upstream; it only ever becomes template kwargs.
THINKING_HEADER = "x-inference-thinking"
APPLIED_HEADER = "x-inference-thinking-applied"
_LEVELS = ("low", "medium", "high", "xhigh")
_BAD_VALUE_LOGGED: set[str] = set()       # one warning per distinct bad value per process
_BAD_VALUE_LOG_MAX = 100                  # the set is keyed by client-supplied text: bounded, so
                                          # a client spraying distinct junk cannot grow it forever
                                          # (past the cap the warning simply stops — never twice)


def parse_thinking_header(raw: Any) -> dict[str, Any] | None:
    """The template kwargs the `X-Inference-Thinking` header value asks for, or None for "apply
    nothing": absent, empty, `default`, or an unrecognised value (which logs ONE warning per
    distinct value per process — a client stuck on a typo must not flood the journal).
    Case-insensitive, surrounding whitespace ignored."""
    if raw is None:
        return None
    value = str(raw).strip().lower()
    if not value or value == "default":
        return None
    if value == "off":
        return {"enable_thinking": False}
    if value in _LEVELS:
        return {"enable_thinking": True, "reasoning_effort": value}
    if value not in _BAD_VALUE_LOGGED and len(_BAD_VALUE_LOGGED) < _BAD_VALUE_LOG_MAX:
        _BAD_VALUE_LOGGED.add(value)
        print(f"[router] {THINKING_HEADER}: ignoring unknown value {str(raw).strip()[:80]!r} "
              f"(expected off, {'/'.join(_LEVELS)}, or default)", flush=True)
    return None


def reset_bad_value_log() -> None:
    """Forget which values have already been warned about (tests only — a fresh process would
    warn again, and a test must not depend on which warnings earlier tests emitted)."""
    _BAD_VALUE_LOGGED.clear()


def thinking_eligible(backend: Any) -> bool:
    """May this backend receive `chat_template_kwargs` the HEADER asked for? Only an
    OpenAI-compatible seat we are actually running: provider `openai` on a local host. Cloud
    providers reject the key outright (backends._shape_request drops it there) and a REMOTE
    OpenAI-compatible endpoint is somebody else's inference box — SAINT does not restock its
    thinking settings on a machine it doesn't own."""
    provider = getattr(backend, "provider", None)
    if provider != "openai":
        return False
    return _host_is_local(getattr(backend, "base_url", None))


# RFC1918 — the LAN SAINT's seats live on. Deliberately NOT `ipaddress.is_private`, which also
# counts 169.254.0.0/16 (link-local: an interface that failed to get an address, not a seat).
_RFC1918 = ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")


def _host_is_local(url: Any) -> bool:
    """The host of `url` is a machine we are running: loopback (name, 127.0.0.0/8 or ::1), an
    RFC1918 address, a `.home.arpa` name, or a single-label name (no dot — a bare `box`). Also
    0.0.0.0, which only ever means "this host" (server.py already rewrites it to 127.0.0.1 when
    it probes a seat)."""
    if not url:
        return False
    try:
        from ipaddress import ip_address, ip_network
        from urllib.parse import urlsplit
        host = (urlsplit(str(url)).hostname or "").strip().rstrip(".").lower()
    except Exception:
        return False
    if not host:
        return False                           # no host at all: not a seat we can address
    if host == "localhost" or host.endswith(".localhost"):
        return True
    if "." not in host:
        return True                            # single-label name on the local link
    if host.endswith(".home.arpa"):
        return True
    try:
        ip = ip_address(host)
    except ValueError:
        return False
    if ip.is_loopback or ip.is_unspecified:
        return True
    return any(ip in ip_network(net) for net in _RFC1918)


def merge_thinking_kwargs(defaults: dict[str, Any] | None, header: dict[str, Any] | None,
                          client: Any) -> dict[str, Any]:
    """Three-layer, PER-KEY merge for `chat_template_kwargs`: backend config default < the
    `X-Inference-Thinking` header < the client's own body value. A client that only sends
    `{"enable_thinking": false}` still gets the seat's configured `reasoning_effort`, and a client
    that already names a key keeps it — the header only fills keys nobody else set."""
    out = dict(defaults or {})
    out.update(header or {})
    if isinstance(client, dict):
        out.update(client)
    return out


def applied_thinking_header(header: dict[str, Any] | None, client: Any) -> str:
    """What the HEADER actually contributed after precedence — the value of
    `X-Inference-Thinking-Applied`. `none` when it contributed nothing: an absent/`default`/bad
    value, an ineligible backend (the caller passes None for those), a non-dict client value
    (passed through untouched, so the header is not applied at all), or a client body that already
    set every key the header would have set."""
    if not header:
        return "none"
    if client is not None and not isinstance(client, dict):
        return "none"
    client_keys = client if isinstance(client, dict) else {}
    contributed = [k for k in header if k not in client_keys]
    if not contributed:
        return "none"
    if "reasoning_effort" in contributed:
        return f"reasoning_effort={header['reasoning_effort']}"
    return f"enable_thinking={str(bool(header.get('enable_thinking'))).lower()}"


def fold_system_role_messages(messages: list[dict[str, Any]], provider: str, model: str) -> list[dict[str, Any]]:
    """Claude Code sends hook context as `{"role": "system"}` entries inside `messages`
    (SessionStart "additional context"). Claude 5 models accept that; Haiku 4.5 answers
    "role 'system' is not supported on this model" (2026-08-27). For Anthropic/Bedrock
    targets outside the Claude 5 family, convert each such entry into a user message whose
    text is wrapped in <system-reminder> — the representation those models were trained on.
    Copy-on-write; other providers are left alone (chat-completions bridges accept system roles)."""
    if provider not in _SIGNATURE_VALIDATING or any(t in (model or "") for t in _ADAPTIVE_OK):
        return messages
    changed = False
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") != "system":
            out.append(m)
            continue
        changed = True
        content = m.get("content")
        text = content if isinstance(content, str) else "\n".join(
            (b.get("text") or "") for b in (content or []) if isinstance(b, dict) and b.get("type") == "text")
        out.append({"role": "user", "content": [{"type": "text",
                    "text": f"<system-reminder>\n{text}\n</system-reminder>"}]})
    return out if changed else messages
