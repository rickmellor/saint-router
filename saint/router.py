from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Literal

from pathlib import Path

from saint.backends import append_volatile, call_backend, inject_cache_control, split_volatile, is_claude_backend
from saint.classifier import (
    ClassifierError,
    ClassifierResult,
    FallbackOutcome,
    _log_classifier_failure,
    classify_with_fallback,
    load_prompt_template,
)
from saint.capabilities import required_capabilities
from saint.config import BackendConfig, Config, resolve_backend
from saint.policy import resolve_policy
from saint.prefixes import ParsedPrefixes, parse_prefixes
from saint.route_cache import (
    CachedLabels,
    ConversationEntry,
    RouteCaches,
    content_text as _content_text,
    conversation_key,
    turn_key,
)

# Trained embedding heads are cached by path, invalidated on mtime (so `classifier train`
# takes effect without a restart).
_HEAD_CACHE: dict[str, tuple[float, object]] = {}


def _load_head(path: str | None):
    from saint.embed_classifier import DEFAULT_HEAD_PATH, Head

    p = Path(path or DEFAULT_HEAD_PATH).expanduser()
    if not p.exists():
        return None
    mtime = p.stat().st_mtime
    cached = _HEAD_CACHE.get(str(p))
    if cached and cached[0] == mtime:
        return cached[1]
    head = Head.load(p)
    _HEAD_CACHE[str(p)] = (mtime, head)
    return head


async def _classify_for_route(cfg: Config, prompt: str) -> FallbackOutcome:
    """Classify per config: the embedding head first (mode='embedding'), else/on low
    confidence/on error, the LLM classifier. Always returns a FallbackOutcome for logging."""
    primary = cfg.backends[cfg.classifier.backend]
    fallback = cfg.backends[cfg.classifier.fallback_backend] if cfg.classifier.fallback_backend else None
    template = load_prompt_template(cfg.classifier.prompt_template_path)

    async def _llm(reason_prefix: str | None) -> FallbackOutcome:
        outcome = await classify_with_fallback(
            primary=primary, fallback=fallback, prompt=prompt,
            max_input_chars=cfg.classifier.max_input_chars, template=template,
            oversize=cfg.classifier.oversize,
        )
        if reason_prefix and outcome.fallback_reason is None:
            outcome = FallbackOutcome(
                result=outcome.result, classifier_used=outcome.classifier_used,
                fallback_reason=reason_prefix, input_chars=outcome.input_chars,
                input_truncated_from=outcome.input_truncated_from,
            )
        return outcome

    text = prompt[: cfg.classifier.max_input_chars]
    truncated_from = len(prompt) if len(prompt) > len(text) else None

    async def _embedding(reason_prefix: str | None) -> FallbackOutcome:
        """The local embedding head, deferring to the LLM labeller. `reason_prefix` records why
        we got here when it was not the first choice (e.g. 'laya_defer')."""
        from saint import embed_classifier as EC

        def _why(r: str) -> str:
            return f"{reason_prefix}+{r}" if reason_prefix else r

        head = _load_head(cfg.classifier.head_path)
        embed_backend = cfg.backends.get(cfg.classifier.embedding_backend or "")
        if head is None or embed_backend is None:
            return await _llm(_why("embedding_untrained"))
        try:
            result = await EC.classify(head, embed_backend, prompt=text, min_confidence=cfg.classifier.min_confidence,
                                       feature_url=cfg.classifier.feature_url)
        except Exception as e:
            _log_classifier_failure(embed_backend.name, ClassifierError(str(e)))
            return await _llm(_why("embedding_error"))
        if result is None:  # head not confident enough — defer to the LLM
            return await _llm(_why("embedding_defer"))
        return FallbackOutcome(
            result=result, classifier_used=f"{embed_backend.name} (embed-head)",
            fallback_reason=reason_prefix, input_chars=len(text), input_truncated_from=truncated_from,
        )

    mode = cfg.classifier.mode
    if mode == "embedding":
        return await _embedding(None)
    if mode not in ("jev", "laya"):
        return await _llm(None)

    # mode == "laya" | "jev": a System One decision model first (local fine-tuned Laya, or the
    # hosted Jev); unsure or unavailable → the embedding head when configured → the LLM
    # labeller. The older classifiers stay in the chain on purpose: an outage of the fast
    # classifier must cost latency, not routing.
    if mode == "laya":
        from saint import laya_classifier as LC
        used, prefix = LC.CLASSIFIER_USED, "laya"
        via_embedding = cfg.classifier.laya_fallthrough == "embedding" and bool(cfg.classifier.embedding_backend)

        async def _fast():
            return await LC.classify(text, classifier_cfg=cfg.classifier, min_confidence=cfg.classifier.min_confidence)
    else:
        from saint import jev_classifier as JC
        used, prefix = JC.CLASSIFIER_USED, "jev"
        via_embedding = bool(cfg.classifier.embedding_backend)
        settings = JC.JevSettings(
            api_key_env=cfg.classifier.jev_api_key_env, model=cfg.classifier.jev_model,
            base_url=cfg.classifier.jev_base_url, timeout_s=cfg.classifier.jev_timeout_s,
            min_confidence=cfg.classifier.jev_min_confidence,
        )

        async def _fast():
            return await JC.classify(text, settings=settings, min_confidence=cfg.classifier.min_confidence)

    try:
        result = await _fast()
    except Exception as e:
        _log_classifier_failure(used, ClassifierError(str(e)))
        return await (_embedding(f"{prefix}_error") if via_embedding else _llm(f"{prefix}_error"))
    if result is None:
        return await (_embedding(f"{prefix}_defer") if via_embedding else _llm(f"{prefix}_defer"))
    return FallbackOutcome(
        result=result, classifier_used=used,
        fallback_reason=None, input_chars=len(text), input_truncated_from=truncated_from,
    )

def _outcome_from_labels(labels: CachedLabels, used: str, clf_input: str) -> FallbackOutcome:
    """Rebuild a FallbackOutcome from cached labels. `used` is 'cache' (turn cache) or
    'inherited' (conversation affinity); both are excluded from classifier training
    (storage.fetch_training_rows) so reuse never manufactures training rows."""
    return FallbackOutcome(
        result=ClassifierResult(
            domain=labels.domain, complexity=labels.complexity,
            reason=f"{labels.reason} [reused from {labels.source}]", latency_ms=0,
        ),
        classifier_used=used,
        fallback_reason=None,
        input_chars=len(clf_input),
        input_truncated_from=None,
    )


SAINT_AUTO = "saint-auto"
SAINT_EXPLAIN = "saint-explain"
SAINT_PREFIX = "saint-"

# A short follow-up normally inherits the conversation's labels (so "yes, do that"
# doesn't get classified out of context). But a short message carrying a clear code
# signal is a fresh request, not a continuation — inheriting a prior "general" label
# misroutes it to the chat seat ("write hello world in C" after "hello", 2026-08). If
# the signal fires we let it classify instead; it lands on "code" on its own merits,
# so this never makes a genuine continuation worse.
import re as _re

_CODE_SIGNAL = _re.compile(
    r"\b(code|coding|program|script|function|class|method|compile|debug|regex|"
    r"bug|refactor|async|import|c\+\+|python|rust|golang|java(script)?|typescript|"
    r"bash|shell|sql|html|css|json|yaml|api|stack ?trace|traceback|"
    r"write .*\bin (c|c\+\+|python|rust|go|java|js|ts|bash|sql)\b)\b",
    _re.IGNORECASE,
)


def _has_code_signal(text: str) -> bool:
    return bool(_CODE_SIGNAL.search(text or ""))


@dataclass(frozen=True)
class RoutingDecision:
    request_id: str
    mode: Literal["dispatch", "explain"]
    backend: str
    pinned_backend: str | None
    urgency: str
    parsed: ParsedPrefixes
    classifier_outcome: FallbackOutcome | None
    classifier_result: ClassifierResult | None
    multimodal: bool
    model_field: str
    last_user_content_original: str | None
    stripped_last_user: str | None
    conversation_key: str | None = None      # affinity key (for served-backend refresh + thinking guard)
    prev_backend: str | None = None          # backend that served this conversation's previous turn
    # non-text capabilities the whole conversation needs ("" text is implicit); dispatch
    # excludes any backend that cannot serve them.
    required_capabilities: frozenset[str] = frozenset()
    # name of the [clients] rule that chose `backend` (UA match), if any — set instead of
    # running the classifier; the log/explain show `client:<rule>` rather than pinned/skipped.
    client_rule: str | None = None


def _last_user_message(messages: list[dict[str, Any]]) -> dict[str, Any] | None:
    for m in reversed(messages):
        if m.get("role") == "user":
            return m
    return None


def _is_multimodal_content(content: Any) -> bool:
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") not in (None, "text"):
                return True
    return False


def _cut_at_markers(text: str, markers: tuple[str, ...]) -> str:
    """Truncate at the earliest occurrence of any classifier.ignore_after marker.

    Agent clients (hermes, opencode, …) append memory-recall / context blocks to the
    user message; classifying that blob instead of the user's request skews routing.
    Only the classifier input (and the logged prompt, so training stays coherent with
    what the head sees at runtime) is cut — dispatch forwards the full message.
    """
    cut = len(text)
    for m in markers:
        i = text.find(m)
        if 0 <= i < cut:
            cut = i
    return text[:cut].rstrip()


async def decide_route(
    *,
    cfg: Config,
    model_field: str,
    messages: list[dict[str, Any]],
    caches: RouteCaches | None = None,   # server passes app.state.route_caches; CLI passes nothing
    session_id: str | None = None,       # x-session-id header / session_id body field
    multimodal_override: bool | None = None,  # /v1/messages supplies Anthropic-aware detection
    required_override: frozenset[str] | None = None,  # /v1/messages detects on the RAW body (openai_view neutralizes tool_result blocks)
    client_user_agent: str | None = None,  # the request's User-Agent header, for [clients] rules
) -> RoutingDecision:
    request_id = str(uuid.uuid4())

    mode: Literal["dispatch", "explain"] = "explain" if model_field == SAINT_EXPLAIN else "dispatch"
    required = (required_override if required_override is not None
                else required_capabilities(messages))

    last_user = _last_user_message(messages)
    multimodal = (multimodal_override if multimodal_override is not None
                  else bool(last_user and _is_multimodal_content(last_user.get("content"))))
    full_text = _content_text(last_user.get("content")) if last_user else None
    # classifier + log view of the message: client-injected context cut off.
    # `full_text` (via parsed.stripped) is what dispatch forwards.
    last_text_original = (
        _cut_at_markers(full_text, cfg.classifier.ignore_after)
        if full_text is not None and cfg.classifier.ignore_after else full_text
    )

    urgencies = {"urgent", "patient", "normal"}
    backend_alias_map = {b.name: set(b.aliases) for b in cfg.backends.values()}

    parsed = ParsedPrefixes(urgency=None, pinned_backend=None,
                             stripped=full_text or "", raw="")
    # image-bearing turns honor !/@ pins too (2026-10-19); tool-result turns never do (2026-10-21)
    if full_text is not None and not (last_user or {}).get("tool_turn"):
        parsed = parse_prefixes(full_text, urgencies, backend_alias_map)

    pinned_via_model: str | None = None
    if model_field.startswith(SAINT_PREFIX) and model_field not in (SAINT_AUTO, SAINT_EXPLAIN):
        candidate = model_field[len(SAINT_PREFIX):]
        # Backend names AND aliases pin, like !<token> prefixes do — so a renamed backend
        # (local-coder -> local-worker1, 2026-11-18) keeps serving its old `saint-<old>` ids
        # instead of silently auto-routing them.
        resolved = resolve_backend(cfg, candidate)
        if resolved is not None:
            pinned_via_model = resolved.name

    # prefix pin takes precedence over model-field pin
    pinned = parsed.pinned_backend or pinned_via_model
    urgency = parsed.urgency or cfg.routing.default_urgency

    # Conversation key is needed on every path (pinned turns still need served-backend
    # continuity for the thinking-signature guard); prev_backend is the last served one.
    conv_key = (
        conversation_key(messages, session_id)
        if caches is not None and mode == "dispatch" and caches.conversations is not None
        else None
    )
    conv_entry: ConversationEntry | None = (
        caches.conversations.get(conv_key) if conv_key else None
    )
    prev_backend = conv_entry.backend if conv_entry is not None else None

    # [clients] rules: a client that identifies itself (Claude Code's `claude-cli/…` UA) is sent
    # to a fixed backend — typically a local pool — with no classifier. This is a fallback, not a
    # pin: a `!`/`@` prefix or a `saint-<backend>` model field already set `pinned` and wins. A
    # matched client's MULTIMODAL turn also goes to the rule backend (capabilities are enforced at
    # dispatch, not by widening to multimodal_backend here).
    if pinned is None and client_user_agent:
        ua = client_user_agent.lower()
        rule = next((r for r in cfg.clients
                     if r.user_agent and ua.startswith(r.user_agent.lower())
                     and r.backend in cfg.backends), None)
        if rule is not None:
            return RoutingDecision(
                request_id=request_id, mode=mode, backend=rule.backend,
                pinned_backend=None, urgency=urgency, parsed=parsed,
                classifier_outcome=None, classifier_result=None,
                multimodal=multimodal, model_field=model_field,
                last_user_content_original=last_text_original,
                stripped_last_user=parsed.stripped if last_text_original is not None else None,
                conversation_key=conv_key, prev_backend=prev_backend,
                required_capabilities=required, client_rule=rule.name,
            )

    if multimodal and pinned is None:
        return RoutingDecision(
            request_id=request_id, mode=mode,
            backend=cfg.routing.multimodal_backend or cfg.routing.default_on_failure,
            pinned_backend=None, urgency=urgency, parsed=parsed,
            classifier_outcome=None, classifier_result=None,
            multimodal=True, model_field=model_field,
            last_user_content_original=last_text_original,
            stripped_last_user=parsed.stripped if full_text is not None else None,
            conversation_key=conv_key, prev_backend=prev_backend,
            required_capabilities=required,
        )

    if pinned is not None:
        return RoutingDecision(
            request_id=request_id, mode=mode, backend=pinned,
            pinned_backend=pinned, urgency=urgency, parsed=parsed,
            classifier_outcome=None, classifier_result=None,
            multimodal=multimodal, model_field=model_field,
            last_user_content_original=last_text_original,
            stripped_last_user=parsed.stripped if last_text_original is not None else None,
            conversation_key=conv_key, prev_backend=prev_backend,
            required_capabilities=required,
        )

    clf_input = (
        _cut_at_markers(parsed.stripped, cfg.classifier.ignore_after)
        if cfg.classifier.ignore_after else parsed.stripped
    )

    # Routing caches participate only for real dispatches with no pin and no multimodal
    # content (pins/multimodal returned above; explain and CLI paths bypass here).
    # conv_key/conv_entry/prev_backend were computed above (needed on every path).
    use_caches = caches is not None and mode == "dispatch"
    has_labels = conv_entry is not None and conv_entry.labels is not None

    outcome: FallbackOutcome | None = None
    labels: CachedLabels | None = None  # canonical labels behind `outcome`, for cache writes
    empty_input = last_user is None or not clf_input.strip()

    if empty_input and not has_labels:
        backend = resolve_policy(cfg.routing.policy, urgency, "general", "trivial")
        return RoutingDecision(
            request_id=request_id, mode=mode, backend=backend,
            pinned_backend=None, urgency=urgency, parsed=parsed,
            classifier_outcome=None, classifier_result=None,
            multimodal=multimodal, model_field=model_field,
            last_user_content_original=last_text_original,
            stripped_last_user=parsed.stripped if full_text is not None else None,
            conversation_key=conv_key, prev_backend=prev_backend,
            required_capabilities=required,
        )

    # (a) empty input (incl. injection-only after ignore_after) inherits when it can;
    # (b) short follow-ups inherit the conversation's labels instead of classifying
    #     "yes, do that" out of context; sticky_conversations inherits regardless.
    if has_labels and (
        empty_input
        or cfg.cache.sticky_conversations
        or (len(clf_input) < cfg.cache.short_follow_up_max_chars
            and not _has_code_signal(clf_input))
    ):
        labels = conv_entry.labels
        outcome = _outcome_from_labels(labels, "inherited", clf_input)

    # (c) turn cache: agent-loop turns repeat the same last user message.
    tk = turn_key(clf_input, urgency)
    if outcome is None and use_caches and caches.turns is not None:
        hit = caches.turns.get(tk)
        if hit is not None:
            labels = hit
            outcome = _outcome_from_labels(labels, "cache", clf_input)

    # (d) classify; cache labels on success (never cache failures).
    if outcome is None:
        outcome = await _classify_for_route(cfg, clf_input)
        if outcome.result is not None:
            labels = CachedLabels(
                domain=outcome.result.domain, complexity=outcome.result.complexity,
                reason=outcome.result.reason, source=outcome.classifier_used or "?",
            )
            if use_caches and caches.turns is not None:
                caches.turns.set(tk, labels)

    if outcome.result is None:
        backend = cfg.routing.default_on_failure
    else:
        backend = resolve_policy(cfg.routing.policy, urgency,
                                  outcome.result.domain, outcome.result.complexity)
        # (e) refresh conversation affinity every successful turn — the sliding TTL.
        if conv_key and labels is not None:
            caches.conversations.set(conv_key, ConversationEntry(backend=backend, labels=labels))
    return RoutingDecision(
        request_id=request_id, mode=mode, backend=backend,
        pinned_backend=None, urgency=urgency, parsed=parsed,
        classifier_outcome=outcome, classifier_result=outcome.result,
        multimodal=multimodal, model_field=model_field,
        last_user_content_original=last_text_original,
        stripped_last_user=parsed.stripped,
        conversation_key=conv_key, prev_backend=prev_backend,
        required_capabilities=required,
    )


def apply_stripping(
    messages: list[dict[str, Any]], stripped_last_user: str | None,
) -> list[dict[str, Any]]:
    """Return a new messages list with the routing prefix removed from the last user message.

    String content is replaced by `stripped_last_user` outright. Block content (OpenAI
    content-part lists: text + image_url/input_audio/…) is NEVER flattened to a string —
    that silently dropped every image on pinned/classified turns (2026-10-19) — only the
    leading characters the prefix parser removed are trimmed from the text parts, in order.
    """
    if stripped_last_user is None:
        return list(messages)
    out = [dict(m) for m in messages]
    for i in range(len(out) - 1, -1, -1):
        if out[i].get("role") != "user":
            continue
        content = out[i].get("content")
        if not isinstance(content, list):
            out[i]["content"] = stripped_last_user
            break
        removed = len(_content_text(content)) - len(stripped_last_user)
        if removed <= 0:
            break                                   # no prefix was stripped: forward as-is
        blocks = []
        for b in content:
            if removed > 0 and isinstance(b, dict) and b.get("type") == "text":
                text = b.get("text") or ""
                cut = min(removed, len(text))
                removed -= cut + (1 if cut == len(text) and removed > cut else 0)  # "\n" joiner
                b = {**b, "text": text[cut:]}
            blocks.append(b)
        out[i]["content"] = blocks
        break
    return out


def _prepare_dispatch(
    cfg: Config, decision: RoutingDecision, messages: list[dict[str, Any]],
    tools: list[dict] | None, effective_backend: BackendConfig | None,
) -> tuple[BackendConfig, list[dict[str, Any]], list[dict] | None]:
    """Shared dispatch prep: prefix stripping + Anthropic prompt-cache injection.
    Injection keys off the EFFECTIVE backend, so johnny-overridden seats (provider
    'openai') skip it naturally and a cloud while_loading target gets it."""
    out_messages = apply_stripping(messages, decision.stripped_last_user)
    # Peel off any client-marked volatile context now (runs for every backend so the marker
    # never reaches a model), reinject it at the tail after cache_control is placed.
    out_messages, volatile = split_volatile(out_messages, cfg.cache.volatile_sentinel)
    backend = effective_backend or cfg.backends[decision.backend]
    out_tools = tools
    # Signed thinking blocks are HMAC-bound to the minting model — strip them when this
    # turn switched backends (see saint/thinking.py), else the target 400s on the replay.
    from saint.thinking import should_strip, strip_signed_thinking
    if should_strip(backend.provider or "", decision.prev_backend, decision.backend):
        out_messages = strip_signed_thinking(out_messages)
    # Bedrock Claude models support the same cache_control blocks (Probe C on the corp
    # box verifies forwarding + usage field names before this ships in anger).
    if cfg.cache.anthropic_prompt_caching and is_claude_backend(backend):   # not every Bedrock model takes cachePoint
        out_messages, out_tools = inject_cache_control(
            out_messages, tools,
            min_chars=cfg.cache.prompt_cache_min_chars,
            ttl=cfg.cache.anthropic_cache_ttl,
        )
    if volatile:  # after cache injection → lands past the last breakpoint
        out_messages = append_volatile(out_messages, volatile)
    return backend, out_messages, out_tools


async def dispatch_non_streaming(
    cfg: Config, decision: RoutingDecision, messages: list[dict[str, Any]],
    *, tools: list[dict] | None = None, tool_choice: Any = None,
    extra_params: dict[str, Any] | None = None,
    effective_backend: BackendConfig | None = None,
    thinking_kwargs: dict[str, Any] | None = None,
) -> Any:
    backend, out_messages, out_tools = _prepare_dispatch(
        cfg, decision, messages, tools, effective_backend)
    return await call_backend(
        backend, messages=out_messages, stream=False,
        tools=out_tools, tool_choice=tool_choice,
        extra_params=extra_params, thinking_kwargs=thinking_kwargs,
    )


async def dispatch_streaming(
    cfg: Config, decision: RoutingDecision, messages: list[dict[str, Any]],
    *, tools: list[dict] | None = None, tool_choice: Any = None,
    extra_params: dict[str, Any] | None = None,
    effective_backend: BackendConfig | None = None,
    thinking_kwargs: dict[str, Any] | None = None,
) -> Any:
    backend, out_messages, out_tools = _prepare_dispatch(
        cfg, decision, messages, tools, effective_backend)
    return await call_backend(
        backend, messages=out_messages, stream=True,
        tools=out_tools, tool_choice=tool_choice,
        extra_params=extra_params, thinking_kwargs=thinking_kwargs,
    )
