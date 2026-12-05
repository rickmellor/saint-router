from __future__ import annotations

import os
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from saint.capabilities import KNOWN_CAPABILITIES

PromptStorageMode = Literal["full", "hashed", "none"]
Urgency = Literal["normal", "urgent", "patient"]


class ConfigError(ValueError):
    """A config value that cannot be interpreted at all (as opposed to a validation finding,
    which is collected and reported in one go). Subclasses ValueError so existing callers that
    catch ValueError keep working."""


@dataclass(frozen=True)
class ServerConfig:
    host: str
    port: int


@dataclass(frozen=True)
class BackendConfig:
    name: str
    # provider/model are the static baseline; optional only for johnny_only backends.
    provider: str | None
    model: str | None
    api_key_env: str | None
    api_key: str | None
    base_url: str | None
    aliases: tuple[str, ...]
    timeout_s: int
    # --- optional johnny binding (override overlay; static fields stay the baseline) ---
    johnny_role: str | None = None
    johnny_seat: str | None = None
    johnny_only: bool = False           # no usable static baseline (may omit base_url/model)
    while_loading: str | None = None    # per-backend override of the warm-up target
    on_error: str | None = None         # dispatch-failure fallback backend (one hop, never chained)
    # --- spill (johnny_role backends only): other johnny ROLES whose seat may serve this backend's
    # requests when its own seat is saturated (>= spill_at requests running+waiting) or not ready.
    # Ordered; the least-loaded ready candidate wins. A role never listed anywhere (e.g. chat) is
    # never borrowed. Every spill is logged (spilled_from/spilled_to) — `saint spills`.
    spill: tuple[str, ...] = ()
    spill_at: int = 6
    # Largest estimated prompt (saint/sizing.py) this backend's seat accepts AS A SPILL TARGET —
    # a cold-prefill guard: a seat with no cached prefix pays full prefill for a huge turn it was
    # only borrowed for. Never limits requests to its OWN role. None = no limit.
    spill_max_prompt: int | None = None
    # vLLM request priority for this backend's work (lower = sooner; seats need --scheduling-policy priority).
    priority: int | None = None
    # Per-backend defaults for the vLLM/llama.cpp `chat_template_kwargs` extension, from a TOML
    # table on the backend. Stored as SORTED (key, value) pairs rather than a dict so the frozen
    # BackendConfig stays hashable and keeps a stable repr/==; read it back with
    # `.chat_template_kwargs_map`. Merged UNDER the client's own value (a client key wins per key).
    # Never sent to anthropic/bedrock. See saint/backends.py::_shape_request. (Values pass through
    # as TOML gave them; a nested table would make the instance unhashable — nothing hashes these.)
    chat_template_kwargs: tuple[tuple[str, Any], ...] = ()
    # Per-backend translation of `reasoning_effort` VALUES, applied to whatever the merge produced (config default,
    # X-Inference-Thinking header, or the client's own body): `reasoning_effort_map = { medium = "low" }` for a seat
    # whose chat template has no such level (2026-12-04: Qwen4-35B-A3B accepts only xhigh|high|low|off and answers
    # 400 "Unexpected reasoning effort medium"). Sorted pairs, same reason as chat_template_kwargs.
    reasoning_effort_map: tuple[tuple[str, str], ...] = ()
    # litellm capabilities for a model litellm's own table does not know (2026-12-01: Bedrock's amazon.ergo-1.0 —
    # litellm refused `tools` for it, or with drop_params silently dropped them, although the model does tool use).
    # A TOML inline table, e.g. model_info = { supports_function_calling = true, max_input_tokens = 200000 };
    # registered with litellm.register_model at startup (saint/backends.py::register_model_info). Sorted pairs, so the
    # frozen BackendConfig stays hashable.
    model_info: tuple[tuple[str, Any], ...] = ()
    # --- provider = "bedrock" only (validated) ---
    aws_region: str | None = None       # REQUIRED for bedrock backends
    aws_profile: str | None = None      # AWS profile (credential_process/SSO); omit = default chain
    # --- request shaping (any provider) ---
    drop_params: tuple[str, ...] = ()   # strip these params before dispatch (e.g. models that 400 on temperature)
    default_max_tokens: int | None = None  # injected only when the client omitted max_tokens
    # optional pricing (USD per million tokens) for `saint log stats`; for anthropic
    # backends missing cache prices derive as 0.1x / 1.25x of price_in
    price_in: float | None = None
    price_out: float | None = None
    price_cache_read: float | None = None
    price_cache_write: float | None = None
    context: int | None = None          # max context window (tokens); surfaced in /status
    # --- energy (local seats; /status and `saint savings`) ---
    gpus: int | None = None             # GPUs this seat occupies (else [energy] seat_gpus)
    watts: float | None = None          # measured draw at load, W (overrides gpus x gpu_watts + host share)
    tok_s: float | None = None          # benchmarked aggregate decode tok/s (johnny bench); overrides the log-measured p75
    # non-text capabilities this backend can serve ("vision", "audio", "document"; "text" is
    # implicit). Static declaration — a johnny seat's live capabilities (from `johnny resolve`)
    # override it while the seat is ready. See saint/capabilities.py.
    capabilities: tuple[str, ...] = ()
    # --- pool backend: strict load balancing across member backends (see saint/binding.py) ---
    pool: tuple[str, ...] = ()          # member backend names; config order == rotation order
    pool_strategy: str = "round_robin"  # "round_robin" | "least_loaded"
    pool_sticky: bool = True            # a conversation keeps the member that served it (vLLM prefix cache)
    local_only: bool = False            # never leave this backend: no on_error / while_loading /
                                        # default_on_failure hop → 503 when nothing is ready

    @property
    def is_pool(self) -> bool:
        return bool(self.pool)

    @property
    def model_info_map(self) -> dict[str, Any]:
        return dict(self.model_info)

    @property
    def chat_template_kwargs_map(self) -> dict[str, Any]:
        """This backend's `chat_template_kwargs` defaults as a dict (see the field above)."""
        return dict(self.chat_template_kwargs)

    @property
    def johnny_bound(self) -> bool:
        return bool(self.johnny_role or self.johnny_seat)

    @property
    def johnny_target(self) -> str | None:
        return self.johnny_role or self.johnny_seat

    @property
    def static_capabilities(self) -> frozenset[str]:
        return frozenset(self.capabilities)


@dataclass(frozen=True)
class ClientRule:
    """Where a client's UNPINNED turns go, keyed on its User-Agent. A client that identifies
    itself (Claude Code sends `claude-cli/...`) can be pinned to a backend — typically a local
    pool — without the classifier ever running. Explicit `saint-<backend>` model ids and `!`/`@`
    prefix pins still win; the rule is only the fallback for an otherwise-unpinned turn."""

    name: str
    user_agent: str   # case-insensitive PREFIX match on the User-Agent header
    backend: str      # backend name (may be a pool)


@dataclass(frozen=True)
class BedrockConfig:
    """SSO credential recovery for bedrock backends (all optional — without this block
    bedrock backends still work via the standard AWS credential chain, but SAINT cannot
    probe or re-prompt SSO on auth failures)."""

    credential_process: str | None = None  # the SSO credential helper binary
    spawn_sso_login: bool = True           # open a browser tab once per auth-failure event
    sso_check_timeout_s: float = 8.0       # --refresh-if-needed probe timeout
    auth_cooldown_s: float = 300.0         # breaker cooldown for classified AUTH failures


@dataclass(frozen=True)
class JohnnyConfig:
    transport: str          # "cli" | "http"
    cli_path: str           # CLI transport: the johnny executable
    base_url: str | None    # HTTP transport: johnnyd base url
    resolve_cache_ttl_s: float
    ensure_load: bool       # may SAINT trigger loads, or only observe + fall back?


@dataclass(frozen=True)
class ClassifierConfig:
    backend: str                          # the LLM classifier (also the fallback in embedding mode)
    fallback_backend: str | None
    max_input_chars: int
    timeout_s: int
    prompt_template_path: str | None
    mode: str = "llm"                     # "llm" | "embedding" | "jev" | "laya"  (jev/laya fall through to the LLM labeller, optionally via the embedding head)
    embedding_backend: str | None = None  # backend serving /v1/embeddings (e.g. nomic-embed via johnny)
    head_path: str | None = None          # trained head .npz (default: ~/.config/saint/classifier_head.npz)
    oversize: str = "fallback"   # "fallback" (whole prompt → fallback_backend) | "truncate" (head+tail → normal chain)
    feature_url: str | None = None        # saint-features sidecar (tools/prompt_features); enables the feature-augmented head
    label_files: tuple[str, ...] = ()     # jsonl {prompt, domain, complexity}: curated labels `classifier train` always includes
    labels_since: str | None = None       # ISO-8601 UTC: ignore logged labels older than this (e.g. a rubric change)
    min_confidence: float = 0.6           # below this the embedding head defers to the LLM classifier
    jev_model: str = "jev-1.13.0"          # mode="jev": pinned TypeSafe model id (aliases drift)
    jev_api_key_env: str = "TYPESAFE_API_KEY"  # env var holding the key (never the key itself)
    jev_base_url: str = "https://api.typesafe.ai"
    jev_timeout_s: float = 3.0            # hot path — a slow Jev loses to the local head
    jev_min_confidence: float | None = None    # None → min_confidence
    laya_url: str = "http://127.0.0.1:8130"   # mode="laya": local laya-serve (Jev wire protocol), see tools/laya_saint_serve.py
    laya_model: str = "english"               # checkpoint name the server maps to SAINT's fine-tuned Laya
    laya_questions_path: str | None = None    # saint-training.json next to the checkpoint: the EXACT question text it was trained with
    laya_timeout_s: float = 2.0
    laya_min_confidence: float | None = None  # gate on the answer's max probability; None → min_confidence
    laya_fallthrough: str = "llm"             # "llm" (default) | "embedding": where an unsure/unavailable Laya sends the request
    ignore_after: tuple[str, ...] = ()    # truncate CLASSIFIER input at the first of these markers
                                          # (client-injected context, e.g. agent memory recall);
                                          # dispatch always forwards the full message untouched


@dataclass(frozen=True)
class RoutingConfig:
    default_urgency: Urgency
    default_on_failure: str
    policy: dict[str, dict[str, str]]  # policy[urgency][f"{domain},{complexity}"] = backend_name
    while_loading: str | None = None   # global warm-up target while a bound seat loads
    multimodal_backend: str | None = None   # image/audio-bearing requests (else default_on_failure)
    embeddings_backend: str | None = None   # serves /v1/embeddings (unset = endpoint disabled)
    retry_same_backend: bool = True    # one immediate retry before the on_error hop
    breaker_failures: int = 3          # consecutive dispatch failures to open the circuit
    breaker_cooldown_s: float = 60.0   # how long an open circuit skips the primary


@dataclass(frozen=True)
class LoggingConfig:
    db_path: str
    prompt_storage: PromptStorageMode
    # /usage/v1 ignores rows logged before this UTC instant (ISO 8601, normalised to the log's
    # `+00:00` form). The rows stay in the log — classifier retraining, decode rates and
    # `saint savings` still read them; only the usage report starts here.
    usage_since: str | None = None


@dataclass(frozen=True)
class ToolwatchConfig:
    """Passive audit of the tool calls models emit (saint/toolwatch.py). Rows go to the
    netwatch PostgreSQL database; nothing here blocks or alerts. Off by default — it stores
    command text, so it is a deliberate opt-in per host."""
    enabled: bool = False
    dsn_env: str = "NW_DSN"        # env var holding the netwatch DSN; read at app start
    max_command_chars: int = 2000  # command excerpt length per row
    queue_size: int = 1000         # in-memory rows buffered while the sink writes


@dataclass(frozen=True)
class CacheConfig:
    """Routing decision caches + provider prompt caching (agent-loop economics).

    Agent clients turn one user prompt into N API calls with the same last user
    message and growing tool history. Without these, every turn re-classifies (flap
    risk at label boundaries) and every cloud turn re-pays for the full prefix.
    """

    turn_cache: bool = True
    turn_ttl_s: float = 300.0            # spans an agent loop; matches Anthropic's 5-min cache
    turn_max_entries: int = 1024
    conversation_affinity: bool = True
    conversation_ttl_s: float = 900.0    # sliding: refreshed each turn; walk-away expires it
    conversation_max_entries: int = 512
    short_follow_up_max_chars: int = 40  # follow-ups shorter than this inherit the conversation's labels
    sticky_conversations: bool = False   # always-inherit (OpenRouter-style); off by default
    anthropic_prompt_caching: bool = True
    prompt_cache_min_chars: int = 4000   # ~1k tokens; below Anthropic's cacheable minimum, skip
    anthropic_cache_ttl: str | None = None   # None = 5m default; "1h" allowed (2x write cost)
    # A client marks per-turn volatile context (live clock, git branch, active file…) by
    # placing this sentinel in the FIRST system message; everything after it is extracted,
    # the marker removed, and the tail relocated to a trailing block on the last user
    # message — i.e. AFTER every cache breakpoint, so it never invalidates the cached
    # prefix (or the local engine's prefix reuse) and never reaches the classifier. Set to
    # "" to disable (marker then passes through as literal text).
    volatile_sentinel: str = "<<<saint:volatile>>>"


@dataclass(frozen=True)
class EnergyConfig:
    """Electricity-cost inputs for pricing local seats in /status. Local seats carry no API
    charge, but they burn power; combined with a seat's tok/s this yields a real $/Mtok."""
    price_kwh: float = 0.36       # USD per kWh
    host_watts: float = 1500.0    # whole vLLM host at full load (incl. all GPUs)
    gpu_watts: float = 300.0      # per-GPU at full load
    seat_gpus: int = 2            # GPUs per local seat when a backend does not set `gpus`
    total_gpus: int | None = None # GPUs in the host (else the sum over local backends); shares the non-GPU base
    baseline: str | None = None   # cloud backend for the savings counterfactual (else: the policy's hard tier, else the priciest cloud)


@dataclass(frozen=True)
class Config:
    server: ServerConfig
    backends: dict[str, BackendConfig]
    classifier: ClassifierConfig
    routing: RoutingConfig
    logging: LoggingConfig
    johnny: JohnnyConfig | None = None  # present iff any backend is johnny-bound
    cache: CacheConfig = CacheConfig()
    bedrock: BedrockConfig | None = None  # SSO recovery knobs; optional
    energy: EnergyConfig = EnergyConfig()
    toolwatch: ToolwatchConfig = ToolwatchConfig()
    clients: tuple[ClientRule, ...] = ()  # User-Agent → backend rules; first match (config order) wins

    @property
    def has_bedrock(self) -> bool:
        return any(b.provider == "bedrock" for b in self.backends.values())


def _expand(value: str) -> str:
    return os.path.expandvars(os.path.expanduser(value))


# An unknown capability name is almost always a typo, but rejecting it would break a seat
# that genuinely serves a modality SAINT hasn't heard of yet — so warn (once per name) and
# keep it.
_WARNED_CAPS: set[str] = set()


def _read_capabilities(backend: str, provider: str | None, raw: dict) -> tuple[str, ...]:
    """`capabilities` from a [backends.X] table: an explicit list of strings, or the provider
    default when absent (Claude models accept images and documents natively)."""
    if "capabilities" not in raw:
        return ("vision", "document") if provider in ("anthropic", "bedrock") else ()
    value = raw["capabilities"]
    if not isinstance(value, list):
        raise ConfigError(f"backend '{backend}' capabilities must be a list of strings")
    for cap in value:
        if (isinstance(cap, str) and cap not in KNOWN_CAPABILITIES and cap != "text"
                and cap not in _WARNED_CAPS):
            _WARNED_CAPS.add(cap)
            print(f"[saint] backend '{backend}' declares unknown capability '{cap}' "
                  f"(known: {', '.join(sorted(KNOWN_CAPABILITIES))}) — keeping it",
                  file=sys.stderr)
    return tuple(str(cap) for cap in value)


def _read_template_kwargs(backend: str, raw: dict) -> tuple[tuple[str, Any], ...]:
    """`chat_template_kwargs` from a [backends.X] table: an inline TOML table of template
    knobs. Stored sorted as (key, value) pairs so the frozen BackendConfig stays hashable."""
    value = raw.get("chat_template_kwargs")
    if value is None:
        return ()
    if not isinstance(value, dict):
        raise ConfigError(f"backend '{backend}' chat_template_kwargs must be a table, "
                          f'e.g. chat_template_kwargs = {{ reasoning_effort = "medium" }}')
    for k in value:
        if not isinstance(k, str):
            raise ConfigError(f"backend '{backend}' chat_template_kwargs keys must be strings")
    return tuple(sorted((str(k), v) for k, v in value.items()))


def _read_effort_map(backend: str, raw: dict) -> tuple[tuple[str, str], ...]:
    """`reasoning_effort_map` from a [backends.X] table: an inline table of level -> level, strings both ways."""
    value = raw.get("reasoning_effort_map")
    if value is None:
        return ()
    if not isinstance(value, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
        raise ConfigError(f"backend '{backend}' reasoning_effort_map must be a table of strings, "
                          f'e.g. reasoning_effort_map = {{ medium = "low" }}')
    return tuple(sorted((k.strip().lower(), v.strip().lower()) for k, v in value.items()))


def _read_model_info(backend: str, raw: dict) -> tuple[tuple[str, Any], ...]:
    """`model_info` from a [backends.X] table: litellm capabilities for a model litellm does not know. Same shape
    and rules as chat_template_kwargs: an inline table with string keys, stored sorted as (key, value) pairs."""
    value = raw.get("model_info")
    if value is None:
        return ()
    if not isinstance(value, dict):
        raise ConfigError(f"backend '{backend}' model_info must be a table, "
                          f"e.g. model_info = {{ supports_function_calling = true }}")
    for k in value:
        if not isinstance(k, str):
            raise ConfigError(f"backend '{backend}' model_info keys must be strings")
    return tuple(sorted((str(k), v) for k, v in value.items()))


DOMAINS = ("code", "general")
COMPLEXITIES = ("trivial", "medium", "hard")
URGENCIES = ("normal", "urgent", "patient")
PROMPT_STORAGE_MODES = ("full", "hashed", "none")
ALL_CELLS = tuple(f"{d},{c}" for d in DOMAINS for c in COMPLEXITIES)


def _validate(cfg: Config) -> list[str]:
    errors: list[str] = []
    backend_names = set(cfg.backends.keys())

    if cfg.classifier.backend not in backend_names:
        errors.append(
            f"classifier.backend '{cfg.classifier.backend}' is not defined in [backends]"
        )
    fb = cfg.classifier.fallback_backend
    if fb and fb not in backend_names:
        errors.append(
            f"classifier.fallback_backend '{fb}' is not defined in [backends]"
        )
    if cfg.classifier.mode not in ("llm", "embedding", "jev", "laya"):
        errors.append(f"classifier.mode '{cfg.classifier.mode}' must be 'llm', 'embedding', 'jev' or 'laya'")
    if cfg.classifier.mode == "laya":
        qp = cfg.classifier.laya_questions_path
        if not qp:
            errors.append("classifier.laya_questions_path is required when classifier.mode = 'laya' "
                          "(the saint-training.json written next to the fine-tuned checkpoint)")
        elif not Path(qp).expanduser().is_file():
            errors.append(f"classifier.laya_questions_path '{qp}' does not exist")
        if cfg.classifier.laya_fallthrough not in ("llm", "embedding"):
            errors.append("classifier.laya_fallthrough must be 'llm' or 'embedding'")
    # jev/laya keep the embedding head as a fall-through only when asked; with none configured
    # they defer straight to the LLM labeller.
    needs_head = (cfg.classifier.mode == "embedding"
                  or (cfg.classifier.mode == "jev" and cfg.classifier.embedding_backend)
                  or (cfg.classifier.mode == "laya" and cfg.classifier.laya_fallthrough == "embedding"))
    if needs_head:
        eb = cfg.classifier.embedding_backend
        if not eb:
            errors.append("classifier.embedding_backend is required when classifier.mode = 'embedding'")
        elif eb not in backend_names:
            errors.append(f"classifier.embedding_backend '{eb}' is not defined in [backends]")
    if cfg.routing.default_on_failure not in backend_names:
        errors.append(
            f"routing.default_on_failure '{cfg.routing.default_on_failure}'"
            " is not defined in [backends]"
        )

    if cfg.routing.default_urgency not in URGENCIES:
        errors.append(
            f"routing.default_urgency '{cfg.routing.default_urgency}'"
            f" must be one of {list(URGENCIES)}"
        )

    if cfg.logging.prompt_storage not in PROMPT_STORAGE_MODES:
        errors.append(
            f"logging.prompt_storage '{cfg.logging.prompt_storage}'"
            f" must be one of {list(PROMPT_STORAGE_MODES)}"
        )

    for urgency in URGENCIES:
        cells = cfg.routing.policy.get(urgency)
        if cells is None:
            errors.append(f"routing.policy.{urgency} is missing entirely")
            continue
        for cell in ALL_CELLS:
            if cell not in cells:
                errors.append(f"routing.policy.{urgency} missing cell '{cell}'")
            else:
                target = cells[cell]
                if target not in backend_names:
                    errors.append(
                        f"routing.policy.{urgency}['{cell}'] = '{target}'"
                        " is not defined in [backends]"
                    )

    # Backend names + aliases must be unique; aliases must not collide with urgency tokens.
    seen_aliases: dict[str, str] = {}
    for name, b in cfg.backends.items():
        for alias in (name, *b.aliases):
            if alias in URGENCIES:
                errors.append(
                    f"backend '{name}' alias '{alias}' collides with reserved urgency token"
                )
            existing = seen_aliases.get(alias)
            if existing and existing != name:
                errors.append(
                    f"alias '{alias}' is used by both backends '{existing}' and '{name}'"
                )
            seen_aliases[alias] = name

    # --- static baseline + johnny binding rules ---
    bound = [n for n, b in cfg.backends.items() if b.johnny_bound]
    for name, b in cfg.backends.items():
        if not b.johnny_only and not b.is_pool and (not b.provider or not b.model):
            errors.append(
                f"backend '{name}' lacks static provider/model (required unless johnny_only = true)"
            )
        if b.johnny_bound and not b.johnny_only and not b.base_url:
            errors.append(
                f"backend '{name}' is johnny-bound but not johnny_only and has no static base_url baseline"
            )
        if b.while_loading and b.while_loading not in backend_names:
            errors.append(
                f"backend '{name}' while_loading '{b.while_loading}' is not defined in [backends]"
            )
    if bound and cfg.johnny is None:
        errors.append("[johnny] block is required when any backend has a johnny binding")
    if cfg.johnny is not None:
        if cfg.johnny.transport not in ("cli", "http"):
            errors.append(f"[johnny].transport '{cfg.johnny.transport}' must be 'cli' or 'http'")
        if cfg.johnny.transport == "http" and not cfg.johnny.base_url:
            errors.append("[johnny].base_url is required when transport = 'http'")
    if cfg.routing.while_loading and cfg.routing.while_loading not in backend_names:
        errors.append(
            f"routing.while_loading '{cfg.routing.while_loading}' is not defined in [backends]"
        )
    for field in ("multimodal_backend", "embeddings_backend"):
        target = getattr(cfg.routing, field)
        if target and target not in backend_names:
            errors.append(f"routing.{field} '{target}' is not defined in [backends]")
    if cfg.routing.breaker_failures < 1:
        errors.append("routing.breaker_failures must be >= 1")
    if cfg.routing.breaker_cooldown_s <= 0:
        errors.append("routing.breaker_cooldown_s must be > 0")
    for name, b in cfg.backends.items():
        if b.on_error and b.on_error not in backend_names:
            errors.append(f"backend '{name}' on_error '{b.on_error}' is not defined in [backends]")
        if b.on_error == name:
            errors.append(f"backend '{name}' on_error must not point at itself")
        for pf in ("price_in", "price_out", "price_cache_read", "price_cache_write"):
            v = getattr(b, pf)
            if v is not None and v < 0:
                errors.append(f"backend '{name}' {pf} must be >= 0")
        if b.provider == "bedrock":
            if not b.aws_region:
                errors.append(f"backend '{name}' (bedrock) requires aws_region")
            if b.api_key or b.api_key_env:
                errors.append(f"backend '{name}' (bedrock) must not set api_key/api_key_env "
                              "(auth comes from the AWS credential chain)")
            if b.base_url:
                errors.append(f"backend '{name}' (bedrock) must not set base_url")
            if b.johnny_bound:
                errors.append(f"backend '{name}' (bedrock) cannot be johnny-bound")
        else:
            if b.aws_region or b.aws_profile:
                errors.append(f"backend '{name}' sets aws_region/aws_profile but provider "
                              f"is '{b.provider}' (bedrock only)")
        if b.default_max_tokens is not None and b.default_max_tokens < 1:
            errors.append(f"backend '{name}' default_max_tokens must be >= 1")
        if b.chat_template_kwargs and b.provider in ("anthropic", "bedrock"):
            errors.append(f"backend '{name}' chat_template_kwargs does not apply to provider "
                          f"'{b.provider}' (a vLLM/llama.cpp extension — it is never sent)")
    if cfg.bedrock is not None:
        if cfg.bedrock.sso_check_timeout_s <= 0:
            errors.append("bedrock.sso_check_timeout_s must be > 0")
        if cfg.bedrock.auth_cooldown_s <= 0:
            errors.append("bedrock.auth_cooldown_s must be > 0")

    # --- cache knobs ---
    c = cfg.cache
    if c.turn_ttl_s <= 0:
        errors.append("cache.turn_ttl_s must be > 0")
    if c.conversation_ttl_s <= 0:
        errors.append("cache.conversation_ttl_s must be > 0")
    if c.turn_max_entries < 1:
        errors.append("cache.turn_max_entries must be >= 1")
    if c.conversation_max_entries < 1:
        errors.append("cache.conversation_max_entries must be >= 1")
    if c.short_follow_up_max_chars < 0:
        errors.append("cache.short_follow_up_max_chars must be >= 0")
    if c.prompt_cache_min_chars < 0:
        errors.append("cache.prompt_cache_min_chars must be >= 0")
    if c.anthropic_cache_ttl not in (None, "1h"):
        errors.append(
            f"cache.anthropic_cache_ttl '{c.anthropic_cache_ttl}' must be '5m' (default) or '1h'"
        )

    # --- pool backends ---
    for name, b in cfg.backends.items():
        if not b.is_pool:
            continue
        for member in b.pool:
            if member not in backend_names:
                errors.append(f"backend '{name}' pool member '{member}' is not defined in [backends]")
            elif cfg.backends[member].is_pool:
                errors.append(f"backend '{name}' pool member '{member}' is itself a pool (no nesting)")
        if b.pool_strategy not in ("round_robin", "least_loaded"):
            errors.append(f"backend '{name}' strategy '{b.pool_strategy}'"
                          " must be 'round_robin' or 'least_loaded'")
        if b.johnny_role or b.johnny_seat:
            errors.append(f"backend '{name}' is a pool; set johnny_role/johnny_seat on its members, not the pool")
        if b.spill:
            errors.append(f"backend '{name}' is a pool; 'spill' does not apply (the pool walks its members)")
        if b.chat_template_kwargs:
            errors.append(f"backend '{name}' is a pool; set chat_template_kwargs on its members, not the pool")
        if b.local_only and b.on_error:
            errors.append(f"backend '{name}' local_only = true rejects on_error (a pool must not leave the pool)")

    # --- client rules ---
    for r in cfg.clients:
        if not r.user_agent:
            errors.append(f"clients rule '{r.name}' has an empty user_agent")
        if r.backend not in backend_names:
            errors.append(f"clients rule '{r.name}' backend '{r.backend}' is not defined in [backends]")

    return errors


def _usage_since(value) -> str | None:
    """[logging] usage_since → the log's timestamp form, or None. A TOML datetime or a string;
    naive means UTC."""
    if value is None or value == "":
        return None
    from datetime import UTC, datetime
    if isinstance(value, datetime):
        dt = value
    else:
        try:
            dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError as e:
            raise ConfigError(f"[logging] usage_since is not an ISO 8601 timestamp: {value!r}") from e
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat()


def _load_toml(path: Path) -> dict:
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except FileNotFoundError as e:
        raise ValueError(f"Config file not found: {path}") from e
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"Failed to parse TOML at {path}: {e}") from e


# Built-in cloud ladder, auto-configured when ANTHROPIC_API_KEY is present. Each tier is
# injected as a backend IFF the key is set AND no explicit [backends.<name>] already defines
# it (explicit config always wins). This is how SAINT "auto-configures what models are
# available" from keys alone — the runtime config need not list any cloud backend.
_ANTHROPIC_LADDER = (
    # name,            model,               aliases,             price_in, price_out, context
    ("cloud-small",    "claude-haiku-5-5",  ("haiku",),           1.0,  5.0,   200_000),   # Haiku 5.5 since 2026-10-22 (4.5 prices; 5.5 list price unverified)
    ("cloud-medium",   "claude-sonnet-5-5", ("sonnet",),          3.0,  15.0,  1_000_000),   # Sonnet 5.5 since 2026-10-22 (Sonnet 5 prices; unverified)
    ("cloud-large",    "claude-opus-5-5",   ("opus", "claude"),   4.0,  20.0,  1_000_000),   # Opus 5.5 since 2026-09-22 ($4/$20, cache read $0.20)
    ("cloud-exquisite", "claude-fable-5-2", ("fable", "flagship", "exquisite"),         10.0, 50.0,  1_000_000),   # Fable 5.2 since 2026-12-01 (Rick; 5.1 from 2026-10-22) (Fable 5 prices; unverified)
)


def _auto_cloud_backends(existing: dict[str, BackendConfig]) -> dict[str, BackendConfig]:
    """The provider ladders to inject given the current env + explicit config."""
    out: dict[str, BackendConfig] = {}
    if os.environ.get("ANTHROPIC_API_KEY"):
        for name, model, aliases, pin, pout, ctx in _ANTHROPIC_LADDER:
            if name in existing:
                continue
            out[name] = BackendConfig(
                name=name, provider="anthropic", model=model,
                api_key_env="ANTHROPIC_API_KEY", api_key=None, base_url=None,
                aliases=aliases, timeout_s=120,
                on_error=("local-chat" if "local-chat" in existing else None),
                price_in=pin, price_out=pout, context=ctx,
                capabilities=("vision", "document"),
            )
    return out


# Flag file written by `saint classifier status --drift` when boundary drift is out of bounds,
# and read by the server to surface an `x-saint-retrain` response header. Self-clearing.
RETRAIN_FLAG_PATH = "~/.config/saint/retrain-needed.flag"


def load_config(path: Path) -> Config:
    raw = _load_toml(path)

    server_raw = raw.get("server", {})
    server = ServerConfig(
        host=server_raw.get("host", "127.0.0.1"),
        port=int(server_raw.get("port", 4000)),
    )

    backends: dict[str, BackendConfig] = {}
    for name, b in raw.get("backends", {}).items():
        backends[name] = BackendConfig(
            name=name,
            provider=b.get("provider"),  # optional only for johnny_only (validated below)
            capabilities=_read_capabilities(name, b.get("provider"), b),
            model=b.get("model"),
            api_key_env=b.get("api_key_env"),
            api_key=b.get("api_key"),
            base_url=b.get("base_url"),
            aliases=tuple(b.get("aliases", ())),
            timeout_s=int(b.get("timeout_s", 60)),
            johnny_role=b.get("johnny_role"),
            johnny_seat=b.get("johnny_seat"),
            johnny_only=bool(b.get("johnny_only", False)),
            while_loading=b.get("while_loading"),
            on_error=b.get("on_error"),
            spill=tuple(b.get("spill", ())),
            spill_at=int(b.get("spill_at", 6)),
            spill_max_prompt=(int(b["spill_max_prompt"])
                              if b.get("spill_max_prompt") is not None else None),
            priority=int(b["priority"]) if b.get("priority") is not None else None,
            chat_template_kwargs=_read_template_kwargs(name, b),
            reasoning_effort_map=_read_effort_map(name, b),
            model_info=_read_model_info(name, b),
            aws_region=b.get("aws_region"),
            aws_profile=b.get("aws_profile"),
            drop_params=tuple(b.get("drop_params", ())),
            default_max_tokens=(int(b["default_max_tokens"])
                                if b.get("default_max_tokens") is not None else None),
            price_in=float(b["price_in"]) if b.get("price_in") is not None else None,
            price_out=float(b["price_out"]) if b.get("price_out") is not None else None,
            price_cache_read=(float(b["price_cache_read"])
                              if b.get("price_cache_read") is not None else None),
            price_cache_write=(float(b["price_cache_write"])
                               if b.get("price_cache_write") is not None else None),
            context=int(b["context"]) if b.get("context") is not None else None,
            gpus=int(b["gpus"]) if b.get("gpus") is not None else None,
            watts=float(b["watts"]) if b.get("watts") is not None else None,
            tok_s=float(b["tok_s"]) if b.get("tok_s") is not None else None,
            pool=tuple(b.get("pool", ())),
            pool_strategy=str(b.get("strategy", "round_robin")),
            pool_sticky=bool(b.get("sticky", True)),
            local_only=bool(b.get("local_only", False)),
        )

    # Auto-configure provider ladders from key presence (explicit [backends] already win).
    for name, auto in _auto_cloud_backends(backends).items():
        backends[name] = auto

    cls_raw = raw["classifier"]
    classifier = ClassifierConfig(
        backend=cls_raw["backend"],
        fallback_backend=cls_raw.get("fallback_backend"),
        max_input_chars=int(cls_raw.get("max_input_chars", 8000)),
        oversize=str(cls_raw.get("oversize", "fallback")),
        feature_url=cls_raw.get("feature_url"),
        label_files=tuple(cls_raw.get("label_files", ())),
        labels_since=cls_raw.get("labels_since"),
        timeout_s=int(cls_raw.get("timeout_s", 5)),
        prompt_template_path=(
            _expand(cls_raw["prompt_template_path"])
            if cls_raw.get("prompt_template_path") else None
        ),
        mode=cls_raw.get("mode", "llm"),
        embedding_backend=cls_raw.get("embedding_backend"),
        head_path=_expand(cls_raw["head_path"]) if cls_raw.get("head_path") else None,
        min_confidence=float(cls_raw.get("min_confidence", 0.6)),
        jev_model=cls_raw.get("jev_model", "jev-1.13.0"),
        jev_api_key_env=cls_raw.get("jev_api_key_env", "TYPESAFE_API_KEY"),
        jev_base_url=cls_raw.get("jev_base_url", "https://api.typesafe.ai"),
        jev_timeout_s=float(cls_raw.get("jev_timeout_s", 3.0)),
        jev_min_confidence=(float(cls_raw["jev_min_confidence"]) if cls_raw.get("jev_min_confidence") is not None else None),
        laya_url=cls_raw.get("laya_url", "http://127.0.0.1:8130"),
        laya_model=cls_raw.get("laya_model", "english"),
        laya_questions_path=_expand(cls_raw["laya_questions_path"]) if cls_raw.get("laya_questions_path") else None,
        laya_timeout_s=float(cls_raw.get("laya_timeout_s", 2.0)),
        laya_min_confidence=(float(cls_raw["laya_min_confidence"]) if cls_raw.get("laya_min_confidence") is not None else None),
        laya_fallthrough=cls_raw.get("laya_fallthrough", "llm"),
        ignore_after=tuple(cls_raw.get("ignore_after", ())),
    )

    routing_raw = raw["routing"]
    routing = RoutingConfig(
        default_urgency=routing_raw.get("default_urgency", "normal"),
        default_on_failure=routing_raw["default_on_failure"],
        policy={
            urgency: dict(cells)
            for urgency, cells in routing_raw.get("policy", {}).items()
        },
        while_loading=routing_raw.get("while_loading"),
        multimodal_backend=routing_raw.get("multimodal_backend"),
        embeddings_backend=routing_raw.get("embeddings_backend"),
        retry_same_backend=bool(routing_raw.get("retry_same_backend", True)),
        breaker_failures=int(routing_raw.get("breaker_failures", 3)),
        breaker_cooldown_s=float(routing_raw.get("breaker_cooldown_s", 60.0)),
    )

    j_raw = raw.get("johnny")
    johnny = None
    if j_raw is not None:
        johnny = JohnnyConfig(
            transport=j_raw.get("transport", "cli"),
            cli_path=j_raw.get("cli_path", "johnny"),
            base_url=j_raw.get("base_url"),
            resolve_cache_ttl_s=float(j_raw.get("resolve_cache_ttl_s", 1.0)),
            ensure_load=bool(j_raw.get("ensure_load", True)),
        )

    log_raw = raw["logging"]
    logging_cfg = LoggingConfig(
        db_path=_expand(log_raw["db_path"]),
        prompt_storage=log_raw.get("prompt_storage", "full"),
        usage_since=_usage_since(log_raw.get("usage_since")),
    )

    c_raw = raw.get("cache", {})
    cache_ttl = c_raw.get("anthropic_cache_ttl")
    cache = CacheConfig(
        turn_cache=bool(c_raw.get("turn_cache", True)),
        turn_ttl_s=float(c_raw.get("turn_ttl_s", 300.0)),
        turn_max_entries=int(c_raw.get("turn_max_entries", 1024)),
        conversation_affinity=bool(c_raw.get("conversation_affinity", True)),
        conversation_ttl_s=float(c_raw.get("conversation_ttl_s", 900.0)),
        conversation_max_entries=int(c_raw.get("conversation_max_entries", 512)),
        short_follow_up_max_chars=int(c_raw.get("short_follow_up_max_chars", 40)),
        sticky_conversations=bool(c_raw.get("sticky_conversations", False)),
        anthropic_prompt_caching=bool(c_raw.get("anthropic_prompt_caching", True)),
        prompt_cache_min_chars=int(c_raw.get("prompt_cache_min_chars", 4000)),
        anthropic_cache_ttl=None if cache_ttl in (None, "5m") else cache_ttl,
        volatile_sentinel=str(c_raw.get("volatile_sentinel", "<<<saint:volatile>>>")),
    )

    br_raw = raw.get("bedrock")
    bedrock = None
    if br_raw is not None:
        bedrock = BedrockConfig(
            credential_process=(_expand(br_raw["credential_process"])
                                if br_raw.get("credential_process") else None),
            spawn_sso_login=bool(br_raw.get("spawn_sso_login", True)),
            sso_check_timeout_s=float(br_raw.get("sso_check_timeout_s", 8.0)),
            auth_cooldown_s=float(br_raw.get("auth_cooldown_s", 300.0)),
        )

    en_raw = raw.get("energy", {})
    energy = EnergyConfig(
        price_kwh=float(en_raw.get("price_kwh", 0.36)),
        host_watts=float(en_raw.get("host_watts", 1500.0)),
        gpu_watts=float(en_raw.get("gpu_watts", 300.0)),
        seat_gpus=int(en_raw.get("seat_gpus", 2)),
        total_gpus=(int(en_raw["total_gpus"]) if en_raw.get("total_gpus") is not None else None),
        baseline=en_raw.get("baseline"),
    )

    tw_raw = raw.get("toolwatch", {})
    toolwatch = ToolwatchConfig(
        enabled=bool(tw_raw.get("enabled", False)),
        dsn_env=str(tw_raw.get("dsn_env", "NW_DSN")),
        max_command_chars=int(tw_raw.get("max_command_chars", 2000)),
        queue_size=int(tw_raw.get("queue_size", 1000)),
    )

    clients = tuple(
        ClientRule(name=str(c.get("name", "")), user_agent=str(c.get("user_agent", "")),
                   backend=str(c.get("backend", "")))
        for c in raw.get("clients", [])
    )

    cfg = Config(
        server=server,
        backends=backends,
        classifier=classifier,
        routing=routing,
        logging=logging_cfg,
        johnny=johnny,
        cache=cache,
        bedrock=bedrock,
        energy=energy,
        toolwatch=toolwatch,
        clients=clients,
    )
    errors = _validate(cfg)
    if errors:
        raise ValueError("Config errors:\n  - " + "\n  - ".join(errors))
    return cfg


def resolve_backend(cfg: Config, token: str) -> BackendConfig | None:
    if token in cfg.backends:
        return cfg.backends[token]
    for b in cfg.backends.values():
        if token in b.aliases:
            return b
    return None
