# saint

Localhost OpenAI-compatible router that picks between cloud and local LLM backends per
request — an embedding classifier labels each prompt, a per-urgency policy table maps the
labels to a backend, and every decision is logged with receipts (tokens, cache activity,
cost). Built to sit in front of [johnny](https://github.com/rickmellor/johnny)-managed
local seats with cloud escalation for the hard stuff.

## Quickstart

```
uv tool install saint-router  # or: pipx install saint-router / pip install saint-router
saint config init             # writes ~/.config/saint/config.toml from the bundled template
# Edit ~/.config/saint/config.toml — point local backends at your OpenAI-compatible
# servers (vLLM, llama.cpp, johnny seats) and set ANTHROPIC_API_KEY for cloud backends.
saint serve
```

Setting `ANTHROPIC_API_KEY` auto-injects the Anthropic ladder — `cloud-small` (Haiku),
`cloud-medium` (Sonnet), `cloud-large` (Opus), `cloud-exquisite` (Fable; was `cloud-flagship`, renamed 2026-09-23 — aliases `!fable`, `flagship`) — each reachable
per-message by an alias (`!haiku`, `!sonnet`, `!opus`, `!fable`). An explicit
`[backends.<name>]` block always overrides the auto entry. Without the key there are no cloud
backends at all, so a policy that references one fails config validation.

Configure your client (any OpenAI-compatible client — pi, hermes, opencode, Zed, …):

- Base URL: `http://127.0.0.1:4000/v1`
- Model: `saint-auto` (or pin with `saint-cloud-large`, `saint-local-coder`, etc.)

Run it as a user service so it survives reboots:

```ini
# ~/.config/systemd/user/saint.service
[Unit]
Description=SAINT LLM router
After=network.target
[Service]
Environment=PATH=%h/.local/bin:/usr/local/bin:/usr/bin:/bin
EnvironmentFile=-%h/.config/saint/env     # e.g. ANTHROPIC_API_KEY=... (chmod 600)
ExecStart=%h/.local/bin/saint serve
Restart=on-failure
[Install]
WantedBy=default.target
```

## How routing works

1. **Per-message prefix** wins: a leading `!opus` / `@patient` / `!local-coder` overrides
   everything for that one message. `!` and `@` are equivalent sigils — use `@` from
   terminal agents that steal `!` for their own shell escape (pi, opencode). An unknown
   `@token` is treated as ordinary message text (mentions are safe); an unknown `!token`
   is an error (a typo'd directive should fail loud).
2. **Model name** is next: `model = "saint-cloud-large"` pins a backend; `saint-auto`
   runs the classifier; `saint-explain` returns the routing decision without calling the
   destination model.

   > **Only the full `saint-<backend>` id pins.** A bare backend name (`cloud-large`,
   > `local-coder`) is not an error and not a pin — it falls through to the classifier, so a
   > client that thinks it pinned Opus can be quietly served by a local seat. There is no
   > warning; check `x-saint-pinned` on the response, which is absent when nothing pinned.
3. **Classifier** sees the latest user message and returns `(domain ∈ code|general,
   complexity ∈ trivial|medium|hard)`. Agent clients that append memory-recall blocks to
   the user message can list those markers in `classifier.ignore_after` — the classifier
   (and the logged prompt) is truncated at the first marker; dispatch always forwards the
   full message.
4. **Policy table** maps `(urgency, domain, complexity) → backend`. Three urgencies
   (`normal`, `urgent`, `patient`) — set per-message via `@urgent` / `@patient` or
   globally via `default_urgency`.
5. **Multimodal** (image-bearing) requests route to `routing.multimodal_backend`
   (else `default_on_failure`) without classification.

## The classifier

Two-tier: a fast local classifier answers when confident; below the confidence gate it
defers to the **LLM classifier** (`classifier.backend`), whose labels are logged and become
training data. That's a self-improving loop — the prompts the fast classifier is worst at
are exactly what accumulates for the next retrain. Three fast classifiers exist behind
`classifier.mode`:

- **`laya`** (default since 2026-09-26) — a fine-tuned **Laya** decision model
  ([Convai](https://huggingface.co/convaiinnovations/laya), Apache 2.0) served locally by
  `laya-serve` over the Jev `/v1/systemone` wire protocol (`tools/laya_saint_serve.py`). One
  ~22 ms call answers both axes with probabilities; `laya_questions_path` is the exact question
  text it was trained with — part of the model's input. Details, recipe and numbers:
  [docs/local-classifier.md](docs/local-classifier.md).
- **`embedding`** — the older **embedding head** (~30 ms: embed the prompt, run two logistic
  heads over nomic embeddings). Kept trained as the rollback.
- **`jev`** — TypeSafe's hosted Jev over the same protocol (never measured here; cloud only).

```
saint classifier status             # mode, model metadata, live coverage, rows banked
saint classifier status --drift     # replay the live classifier vs recent LLM labels (boundary drift)
saint classifier status --json      # machine-readable, for monitoring jobs (`healthy` bool)
saint classifier train              # (embedding mode) distill the head from logged LLM labels
```

### Laya in numbers (2026-09-26)

- **Routing accuracy 94.6 % → 97.1 %** on the same 2,584 rubric-v3 prompts, with less training
  data per fold (3-fold vs the head's 5-fold), so the gain is not a split artefact. Both error
  types on the hard class dropped: fewer local jobs sent to the cloud, fewer cloud-worthy jobs kept
  local.
- **Coverage 83 % → 96 %** is the bigger win. The head deferred one request in six to a ~400 ms
  LLM call; Laya answers almost everything itself in ~22 ms, so the median classification is
  faster and the tail far shorter (96 % coverage at 97.6 % accuracy on what it answers).
- **Out of the box it was useless, and the naive fine-tune was too.** Zero-shot Laya scored
  60–75 % and over-called `hard` on a third of prompts. Freezing the encoder, or training the
  backbone as a plain classifier in bf16, landed at 86–91 % — below the old head. What worked was
  keeping Laya's own decision head and question interface and training it end to end with Laya's
  proper-scoring loss and fp32 master weights on the existing labels; that recipe held at
  96.5–97.1 % across every hyper-parameter variant tried.
- **Integration reused the parked Jev branch.** Laya's server speaks the Jev wire format, so the
  router change was a local URL, the trained question text on every request, and a `laya-saint`
  user service on the GPU. Retiring the NVIDIA prompt-features model freed 2.4 GB there; the nomic
  head was retrained without it as the rollback.
- **What it does not buy: fewer retrains.** Trained on the curated seeds alone and tested on real
  traffic, Laya generalised no better than the old head (88 % vs 90 %). The first drift run
  already found a new prompt genre where Laya and the LLM labeller disagree on domain. A retrain
  is ~6 min on the GPU; the rubric call on new genres stays human.

### Drift notification

`saint classifier status --drift` replays the current head against recent LLM-labeled rows that
postdate its training, and by default writes or clears `~/.config/saint/retrain-needed.flag`
(`--no-write-flag` to inspect without touching it). The server reads that flag and emits
`x-saint-retrain` on every response, so a client learns the head has drifted from traffic it is
already making — no polling, no monitoring stack. It self-clears when drift returns in bounds.

Run it on a timer. Two things to know:

- **The flag is not proof the check ran.** It is only rewritten when the command *finishes*, so
  a crashed check leaves the previous state — a failure looks exactly like a clean bill of
  health. Check the exit status of the job, not the flag.
- **A small sample reads optimistically.** Right after a retrain there are few comparable rows;
  agreement on a handful of them means little, and the flag deliberately ignores tiny samples.

### Embedding limits

The embedding backend has a hard context window (nomic-embed: 2048 tokens) and no way to ask it
to truncate. A character cap can't stand in for it — prose runs ~4.5 chars/token and JSON ~1.3,
a 3.5× spread — so any cap safe for dense input discards most of a prose prompt. Instead, text
is sent as-is and only what actually overflows is shrunk, per text, so one pathological row
can't fail a batch. Both training and drift report what they truncated.

The trainer only uses rows labeled by the LLM classifier — never the head's own output
(no self-distillation feedback loop) and never cache-reused labels. To bootstrap a fresh
install, `tools/seed_classifier.py` runs a labeled JSONL dataset (`tools/seed_prompts*.jsonl`,
1,200 prompts included) through the real routing pipeline and reports label agreement.
Run seeding with `classifier.mode = "llm"`; flip to `"embedding"` after training. The
serving process hot-reloads the head on file change — no restart after a retrain. In `laya`
mode the same rule holds: Laya's own rows are never training data (`storage.fetch_training_rows`),
and `--drift` replays the served Laya model over the LLM's labels since `labels_since`.

## Agent-loop economics

Agent clients turn one user prompt into N API calls (same last user message, growing tool
history). The `[cache]` section (defaults on) keeps that affordable:

- **Turn cache** — a given (message, urgency) classifies once; loop turns reuse the
  labels (`classifier_used = "cache"`, 0ms). Also kills label flap: a nondeterministic
  LLM classifier can't re-roll `medium→hard` mid-loop and escalate one arbitrary turn.
- **Conversation affinity** — keyed by `hash(first system msg + first non-system msg)`,
  or an explicit `x-session-id` header / `session_id` body field. Short follow-ups
  ("yes, do that") inherit the conversation's labels instead of classifying out of
  context (`classifier_used = "inherited"`). Sliding TTL: active work keeps affinity
  alive, walking away expires it. `sticky_conversations = true` inherits regardless of
  length (off by default).
- **Anthropic prompt caching** — rolling `cache_control` breakpoints on the system
  message and the last text message, so each loop turn re-reads the previous prefix at
  0.1× price and writes only the delta. OpenAI-provider backends cache implicitly;
  local vLLM seats have their own prefix caching. Cache read/write tokens are logged
  per request and priced in `saint log stats`.

Pins, `saint-explain`, and multimodal requests bypass the routing caches; reused labels
never become classifier training data.

## Reliability

- **Dispatch-failure fallback**: per-backend `on_error` names a one-hop fallback (never
  chained — loop-proof). One immediate same-backend retry first
  (`routing.retry_same_backend`). Streaming fails over only *before* the first chunk
  reaches the client. Log rows record the backend that actually served
  (`state_at_dispatch = "dispatch_fallback"`); the journal shows `decided ⤳ served`.
- **Circuit breaker**: `breaker_failures` consecutive failures open a backend's circuit
  for `breaker_cooldown_s` — while open, dispatch skips straight to its fallback.
- Distinct from `while_loading` (a johnny seat is warming up — serve elsewhere
  meanwhile) and `default_on_failure` (the classifier itself failed).

## johnny integration (optional)

saint can route to **johnny-managed local seats** instead of static endpoints. Add a
`johnny_role` (or `johnny_seat`) to a backend plus a `[johnny]` block; when johnny is
reachable and the seat resolves `ready`, johnny's live endpoint + model **override** that
backend's static `base_url`/`model`. Otherwise the backend serves its **static baseline**
(johnny unreachable) or `while_loading` (seat warming up) — and **never blocks** on a
(multi-minute) load. saint stays fully functional with johnny absent.

**Spill (2026-09-23).** A `johnny_role` backend may list other roles whose seats can serve its requests: `spill = ["coder"]`, `spill_at = 6`. On each dispatch SAINT reads the seat's vLLM `/metrics` (`num_requests_running + num_requests_waiting`, cached ~1 s); at or above `spill_at`, or when the seat is not ready, the least-loaded READY seat among the spill roles serves instead (only if it is actually less loaded). Roles not listed anywhere (e.g. `chat`) are never borrowed. Every spill is recorded (`spilled_from`, `spilled_to`, `seat_load` on the request row; `x-saint-spill` / `x-saint-seat-load` response headers) — `saint spills [-p day]` reports how much balancing is happening. **Drain (2026-09-23):** `saint drain <seat|port|role>` writes `~/.config/saint/drain.json` (re-read every dispatch, no restart): the seat stays up but takes no NEW requests — its role spills to another ready seat (or falls back) and it is never a spill target; `saint drain --list` shows in-flight counts, `saint undrain` reverses it, `/admin/drain` is the HTTP form. `johnny down --drain <seat>` = drain → wait for idle → stop → undrain. **Priority (2026-09-23):** `priority = N` on a backend stamps vLLM's request `priority` (lower = sooner; a seat started with `--scheduling-policy priority` orders its queue by it and preempts lower-priority sequences) — chat 0, coder 5, worker 10, so an interactive turn jumps a fan-out's collectors on whichever seat it lands. A client-sent `priority` wins; cloud providers never see it. **Chat template kwargs (2026-11-23):** `chat_template_kwargs = { reasoning_effort = "medium" }` on a backend sets per-backend defaults for the seat's chat template, delivered in `extra_body` like a client-sent value. Needed because a template's own defaults are invisible to the router: the llama.cpp text seat's template defaults `reasoning_effort` to `xhigh`, so an unpinned Claude Code docs turn produced 433K characters of thinking for 1.5K of text (35 min vs 3 min on a worker seat). Merge rule, per key: the backend's keys first, the `X-Inference-Thinking` header's on top of those, the client's own body keys on top of everything — a client sending only `{"enable_thinking": false}` still gets the backend's `reasoning_effort`. Never sent to `anthropic`/`bedrock` (they reject it), so it is a config error there and on a pool (set it on the members). When a request SPILLS to another role's seat, the requesting backend's own value applies — the spill only swaps endpoint + model.

- Integration is over johnny's **CLI** (`johnny resolve`/`up`) or its **HTTP daemon** —
  never a library import, so saint keeps running standalone (and stays LiteLLM-isolated).
- `saint-explain` is **liveness-aware**: it shows the resolved seat, its state/eta, and whether
  the override or the static baseline would serve.
- saint **provides** per-request latency / TTFT / tokens to johnny's telemetry ingest
  spool (best-effort, non-fatal). See the `[johnny]` block in `config.example.toml`.

### Client thinking control — `X-Inference-Thinking`

A client may send the request header `X-Inference-Thinking` on `POST /v1/messages` and
`POST /v1/chat/completions` to ask a seat for a thinking level without spelling out the vLLM
`chat_template_kwargs` extension. Same family as `X-Inference-Origin/-Job/-Session`: SAINT reads
it and it is **never forwarded upstream**. The value is case-insensitive, whitespace ignored:

| header value | applied `chat_template_kwargs` |
|---|---|
| `off` | `{"enable_thinking": false}` |
| `low` / `medium` / `high` / `xhigh` | `{"enable_thinking": true, "reasoning_effort": "<value>"}` |
| `default`, empty, or header absent | nothing |
| anything else | nothing, and ONE warning per distinct bad value per process (not per request) |

Precedence is **per key**: the client's own body `chat_template_kwargs` beats the header, which
beats the backend's config default. A non-dict client `chat_template_kwargs` keeps its old
behaviour (passed through untouched) and the header is then not applied.

**Eligibility:** only an OpenAI-compatible LOCAL seat — `provider = "openai"` with a local
base_url host (loopback, RFC1918, `.home.arpa`, or a single-label name). Cloud providers reject
the key and a remote OpenAI-compatible endpoint (`https://routellm.abacus.ai/v1`) is not ours to
reconfigure, so the header is ignored there: nothing applied, nothing forwarded. The backend that
finally serves decides — after spill, `on_error` and pool selection.

Both endpoints answer with `X-Inference-Thinking-Applied` (streaming and not) whenever the request
carried the header: `enable_thinking=false` for `off`, `reasoning_effort=<value>` for a level, and
`none` when the header contributed nothing (`default`, a bad value, an ineligible backend, or a
client body that already set every key it would have set). It reports the HEADER's contribution
after precedence, so header `medium` against a body `{"reasoning_effort": "high"}` answers
`enable_thinking=true`. No header in, no header out. Parsing, mapping, precedence and eligibility
are pure functions in `saint/thinking.py`; tests in `tests/test_thinking_header.py`.

## Health — `GET /health`

SAINT has no inference engine of its own, so `/health` passes through what the seats report:
every local backend's own `GET /health` (vLLM and llama.cpp serve it at the server root; 200 +
empty body when the engine is up), probed once per distinct seat, in parallel. The answer is
`200 {"status": "ok"}` when every seat SAINT currently routes to — johnny-bound and resolved
`ready` — answers 200, else `503 {"status": "degraded"}`; either way `seats[]` carries each
seat's endpoint, johnny state, the backends that map onto it, and the relayed status code /
body (or the connection error). Loading/absent johnny seats are reported but not counted;
static pins with no johnny binding (experiment seats) are advisory unless `?strict=1` — or
counted always when no `[johnny]` resolver is configured. `GET /health?seat=<backend>` relays
one seat's `/health` code and body verbatim (400 for a cloud backend, 404 for an unknown one).
`/v1/models` remains the cheapest liveness probe of the router process itself.

## Discovery — `GET /status`

`/status` returns the full set of routable choices: every backend with its `kind`
(router/local/cloud), live johnny state, model, endpoint and context window for locals, model
/ context / price for cloud tiers, and a cost `rank`. A client can build its whole seat list
from this rather than hardcoding one — dormant seats simply aren't there, and a seat that comes
up mid-session appears without a config change.

## Embeddings

`POST /v1/embeddings` routes to `routing.embeddings_backend` (johnny-resolved like any
bound backend), so embedding traffic shares the same endpoint, failover, and accounting
as chat. Inputs are never stored in the log.

## AWS Bedrock backends + Claude Code

A backend with `provider = "bedrock"` dispatches to a Bedrock inference profile using the
AWS credential chain (no static keys — `aws_profile` carries the corporate
`credential_process`/SSO). SAINT auto-applies a credential patch so short-lived SSO tokens
refresh transparently, classifies AWS auth failures distinctly (force-open the breaker,
spawn the SSO browser login once, recover via a non-interactive refresh probe on the
breaker's half-open trial), and derives Bedrock Claude cache prices like Anthropic's.

`POST /v1/messages` speaks the **Anthropic Messages API**, so Claude Code can route through
SAINT (point `ANTHROPIC_BASE_URL` at it). It uses the same classifier/policy/cache brain
as chat, forwards the client's own `cache_control` untouched, and strips signed thinking
blocks when a turn switches backends (their signatures are model-bound and would otherwise
400 on Bedrock).

See [`docs/corp-deployment.md`](./docs/corp-deployment.md) and
[`docs/examples/corp-bedrock.toml`](./docs/examples/corp-bedrock.toml) for the full corporate
setup. Install with the extra: `uv tool install 'saint-router[bedrock]'`.

## Observability & accounting

Every response carries routing metadata headers — `x-saint-backend` (the role/backend), `x-saint-model` (the model that answered) and `x-saint-seat` (the physical johnny seat) when known, `x-saint-domain`,
`x-saint-complexity`, `x-saint-classifier`, `x-saint-urgency`, `x-saint-state`,
`x-saint-request-id`, `x-saint-pinned` when a pin was honoured, `x-saint-decided` when a
dispatch fallback changed the server, and `x-saint-retrain` while the classifier drift flag is
set. `curl -si` tells you the whole story without opening the log. Header values are folded to
ASCII, so prose written into the drift flag can't produce an unencodable header.

Every request lands in a SQLite log (`saint log show` / `saint log id <N>`), and the
accounting rolls up with **net savings against a counterfactual**:

```
$ saint log stats --days 7
...
actual est cost   $1.43
all-cloud-large counterfactual (uncached): $9.80
NET SAVINGS $8.38  =  local routing $6.24 + cheaper tiers $0.02 + prompt caching $2.11
```

Local seats are priced too. The `[energy]` block (`price_kwh`, `host_watts`, `gpu_watts`,
`seat_gpus`, `total_gpus` — all tunable, nothing hardcoded) turns a seat's decode rate into
$/Mtok of electricity, so a local seat and a cloud tier can be compared in one unit. Each seat
is charged ITS watts — its GPUs at full load plus a per-GPU share of the host's non-GPU base —
never the whole host. Per backend you can pin what johnny measured: `gpus` (GPUs the seat
occupies), `watts` (draw at load) and `tok_s` (aggregate decode throughput from `johnny bench`);
without `tok_s` the rate falls back to the p75 of per-response decode rate in SAINT's own request
log over substantial responses (which includes queueing and prefill, so it runs low). `saint
savings` prints each seat's watts, tok/s and its source, tok/W and $/Mtok.

Give priced backends `price_in` / `price_out` (USD per Mtok; anthropic cache prices
derive as 0.1× / 1.25× of `price_in`). The counterfactual sends all chat traffic to
`--baseline` (default: `[energy] baseline`, else `default_on_failure` when it is a cloud tier,
else the routing policy's hard tier, else the priciest cloud backend — never a local seat, which
has no cloud price and would report every dollar as OVERSPEND) uncached; the three savings components
provably sum to the net. `--json` for monitoring jobs. Cache advantage can be negative
— write-heavy days are reported honestly.

Log lifecycle: `saint log clear` (reset), `saint log prune --days N` (age out old rows;
rows the classifier trainer can still use are preserved by default).

### Toolwatch — the hosts the models' tool calls name

`[toolwatch] enabled = true` records every tool call the routed models RETURN — the
`curl https://oss-cn-beijing.aliyuncs.com/` kind — plus the hosts its arguments name, into the
`netwatch` PostgreSQL table `tool_calls` (DSN in `NW_DSN`; see `saint/toolwatch.py`). SAINT is
the only place every local-model response passes through, and the shell executing the call may
be on a host the network monitoring cannot see, so the response text is the only reliable record
of the destination. One row per call that names a host or comes from a shell-ish tool, with the
peer IP, session/job/origin attribution, the serving backend and the client's model string.

Passive by construction: nothing blocks, nothing alerts, no name is ever resolved, and a
toolwatch failure can never change a response or a status code. Host extraction is text-only and
deliberately noisy (a last-label stoplist drops `run.py`, `os.path`, `foo.service`); what counts
as external or watched is the database's decision. Off by default because it stores command text.
`GET /status` → `"toolwatch"` reports `queued/written/dropped/enabled`.

## Privacy

Your prompts only go to backends you list in `[backends]`. The system honors what you
configure; there is no separate "privacy mode."

- For **offline / local-only** routing, define only `local-*` backends and set
  `default_on_failure` to one of them. The config validator rejects references to
  undefined backends, so a local-only config has no path that reaches a cloud provider.
- Mind the policy's cloud cells: `code,hard` escalation ships the conversation —
  including agent tool results — to the cloud backend. `@patient` keeps a single
  request local; the `patient` policy tier keeps everything local.
- `saint config show` prints `Cloud backends present: yes/no` so you can verify at a glance.
- Logging defaults to storing full prompt content (`prompt_storage = "full"`) — that's
  what powers classifier training and relabeling. Switch to `"hashed"` or `"none"` in
  `[logging]` if you don't want prompts on disk. Embedding inputs are never stored.

## CLI

```
saint serve                               # start the proxy
                                          #   endpoints: /v1/chat/completions, /v1/messages
                                          #   (Anthropic/Claude Code), /v1/embeddings
saint explain "<prompt>" [--test]         # print routing decision; logs the classification
                                          #   as training data unless --test
saint policy show                         # dump resolved policy tables
saint config init [--path P] [--force]    # write a starter config from the bundled template
saint config show                         # dump validated config (api keys masked)
saint classifier train [--limit N]        # distill the embedding head from logged labels
saint classifier status [--drift] [--json]# head metadata, coverage, drift, retrain nudges
                          [--limit N]       #   rows compared for --drift (default 200)
                          [--no-write-flag] #   inspect without touching the retrain flag
saint log show [--limit N] [--backend X]  # tail recent requests
saint log id <ID>                         # full detail of one request
saint log stats [--days N] [--baseline B] [--json]   # usage, cost, net savings
saint log prune [--days N] [--no-keep-training]      # age out old rows
saint log clear [--yes]                   # delete ALL log rows
saint relabel last <backend> [--note]     # mark last request as "should have been X"
saint relabel by-id <ID> <backend>        # same, by id
```

## Configuration reference

See [`config.example.toml`](./saint/config.example.toml) for the full schema with
comments. Every field is documented inline.

The v1 design history lives under [`openspec/changes/`](./openspec/changes/).
