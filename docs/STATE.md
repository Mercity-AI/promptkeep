# promptkeep — Current State

*Snapshot: 24 September 2026 · `main` after the refactor (PR #4), the reach batch — cost
tracking, `feedback()`, the Responses API adapter with automatic conversation chaining, the
full CLI, `Prompt.variants()` — a hardening pass that found async chat runs being recorded
empty on the real `AsyncOpenAI` (fixed; **the bug is in the published 0.2.0**), and the v1
batch — tree-shaped conversations, `Prompt.load()`, retention, dataset export, the API policy
(§4.15) · v0.2.0 on PyPI, **nothing since is published**, and `main` is not pushed · one open
branch: `typing` (`mypy --strict` clean, rebased onto the v1 batch, awaiting a PR)*

This is the handoff document: what the library is, what is actually built, how to use it, and
where the edges are. Anyone picking this project up should be able to read this and be
productive without reading the whole source tree first. Section 7 is the scorecard against
`ROADMAP-v1.md`.

---

## 1. What this is

A Python library that treats prompts as **first-class objects instead of strings**.

A prompt gets a permanent name, its text gets versioned automatically, and every LLM call made
with it gets recorded — which version ran, with which variables, against which model, what came
back, how many tokens, how long it took. Multi-turn sessions are grouped into conversations,
and calls can be gated before they go out and audited after they come back (checks). All of
it lands in a local SQLite file, written off the request path by a background thread — sampled
and redacted first if you ask — and `promptkeep serve` opens a read-only local dashboard over
it. No server, no account, no network calls.

The design constraint that shapes everything: **it must never get in the way.** If you don't
wrap your OpenAI client, `prompt.text` is a plain string and the library is just nice template
ergonomics. If the database is broken or missing, you lose telemetry — never a completion.

### The problem it solves

Prompts live as string literals scattered across a codebase. They get edited constantly, and
nobody can answer basic questions afterwards:

- Which version of this prompt was live when that bad output happened?
- What did this prompt look like three weeks ago, before someone "improved" it?
- Did the change actually help, or did it just feel better?
- This conversation went wrong at turn 6 — which prompt version was in play?

Git technically has the answer, but git tracks *files*, not prompts, and it can't link a prompt
revision to the outputs it produced. promptkeep tracks the prompt as the unit and hangs the
runs off it.

---

## 2. Status

| | |
|---|---|
| **Package** | `promptkeep` on PyPI — v0.2.0, published 4 July 2026. **v0.3.0 is declared in `pyproject.toml`, described in `CHANGELOG.md`, tagged `v0.3.0` locally and built into `dist/`, but not published** — see §7 for the two blockers. Everything from conversations onward is unreleased on PyPI. |
| **Repo** | `github.com/Mercity-AI/promptkeep` (local dir still named `prompt-manager`) |
| **Branches** | `main`, plus `typing` (strict typing, rebased onto `main` on 24 Sep, to be merged by PR). PR #1 merged `feat/conversations-dashboard`, PR #3 `feat/checks`, PR #4 `refactor`; feature batches are committed straight to main, one commit each. |
| **Tests** | 503, ~4s, no network, verified locally on Python 3.11, 3.12, 3.13 and 3.14 on macOS. Coverage 94%. 16 of them use the real `openai` SDK (dev group): 13 drive its clients over a mock transport, 3 build its response objects. |
| **Size** | ~5,700 LOC Python + ~450 LOC HTML templates · ~5,000 LOC tests |
| **Python** | ≥ 3.11. **No CI yet**: the workflows (ruff, the suite on 3.11–3.14 × Linux/macOS/Windows, an 85% coverage gate; tag-driven publishing) are written in `docs/workflows/` but not enabled — the push token lacks the `workflow` scope. See `TODO.md`. Windows is untested. |
| **Deps** | `peewee>=3.17` only. Extras: `[openai]` → `openai>=1.0`; `[serve]` → fastapi, uvicorn, jinja2. Dev: pytest, pytest-cov, ruff, the serve stack, httpx. |
| **License** | MIT |
| **Maturity** | Beta. Core is solid and covered. Deployable: writes are off the hot path, sampling and redaction exist. Two provider surfaces, both OpenAI-shaped (`chat.completions`, Responses) — which covers OpenRouter and every compatible endpoint. Anthropic and LiteLLM adapters are out of scope by decision (24 Sep). |

```bash
pip install promptkeep            # core
pip install "promptkeep[openai]"  # with the OpenAI integration
pip install "promptkeep[serve]"   # with the local dashboard
```


---

## 3. The data model

Four entities now. Conversations sit beside the prompt lineage and link to it through runs.

```
Prompt  (name — permanent identity)
  └── Version  (one template text, content-hashed, numbered 1..n)
        └── Run  (one LLM execution: variables + rendered text + response)
              ▲
Conversation  (external_id — caller's session/thread id)
  └── Run, Run, Run ...   (ordered by turn_index; a turn need not involve a Prompt)
```

| Entity | Identity | What creates a new one |
|---|---|---|
| **Prompt** | `name` — unique, never changes | first use of a new name |
| **Version** | sha256 of the *normalized* template | any meaningful edit to the template text |
| **Run** | auto id | every call through a wrapped client (tracked prompt *or* active conversation) |
| **Conversation** | `external_id` — caller-supplied, unique | first tracked call under a new id |

**The rule that matters: variables are run data, never version identity.** Changing
`{"focus": "security"}` to `{"focus": "speed"}` does not create a version. Editing the sentence
around it does. Breaking this rule would make the version history useless within a day.

### Tables

`prompts` → `prompt_versions` → `runs` ← `conversations`, plus `checks` → `runs`. Schema
version is tracked in `PRAGMA user_version` (**8**) with a forward-only migration runner in
`migrations.migrate()`; each step runs in its own transaction together with its version bump.

`runs` columns added in v3: `conversation_id`, `turn_index`, `input_text` (the user turn's text,
so a conversation can be replayed even when no `Prompt` was in the message). v8 added
`parent_run_key` — the roadmap's `parent_run_id`, by key rather than row id because the parent
may still be queued — which makes a conversation a tree (§4.15).

---

## 4. Features, as built

### 4.1 The `Prompt` object

```python
from promptkeep import Prompt

review = Prompt(
    text="You are a code reviewer. Focus on {focus}.",
    variables={"focus": "correctness"},
    name="REVIEW_SYSTEM",          # required — this is the identity
)

review.text          # 'You are a code reviewer. Focus on correctness.'  (rendered)
review.raw           # 'You are a code reviewer. Focus on {focus}.'      (template)
review.version       # 1 — resolved lazily from the DB
review.placeholders  # {'focus'}
review.name          # 'REVIEW_SYSTEM'

harsher = review.format(focus="security")   # NEW Prompt, same name/template/version
```

`Prompt` is **immutable** — `__slots__` plus a blocked `__setattr__`. `.format()` derives a new
object rather than mutating. This is what guarantees an object can never drift away from the
version hash it registered under.

Registration is **lazy**: constructing a `Prompt` touches nothing. The version row is written on
first `.text` / `.render()` / `.version` access, memoized per object *and* per process. Version
registration is the one write that stays **synchronous** — `.version` is a value the caller
reads back — but it's one write per unique template per process, not per call.

### 4.2 Version matching

Versions dedup on a **normalized** template: placeholder names are canonicalized to `{v0}`,
`{v1}`, … in order of first appearance.

```python
Prompt("Grade this essay on {var1}.", name="GRADER").version   # 1
Prompt("Grade this essay on {topic}.", name="GRADER").version  # 1 — rename, not a new version
Prompt("Grade this essay harshly on {topic}.", name="GRADER").version  # 2 — wording changed
```

Structure is still respected — repetition patterns, attribute paths and format specs all
distinguish versions. Reverting to old text resolves **back to the original version number**
rather than minting a new one. If variable names carry meaning in your workflow, opt out per
prompt with `exact_match=True`.

### 4.3 Rendering

`{placeholder}` syntax, full `string.Formatter` semantics. **Lenient by default**: unknown
placeholders and JSON braces pass through literally; unparseable templates return unrendered.
Strict mode (`strict=True` per prompt, or `configure(strict=True)`) raises
`MissingVariableError` listing every unresolved placeholder.

### 4.4 The `@prompt` decorator — computed prompts

```python
from promptkeep import prompt

@prompt(name="SUMMARIZE")
def summarize_prompt(style="bullet points", max_words=50):
    return f"Summarize the text as {{style}}. Use at most {max_words} words.\n\nText: {{text}}"

p = summarize_prompt(max_words=100)       # -> a Prompt object
```

The function returns the raw template; the decorator packages it into a `Prompt` with the call's
arguments as the variables dict, and stores `fn_source_hash` on the version row. An `async def`
builder gets an async wrapper — `await summarize_prompt(...)` yields the `Prompt`.

### 4.5 The OpenAI wrapper

```python
from openai import OpenAI
from promptkeep import wrap

OpenAI = wrap(OpenAI)
client = OpenAI()

completion = client.chat.completions.create(
    model="gpt-5.5",
    messages=[
        {"role": "developer", "content": review},   # a Prompt object, passed directly
        {"role": "user", "content": "How do I check isinstance?"},
    ],
)
```

The API receives a **plain string** — byte-for-byte what an unwrapped client would send. A run
row records version, variables, rendered text, model, request params, output text, token usage,
response id and latency.

Supported: `wrap(cls)` and `wrap(instance)` · sync and `AsyncOpenAI` · streaming (proxy writes
the run when the stream closes, including the context-manager form) · multi-part content ·
multiple tracked prompts per call · errors recorded with `status="error"` and re-raised
unchanged · an explicit `promptkeep_conversation=` kwarg, stripped before the request goes out.

Not supported: **`chat.completions` only** — no `responses.create`, no Anthropic, no LiteLLM.
Each of those is now one adapter away: the wrapper is split into a provider-agnostic core
(`integrations/core.py`) and a `ProviderAdapter` (`integrations/base.py`) that answers six
questions about one SDK's shapes; `register_adapter()` adds a third-party one, and
`tests/test_adapters.py` is the contract a new adapter must pass. Never monkey-patches a
provider module; message dicts are copied, never mutated; idempotent via `_pm_instrumented`.

### 4.6 Provenance-carrying strings

`prompt.text` returns `RenderedText`, a `str` subclass carrying hidden `_pm_prompt` /
`_pm_variables` attributes. It behaves identically to `str` everywhere, which is how the wrapper
tracks a prompt without any extra API. `Prompt` itself is deliberately **not** a `str` subclass.

### 4.7 Conversations *(new since v0.2.0)*

```python
import promptkeep

with promptkeep.conversation("user-42-session-9", user_id=42, tenant="acme") as convo:
    client.chat.completions.create(...)     # turn 0
    client.chat.completions.create(...)     # turn 1
    convo.external_id

async with promptkeep.conversation("user-42-session-9"):   # async twin
    await client.chat.completions.create(...)

# escape hatch for call sites that can't wrap a block
client.chat.completions.create(..., promptkeep_conversation="user-42-session-9")
```

`contextvars`-based, so it survives threads and async tasks. The context manager itself never
touches the DB — the conversation row is created (or reused) at record time by the wrapper.
Keyword arguments beyond `title` become metadata, stored once on first sight of the id.

Every call inside a conversation gets a run row **whether or not a `Prompt` was involved**, with
`input_text` capturing the user turn, so a session can be reassembled in full. Turn numbers come
from in-process counters (`storage.reserve_turn_index`) because the DB's `MAX(turn_index)` is
stale while rows sit in the write queue.

The read model is complete: `convo.replay()` rebuilds the session as a chat `messages`
list (system prompt re-emitted whenever the driving version changed, blocked/errored turns
skipped, `system=` swaps in a new prompt for a re-run), plus `versions_used`, `total_tokens`
and `duration`. `history.list_conversations(prompt=, version=)` answers "every session
REVIEW_SYSTEM v4 drove". Not built: `parent_run_id` (tree-shaped conversations — they are
linear) and automatic chaining via `previous_response_id` (needs the Responses API first).
Conversation inference from message-prefix matching remains deliberately unbuilt.

### 4.8 Background writes *(new since v0.2.0)*

`write_mode="background"` is the default. `storage.record_run` builds the complete row (so
timestamps and turn numbers reflect call time) and hands it to `writer.py`: a bounded
`queue.Queue` drained by one lazily-started daemon thread that batches rows per transaction.

- **Bounded, drop-oldest.** Overflow discards the oldest queued run and counts it; a warning
  logs at most every 5s.
- **The worker never dies.** Every batch is exception-shielded.
- **`promptkeep.flush(timeout)`** blocks until the queue drains; an `atexit` hook (registered
  once, on first start) flushes with a 2s budget on interpreter exit.
- **Fork-safe** via `os.register_at_fork` — a child resets to empty state instead of
  double-writing what the parent will also write.
- **`write_mode="sync"`** writes before the call returns (tests use this via conftest);
  **`"off"`** drops run telemetry entirely while version registration keeps working.

### 4.9 History

```python
from promptkeep import history

history.versions("REVIEW_SYSTEM")            # [VersionInfo(...)] oldest first
print(history.diff("REVIEW_SYSTEM", 1, 3))   # unified diff between two versions
history.runs("REVIEW_SYSTEM", version=3, limit=20)   # [RunInfo(...)] newest first
history.all_runs(limit=100)                  # across every prompt
history.list_prompts()                       # [PromptSummary] name + version/run counts
history.list_conversations(limit=100)        # [ConversationSummary] id + turn count
history.list_conversations(prompt="REVIEW_SYSTEM", version=4)   # sessions that version drove
convo = history.conversation("user-42-session-9")    # ConversationInfo: metadata + ordered turns
convo.replay()                               # messages list; replay(system=p) to re-run on p
convo.versions_used / .total_tokens / .duration
history.checks(run_key) / history.verdict()  # check verdicts for one run; its headline
```

`RunInfo` carries `run_key`, `conversation_id`, `turn_index`, `input_text`,
`original_input_text`. Read paths raise normally — a broken query is a bug you want to see.

### 4.10 CLI and local dashboard *(new since v0.2.0)*

```bash
pip install "promptkeep[serve]"
promptkeep serve                                   # http://127.0.0.1:8420, reads ./.promptkeep.db
promptkeep serve --db path/to/prompts.db --port 8420
```

The read commands — plain aligned text, no dependencies, `--db PATH` on each, and none of
them will create a database that isn't there:

```bash
promptkeep list                              # prompts, version and run counts
promptkeep versions NAME [--full]            # the lineage
promptkeep diff NAME 4 5                     # coloured on a terminal
promptkeep runs [NAME] [--version N] [--limit N]
promptkeep convo EXTERNAL_ID                 # transcript, with verdicts and feedback per turn
promptkeep stats NAME                        # per version: runs, errors, pass rate, scores, latency, tokens, cost
promptkeep export [--prompt NAME] [-o FILE]  # JSONL, each run with its labels
```

Each is a presentation of a `history` read; `stats` is backed by `history.stats(name)`.

`serve` launches a FastAPI + Jinja2 app that is read-only,
localhost-bound, and fully offline (no CDN assets, no account, automatic light/dark). Pages:
prompts overview → version lineage → diff between two versions; runs (filterable by prompt and
version); conversations (filterable the same way) → turn-by-turn transcript with the driving
version, check verdicts, and a stats line (turns, tokens, duration, versions used). The server
stack is imported lazily by `cli.py`, never by `promptkeep/__init__.py`.

`examples/seed_demo.py` populates a throwaway DB with rich demo data for the dashboard.

### 4.11 Configuration

```python
promptkeep.configure(
    db_path="path/to/prompts.db",   # default ./.promptkeep.db  ($PROMPTKEEP_DB)
    enabled=True,                   # False = zero persistence   ($PROMPTKEEP_DISABLED)
    strict=False,                   # raise on missing variables
    write_mode="background",        # "background" | "sync" | "off"  ($PROMPTKEEP_WRITE_MODE)
    queue_size=10_000,
    flush_interval=0.5,
    batch_size=100,
    pre=[...], post=[...],          # global checks
    on_block="raise",               # or "return" a stub
    sample_rate=1.0,                # fraction of uneventful runs kept ($PROMPTKEEP_SAMPLE_RATE)
    redact=None,                    # str -> str hook over every stored text field
)
```

Precedence, resolved fresh on every access: `configure()` overrides → env vars → defaults.
Invalid values raise from `configure()`; a bad env value falls back to the default.

### 4.12 Production controls

Both act in `storage.record_run` / `record_check` — the one point every run row and verdict
passes through — so the wrapper, `tracking` and direct storage calls are all covered.

- **`sample_rate`** keeps that fraction of *uneventful* runs. Errors, blocked calls and runs
  with any non-ok verdict (warnings included) are always kept. Inside a conversation the
  decision is derived from the conversation's row id, so a session is kept or dropped whole
  and every process sharing the file agrees. `0.0` = "only problems". Version registration
  is never sampled. Known limit: the decision is made when the run is recorded, so an
  *async* post-check's verdict can't rescue a dropped run — use `mode="blocking"` for checks
  whose failures must be kept. A sampled-out run's `RunHandle.run_key` is `None`.
- **`redact`** (`str -> str`) runs over `rendered_text`, `input_text`, `original_input_text`,
  `output_text`, `error`, the JSON-encoded `variables` and `request_params`, and a verdict's
  `message` / `rewritten`, before the row is queued or written — plaintext never enters the
  background queue. Templates, prompt names and conversation metadata are not redacted. A
  hook that raises or returns a non-string drops the row (logged) rather than storing it
  unredacted.

Not built: `store_outputs=False`, `retention_days`.

### 4.13 Checks

The roadmap's v0.4 milestone, merged as PR #3. Public surface:
`check`, `Verdict`, `CheckContext`, `PromptBlocked`, `RunHandle`, `call`, `acall`, `suppress`.

```python
from promptkeep import Prompt, check, Verdict

@check.pre(name="no_pii")                          # gate: blocking, before the request
def block_pii(ctx) -> Verdict:
    return Verdict.block("email in prompt") if EMAIL_RE.search(ctx.rendered) else Verdict.ok()

@check.post(name="grounded", mode="async")         # audit: default async, off the caller's path
def is_grounded(ctx) -> Verdict:
    return Verdict.from_score(score, threshold=0.7)

review = Prompt("...", name="REVIEW_SYSTEM", pre=[block_pii], post=[is_grounded])

response = client.chat.completions.create(...)     # native response object, untouched
response.promptkeep.run_id / .checks / .verification / .wait() / await .awaited()

result = promptkeep.call(client, model=..., messages=[...])   # or acall(); non-streaming only
result.text, result.verification, result.run_id
```

Built: `Verdict.ok/warn/block/rewrite/from_score` · three scopes (prompt, per-call kwargs,
`configure(pre=, post=)`), deduped · `on_block="raise" | "return"` (stub response) · per-check
`timeout` in a dedicated thread with `on_timeout="open"` (default) or `"closed"` for pre-checks ·
post `mode="async" | "blocking"` · `suppress()` contextvar so an LLM-judge check doesn't record
itself · a crashing check records `status="error"` and never crashes the call · works on the
streaming path · schema v5: `checks` table, `runs.run_key`, `runs.original_input_text`,
`checks.rewritten` · `history.checks(run_key)` / `history.verdict()` · a checks view in the
dashboard · `examples/pii_conversation_demo.py` · README section · 39 tests.

Durability: runs are identified by a client-minted `run_key` (UUID), so checked calls go
through the background writer like every other call — nothing on the request path waits for
SQLite. Async verdicts queue behind their run row; `promptkeep.flush()` waits for
in-flight post-checks, then drains the queue. A pre-check rewrite stores both the original turn
and the rewritten one, and the rewriting check's verdict carries the replacement text.

Not built: `promptkeep.feedback()`.

---

### 4.14 The reach batch *(19 September 2026)*

**Cost.** `runs.cost_usd` (schema v6) is what the provider *reported* — adapters read
`usage.cost`, which OpenRouter sends on every response and on a stream's last chunk. It is
never estimated; OpenAI's own API reports nothing, so those runs are `None`. Surfaces as
`RunInfo.cost_usd`, `ConversationInfo.total_cost`, the dashboard, the CLI.

**Feedback.** `promptkeep.feedback(run_key, score=, label=, comment=)` stores a judgement as
a `checks` row with `phase="feedback"` — same write path as a late verdict, no new table.
Every recorded call (not only checked ones) now carries `response.promptkeep.run_key`.

**Responses API.** `wrap()` also instruments `client.responses.create` (provider
`"openai-responses"`): Prompts as `instructions`, the `input` string, or inside `input`
items; typed stream events. A call with `previous_response_id` joins the conversation of the
run that produced that response; a chain's first call is adopted into a new conversation
(`response:<id>`) as turn 0 — through an in-process index and a queued adoption, so it holds
in background mode (schema v7 indexes `runs.response_id`). Explicit conversations win;
untracked chains are not followed.

**Variants.** `Prompt.variants(name)` returns every stored version as a usable Prompt, bound
to its version. No weighted routing — `compare()` and A/B routing remain open.

`examples/live_smoke.py` makes three tiny real calls (key from the environment) and prints
what was recorded: the check that a live endpoint is shaped the way the adapters read it.
**It has not been run yet** — no key was available in the session that wrote it.

### 4.15 The v1 batch *(24 September 2026)*

**Tree-shaped conversations.** `runs.parent_run_key` (schema v8) names the run a turn
continues from when that isn't the turn before it — a regeneration, a retry, a sub-agent call.
Set by `promptkeep_parent=` (a response, a `RunHandle` or a key) or automatically from a
Responses `previous_response_id` (the in-process response index now maps a response id to its
*primary* run's key as well as its conversation). NULL keeps its old meaning — "followed the
previous turn" — so `ConversationInfo` derives the tree from one rule: `forks`, `leaves`,
`path(run_key)`, and `replay()` following the branch that ends at the latest turn
(`replay(upto=)` for another). Linear conversations read exactly as before. The CLI and
dashboard mark where a branch forks.

**`Prompt.load(name, version=None, *, strict=, pre=, post=)`.** One stored version, pinned or
the highest-numbered, bound to its row like a variant — the prompt registry. Checks and
strictness aren't stored with versions, so they are given at load.

**Retention.** `configure(retention_days=N)` / `PROMPTKEEP_RETENTION_DAYS`. `record_run`
schedules a sweep (first run, then hourly per process): inline in sync mode, a `_kind: "prune"`
queue item in background mode, run after its batch's transaction. `storage.prune()` deletes
conversations whole by `updated_at`, other runs by `created_at`, in 500-row IMMEDIATE
transactions; never prompts or versions. A turn whose conversation vanished under it (a queued
turn, or another process's cache) is recorded unattached instead of failing its batch.
Metadata-only storage needs no new flag: `redact=lambda text: ""`.

**Datasets.** `promptkeep.dataset(prompt, version=, passed=, feedback=, min_feedback=,
limit=)` → a `Dataset` of completed runs with their labels; `to_jsonl()`, `to_dspy()` (DSPy
optional, imported lazily), `to_promptfoo()` (JSONL test cases, reply in
`metadata.reference_output`, no assertions). New module `datasets.py` above `history`;
`history.labels(keys)` is the batch label read (the CLI export uses it too).

**API policy.** `docs/API.md` — what is public, the behavioural contracts, database-file
compatibility, deprecation (a `DeprecationWarning` for at least one minor release). A test in
`test_package.py` pins the public names.

Not done, by decision: benchmarks, the storage backend interface (no second backend to
design it against yet — see §7), `compare()` and weighted routing, Anthropic and LiteLLM.

### 4.16 The hub and the Claude Code plugin *(22 December 2026)*

A second product in the same repository: `promptkeep hub` (`src/promptkeep/hub/`, extra `[hub]`) is a
server that stores whole Claude Code sessions, and `plugins/claude-code/` is the plugin that sends
them, each under the identity its computer was paired with. It shares no tables or code paths with
the library. Not deployed or released yet; what is untested is in `TODO.md`.

Read, in this order: `plugins/claude-code/README.md` (what users see, shared computers included),
`docs/hub/DEPLOY.md` (running one), `docs/hub/PROTOCOL.md` (the contract between the two).

## 5. Architecture

```
src/promptkeep/
├── __init__.py        public API (+ __version__ read from package metadata)
├── rendering.py       render / normalize / placeholder extraction / template_hash
├── config.py          configure() / get_settings() / reset(); sample_rate, redact
├── conversation.py    contextvar-based conversation() context manager
├── writer.py          background queue + daemon thread, drain(), fork hook; sink injected
├── models.py          the peewee tables + new_run_key()
├── migrations.py      forward-only schema steps, applied on open (no migration files)
├── controls.py        sampling decision and redaction, as pure functions
├── storage.py         the DB binding and every write: register_version, conversations,
│                      record_run / record_check, write_batch
├── prompts.py         Prompt + RenderedText          (plural — `prompt` is the decorator)
├── decorator.py       @prompt (sync and async builders)
├── history.py         the read side: queries -> frozen dataclasses; ConversationInfo.replay()
├── checks.py          check.pre/post, Verdict, CheckContext, RunHandle, suppress()
├── tracking.py        record_prompt_run() (resolve version, then storage), flush()
├── cli.py             `promptkeep serve` (lazy-imports the server stack)
├── dashboard/
│   ├── app.py         FastAPI routes, read-only
│   └── templates/     base, prompts, prompt_detail, diff, runs, conversations, conversation_detail
└── integrations/
    ├── __init__.py    re-exports
    ├── base.py        ProviderAdapter / Request / ResponseFields / StreamAbsorber / Target
    ├── core.py        the shared interceptor: one _Call per call; stream proxies
    ├── registry.py    wrap(), is_wrapped(), the adapter list (register_adapter)
    ├── call.py        call() / acall() / CallResult, through the adapter
    └── openai_wrapper.py   OpenAIChatAdapter — the only adapter so far
```

Flow: `Prompt.render()` → `storage.register_version()` (lazy, memoized, sync) → the
interceptor `wrap()` installed builds a `_Call` → resolves the active conversation → runs
pre-checks → provider call → post-checks → `tracking.record_prompt_run()` →
`storage.record_run()` (sampling decision, redaction) → `writer.submit()` → daemon thread →
`storage.write_batch()`. The module graph is a DAG — no function-level intra-package
imports; `tests/test_package.py` enforces it.

### Load-bearing decisions

Breaking any of these breaks the library's contract:

1. **All implicit write paths are exception-shielded** — `register_version`, `record_run`,
   `tracking`, and the whole of `writer`. Losing telemetry is always better than breaking
   someone's LLM call.
2. **Registration is lazy, never at construction.** Import must not do I/O or spawn threads.
3. **Prompt is frozen.** Immutability is what keeps an object consistent with its version hash.
4. **Run writes are asynchronous by default; version registration is not.** Row contents are
   fixed at call time; only the insert is deferred.
5. **The wrapper touches only the object passed to `wrap()`.** No module-level patching.
6. **Rendering is lenient by default.** Strict is opt-in.
7. **Core never imports `openai`** or the server stack. Wrapper tests run against hand-rolled
   fakes; the dashboard is an optional extra.
8. **Conversations are explicit only.** Never inferred from message-history prefixes.
9. **Redaction fails closed; sampling never drops a problem.** A redact hook that raises drops
   the row; errors, blocked calls and non-ok verdicts are stored at any sample rate.

### SQLite specifics (the sharp edges)

- Models bind to a `DatabaseProxy`; `storage._get_db()` initializes it under a lock. Concurrent
  first-connections to a fresh file otherwise race on the WAL switch — a real intermittent test
  failure, twice.
- Registration uses `atomic("IMMEDIATE")` plus a retry loop on `IntegrityError` /
  `OperationalError`. **Do not "simplify" this back to plain `atomic()`.**
- Turn indices are reserved from in-process counters, not `MAX(turn_index)` — the DB is stale
  while rows sit in the background queue.
- Pragmas: WAL, `foreign_keys=1`, `busy_timeout=5000`.
- Schema changes: bump `_SCHEMA_VERSION`, add a forward-only step in `_migrate()` using
  `playhouse.migrate`.

---

## 6. Tests

503 tests, no network, ~4s. Coverage 94% (only `cli._serve`, the uvicorn launcher, is
excluded). Most run against the hand-rolled fakes in `tests/fakes.py`; `test_real_sdk.py` and a
class in `test_responses.py` use the real `openai` SDK (dev group only — the package does not
depend on it) and skip without it.

| File | Tests | Covers |
|---|---:|---|
| `test_checks.py` | 39 | pre/post checks, verdicts, timeouts, rewrite, RunHandle, call()/acall(), streaming |
| `test_rendering.py` | 30 | lenient/strict matrix, JSON braces, normalization |
| `test_adapters.py` | 46 | the adapter contract, run per registered adapter; the registry |
| `test_conversation.py` | 40 | context manager, kwarg path, turn ordering, async, replay(), derived stats, filtered listing, branching (`promptkeep_parent`, forks, leaves, path) |
| `test_prompt.py` | 28 | immutability, versioning, provenance, equality |
| `test_responses.py` | 43 | Responses request shapes, recording, streaming, checks, `previous_response_id` chaining (sync, background, cross-process) and the parents it sets, the real SDK's objects |
| `test_real_sdk.py` | 13 | the real `openai` clients — sync/async, chat/Responses, plain/SSE — over an httpx `MockTransport`; found the async-detection bug |
| `test_cli.py` | 30 | every CLI command's output, error exits, `history.stats()` |
| `test_storage.py` | 28 | dedup, version counters, concurrency, migrations, run_key, conversations, `chain_conversation` |
| `test_cost.py` | 21 | reported cost (response, stream, junk, zero vs none), conversation totals, formatting |
| `test_feedback.py` | 22 | a handle on every recorded call; feedback storage, validation, shielding, redaction |
| `test_openai_wrapper.py` | 28 | substitution, run rows, streaming, async, error paths, async methods hidden behind a sync decorator |
| `test_dashboard.py` | 19 | every route via `TestClient`, 404s, filters, stats line |
| `test_decorator.py` | 16 | defaults, kwargs capture, fn source hash, async builders |
| `test_controls.py` | 15 | sampling (always-keep rules, per-conversation decision, env), redaction (every field, failure modes) |
| `test_writer.py` | 9 | batching, overflow/drop counting, flush, reset, atexit |
| `test_variants.py` | 17 | `Prompt.variants()` and `Prompt.load()`: ordering, latest vs pinned, no new versions, exact_match round-trip, runs filed under the variant, checks at load |
| `test_retention.py` | 28 | the setting and env var, what `prune()` deletes and keeps, chunking, cache eviction, a turn outliving its conversation, the hourly sweep in both write modes |
| `test_datasets.py` | 20 | `dataset()` filters and limit, JSONL / DSPy / promptfoo shapes, field collisions, `history.labels()` |
| `test_history.py` | 7 | versions/diff/runs shaping |
| `test_package.py` | 4 | `__version__` matches `pyproject.toml`; `__all__` resolves; the public surface is pinned; no import cycles |

`tests/conftest.py` gives every test a fresh tmp DB, reset config, `write_mode="sync"`, and a
reset writer — tests never touch a real `.promptkeep.db`.

**`test_storage.py::test_concurrent_registration_from_threads` is the canary.** If a storage
change makes it flaky, the change is wrong, not the test.

```bash
uv sync
uv run pytest -q
uv run pytest -q --cov --cov-fail-under=85       # the CI coverage gate
uv run ruff format src tests examples && uv run ruff check src tests examples
uv run python examples/seed_demo.py && uv run promptkeep serve --db demo.promptkeep.db
```

---

## 7. Roadmap scorecard

Status against `ROADMAP-v1.md`, milestone by milestone. **Done** = on main. **Open** = not
started.

### v0.3 — Foundations

| Item | Status | Notes |
|---|---|---|
| Background writer, `flush()`, atexit, bounded drop-oldest queue | **Done** | `writer.py`, `configure(write_mode/queue_size/flush_interval/batch_size)` |
| Fork safety | **Done** | `os.register_at_fork`, POSIX only |
| `write_mode="sync"` in tests | **Done** | conftest |
| Conversations: schema v3, context manager, async twin, kwarg escape hatch | **Done** | |
| `history.conversation()` with ordered turns | **Done** | |
| `convo.replay()`, `versions_used`, `total_tokens`, `duration` | **Done** | `replay(system=)` for re-runs |
| `history.conversations(prompt=, version=)` filter | **Done** | as `list_conversations(prompt=, version=)` — one name, not two |
| `parent_run_id` (tree-shaped conversations) | **Done** | as `parent_run_key` (schema v8); `promptkeep_parent=`, automatic on Responses chains; `forks` / `leaves` / `path()` / `replay(upto=)` |
| `@prompt` on `async def` | **Done** | |
| `sample_rate` | **Done** | per-conversation decision; async verdicts can't rescue a dropped run |
| `redact` hook | **Done** | fails closed |
| `__version__` via `importlib.metadata` | **Done** | |
| `testing.py` → `examples/`, drop `testing.db` | **Done** | `examples/playground.py` |
| CI (matrix, ruff, coverage gate) | Partial | workflows written in `docs/workflows/`, not enabled — `TODO.md`; deferred by decision (24 Sep) |

### v0.4 — Checks

| Item | Status | Notes |
|---|---|---|
| Pre/post checks, `Verdict`, `RunHandle`, `call()` / `acall()` | **Done** | PR #3 |
| Schema v4 `checks` table, `history.checks()` | **Done** | schema is at v5 |
| Three scopes, `on_block`, per-check timeout + `on_timeout`, `suppress()` | **Done** | answers open question 3 |
| Dashboard checks view | **Done** | |
| `promptkeep.feedback()` | **Done** | rows in `checks`, `phase="feedback"`; every recorded call carries a `run_key` |
| Docs page with real examples | Partial | README section + PII demo; no docs site |

### v0.5 — Reach and visibility (public beta)

| Item | Status | Notes |
|---|---|---|
| `promptkeep serve` — read-only, localhost | **Done** | shipped early, ahead of the milestone |
| Rest of the CLI: `list`, `versions`, `diff`, `runs`, `convo`, `stats`, `export` | **Done** | plain text, no deps; `export` is JSONL only |
| Provider adapter interface (`integrations/base.py`) | **Done** | OpenAI chat is the first adapter; contract suite in `test_adapters.py` |
| OpenAI Responses API + automatic conversation chaining | **Done** | `responses.create` only — `.stream()` / `.parse()` pass through untracked |
| Anthropic adapter | Dropped | not needed (decision, 24 Sep) |
| LiteLLM adapter | Dropped | not needed (decision, 24 Sep) |
| Cost tracking (`cost_usd`, price table) | **Done** | provider-reported only, by decision: no bundled price table |
| `compare()` and `Prompt.variants()` A/B routing | Partial | `Prompt.variants(name)` returns the stored versions and `history.stats()` / `promptkeep stats` is the comparison table; `compare()` and weighted routing deliberately left out |
| Docs site | Open | wanted; Pranav is taking it on |

### v1.0 — Stability

| Item | Status | Notes |
|---|---|---|
| API freeze + deprecation policy | **Done** (policy) | `docs/API.md` + a test pinning the public names; the freeze itself happens at the 1.0 tag |
| `Prompt.load()` version pinning | **Done** | pinned or latest (highest-numbered); checks given at load |
| Dataset export (`to_dspy` / `to_jsonl` / `to_promptfoo`) | **Done** | `promptkeep.dataset()` with verdict and feedback filters; no `where=` string DSL — keyword filters instead |
| Storage backend interface | Deferred | by decision: one implementation is not enough to design the interface against; nothing is blocked on it, and it isn't public API, so it can land after 1.0 |
| Published benchmarks | Dropped for now | by decision (24 Sep) |
| Retention | **Done** | `retention_days`; conversations go whole; `redact=lambda t: ""` covers the roadmap's `store_outputs=False` "metadata only" |

### Engineering standards (roadmap §8)

Done: `CHANGELOG.md` in keep-a-changelog format, sdist trimmed to what a builder needs, PyPI
badges on the README. Written but **not enabled** (`docs/workflows/`, see `TODO.md`): the CI
workflow (matrix 3.11–3.14 × 3 OSes, ruff, 85% coverage gate) and release automation (a pushed
`v*` tag re-runs the suite, checks the tag matches the declared version, publishes via PyPI
Trusted Publishing, opens a GitHub Release).
Semver and the public API are stated (`docs/API.md`). `mypy --strict` is clean on the
`typing` branch, not yet merged. Not started: `CONTRIBUTING.md` / `SECURITY.md` / issue
templates, docs site. The README documents every feature but is not yet rewritten to the "sell in
fifteen seconds" shape (no GIF).

### Open questions (roadmap §10) — where they landed

1. **Default `write_mode`** — decided: background, with `flush()` and a loud README note.
2. **Auto-naming prompts** — not decided; `name` is still required.
3. **Pre-check timeout** — decided on branch: fail open by default, per-check `on_timeout="closed"`.
4. **Does `serve` exist** — decided: yes, read-only and localhost-only.
5. **Chase enterprise** — not decided.
6. **Naming** — decided on branch: `checks`, with `check.pre` / `check.post`.

### Suggested next moves, in order

1. **Merge `typing`** (PR): `mypy --strict` clean — rebased onto the v1 batch on 24 Sep and
   re-verified (strict clean, 503 passing) — with mypy added to the gate.
2. **Run `examples/live_smoke.py`** against OpenRouter (and OpenAI, for the Responses chain)
   — the adapters are tested against fakes and the SDK's own types, not yet a live endpoint.
3. **Push `main` and cut a release — the urgent one.** PyPI is still at 0.2.0, which records
   every `AsyncOpenAI` chat completion empty (see CHANGELOG "Fixed"); anyone using the
   published package with an async client is collecting blank runs. The local `v0.3.0` tag
   is far behind main; decide the number (0.4.0 is the honest one), fold "Unreleased" into
   it, retag, publish.
4. **The docs site** (MkDocs Material, per the roadmap) — `docs/API.md` is written to drop
   straight into it.
5. **Enable CI** when wanted (`TODO.md`) — Windows has never executed this suite.
6. Toward 1.0: `CONTRIBUTING.md` / `SECURITY.md` / issue templates, the README rewrite, then
   the freeze itself — and the storage backend interface once a second backend is real.

---

## 8. Reading order for someone new

1. `README.md` — 5 minutes, the whole user-facing surface
2. `uv run python examples/seed_demo.py` then `promptkeep serve --db demo.promptkeep.db` — see
   versioning, conversations, checks and run tracking in the dashboard; `CHANGELOG.md` for
   what shipped when
3. `AGENTS.md` — the design decisions and the SQLite traps, already written down
4. `src/promptkeep/prompts.py`, `storage.py`, `writer.py` — the three files that carry the model
5. `docs/ROADMAP-v1.md` — where this goes next; section 7 above is the scorecard against it
6. `plan.md` — the original design doc, kept as history. **Do not update it to match code**

---

*Companion document: `ROADMAP-v1.md` — where this goes next.*
