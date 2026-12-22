# promptkeep hub: the contract

The hub is a server that stores every Claude Code session its users send it: prompts, replies,
tool calls, sub-agents, images, files. The Claude Code plugin is its first client. This document
is the seam between them; both sides are tested against it.

## Principles

1. **The client ships raw bytes; the server interprets them.** Claude Code's transcript format is
   documented as internal and changes between versions. The plugin sends transcript lines verbatim
   and the hub stores them verbatim; sessions, prompts and messages are *derived* and can be
   rebuilt at any time (`promptkeep hub reindex`). A format change costs a re-parse, never data.
2. **Identity comes from the token, never from the payload.** A client cannot say who it is, only
   prove it.
3. **An unpaired machine sends nothing.** A plugin enabled on claude.ai syncs itself to every
   machine that signs in there. Pairing lives in a local file outside Claude's settings, so a
   synced copy is inert until someone pairs that machine.
4. **Nothing is lost quietly, and nothing blocks Claude.** Hooks only trigger a detached uploader
   and always exit 0. The transcript on disk is the queue; a cursor advances only after a 2xx.
   Anything over the size cap leaves a marker saying so.

## Vocabulary

| Term | Meaning |
|---|---|
| identity | whose work it is: `ann`, `ben`. A slug, `[a-z0-9][a-z0-9_-]{0,62}` |
| device | one OS login on one machine; the client mints its UUID at first pairing |
| profile | client side: an identity's hub URL and ingest token on this machine |
| session | a Claude Code session UUID, **scoped by identity** on the hub |
| file | one file of a session: `main.jsonl`, or its path under the session directory |
| segment | client side: a byte range of a file belonging to one profile (or to nobody) |
| epoch | bumps when a file was rewritten in place, so offsets restart without colliding |

The session UUID is the transcript's **file name**, never the `sessionId` inside a record: a
resumed or forked session begins with records copied from its predecessor, which still carry the
predecessor's id (`/resume`) or a `forkedFrom` (`/branch`). Those records are *inherited*: shown
in the session, not counted again. `--fork-session` leaves no such trace, only the old uuids and
timestamps, so a client must not send records older than the fork unless it knows whose they are;
the plugin holds them back.

## Authentication

`Authorization: Bearer pkh_<43 url-safe characters>`. The hub stores only the SHA-256.

| Scope | May |
|---|---|
| `ingest` | write as its one identity from its one device. **Reads nothing** except `/v1/whoami` |
| `read` | read its one identity's sessions |
| `admin` | read everything, move and delete sessions |

Tokens and identities are created with the CLI on the hub's host; there is no endpoint for it.

## Errors

JSON `{"error": "<slug>", "detail": "<human text>"}`. The client's rule:

| Status | Client does |
|---|---|
| network error, 429, 5xx | keep the cursor; retry on the next trigger, with backoff in a run |
| 401, 403 | stop this profile, keep the cursor, surface it in `status` |
| 409 `offset_conflict` | bump the file's epoch, restart the segment |
| 413 `too_large` | split the batch; a single line that is still too large becomes a marker |
| 413 without that slug | not the hub: a proxy's limit. Split; a single line or a file waits, and `status` says so |
| 2xx that does not add up | not the hub either (a login page): as a network error |
| other 4xx | keep the cursor, log, move on to the next file |

The hub must therefore accept **any** line, including one that is not JSON.

## Write endpoints

### `POST /v1/pair` (no auth)
```json
{"code": "ABCD-EFGH", "device": {"id": "<uuid>", "name": "MacBook", "os_user": "ann", "platform": "darwin"}}
```
`200 {"token": "pkh_...", "identity": "ann", "name": "Ann", "device": "MacBook"}`.
A code is single-use, lives 15 minutes, and is compared ignoring case and dashes. Unknown, used
and expired codes are one answer: `403 invalid_code`. More than 10 failures a minute: `429`.
Pairing again for the same (identity, device) revokes that pair's earlier ingest tokens.

### `GET /v1/whoami` (any scope)
`{"identity": "ann", "name": "Ann", "device": "MacBook", "scope": "ingest", "limits": {"max_file_bytes": 52428800, "max_request_bytes": 150994944}}`

### `POST /v1/ingest` (`ingest`), `Content-Encoding: gzip` optional
```json
{
  "session": {"id": "<uuid>", "cwd": "/Users/p/work", "project": "-Users-p-work", "entrypoint": "cli", "plugin_version": "0.1.0"},
  "file": {"path": "main.jsonl", "epoch": 0},
  "lines": [{"offset": 0, "text": "{\"type\":\"user\"}"}]
}
```
`200 {"stored": 1, "duplicates": 0}`; the two always add up to the lines sent, and a client must
check that before it moves its cursor. `text` is the raw line without its newline; `offset` is the
line's byte offset in the file. A line is identified by (session, device, path, epoch, offset):
the same bytes again is a duplicate and a success, different bytes there is `409`. One request is
one transaction. The hub answers 200 only once the lines are committed. `max_request_bytes`
applies to the body **after** decompression, enforced while decompressing. More than 50,000 lines
is a `413` as well.

A line too large to send even alone is replaced, at its own offset, by
`{"type":"promptkeep-skipped","reason":"too_large","bytes":N,"sha256":"..."}`. Bytes that are not
valid UTF-8 arrive as U+FFFD, since JSON cannot carry them. An `atis-latch` record, an opaque value
Claude Code sends Anthropic in a request header, is replaced the same way with the reason `opaque`:
it says nothing about the session and might work like a token. These are the only three cases in
which `raw` differs from the file on the laptop.

### `PUT /v1/sessions/{session_id}/files/{path}` (`ingest`)
A whole file: `tool-results/*`, `subagents/*.meta.json`, `uploads/*` (images as uploaded),
`file-history/*` (files before an edit; the transcript's `file-history-snapshot` records say which),
or an original the user attached (`attachments/<sha256[:12]>-<name>`). Raw body. Headers: `Content-Type`, `X-Promptkeep-Sha256`
(required, verified: `400 hash_mismatch`), and `X-Promptkeep-Session`, the `session` object above
as base64url JSON. Same path again replaces the reference. `200 {"sha256": "...", "size": 1}`, which a client must
compare with what it sent.

Over `max_file_bytes` the client sends an empty body with `X-Promptkeep-Skipped: too_large` and
`X-Promptkeep-Size: <bytes>` instead, and the hub records the file as skipped:
`200 {"sha256": "", "size": <bytes>}`.

`path` is relative, `/`-separated, at most 512 characters, with no empty, `.` or `..` part and no
control characters or backslashes: `400 bad_path`. The hub never uses it as a filesystem path.

## Read endpoints (`read` sees its identity, `admin` sees all; anything else is a `404`)

| | |
|---|---|
| `GET /v1/identities` | slug, name, session and prompt counts, last activity |
| `GET /v1/sessions?identity&device&project&q&since&until&limit&cursor` | newest activity first |
| `GET /v1/sessions/{key}` | one session, with its files and attachments |
| `GET /v1/sessions/{key}/messages?path&after&limit` | derived messages in order |
| `GET /v1/sessions/{key}/raw?path&every` | the stored JSONL, byte for byte: as the file is now, or with `every=true` all versions of it, oldest first |
| `GET /v1/prompts?identity&project&q&since&until&limit&cursor` | what people typed, newest first |
| `GET /v1/blobs/{sha256}?session={key}` | bytes of a blob that session references |
| `POST /v1/sessions/{key}/move {"identity": "ben"}` | admin; later uploads follow the move |
| `DELETE /v1/sessions/{key}` | admin; also drops blobs nothing else references |

`key` is the hub's own id for a session, because the Claude session UUID is only unique within an
identity. Listings answer `{"items": [...], "next_cursor": "..." | null}`. Blobs are served with
`X-Content-Type-Options: nosniff`, `Content-Security-Policy: sandbox`, and as an attachment
unless they are PNG, JPEG, GIF or WebP. Each answer shows one moment of the database, ownership
included.

## Storage

Base64 payloads inside a line are lifted out into content-addressed files,
`blobs/<sha[:2]>/<sha>`, and the string in the raw line is replaced by `$pkblob:<sha256>$`; the
record lists the hashes it really lifted, so text that merely looks like a marker is left alone.
Lifted only when re-encoding gives back the identical string, so `raw` is byte-exact.

## Which identity a session belongs to (client)

First match wins, decided when the session is first seen and pinned to it:

1. `PROMPTKEEP_PROFILE` in the environment (`off` is allowed)
2. what `/promptkeep:use` chose for this session
3. the longest folder rule that contains the session's cwd
4. this machine's default, which may be `ask`

Pairing a second identity on a machine sets the default to `ask`, unless somebody chose a default:
the order of pairing says nothing about who is typing. Under `ask` a session is held on the machine
until `/promptkeep:use` says whose it is, and then belongs to them from its first word.

A session changes hands only while nobody has typed in it. After that, a late reply or a running
sub-agent of the person before can land behind any cut one could make, so `/promptkeep:use ben`
stops recording the transcript, leaves running sub-agents with their owner, and takes effect after
`/clear`. The same goes for a session that is resumed: if the environment or a choice made in that
Claude names somebody else, it is withheld; if only the default or a folder rule does, or the default
is `ask`, the question is asked again. `use off` opens a segment nobody owns, which is never uploaded
and which no later answer or `import` brings back.

A fork is judged by its origin, which is the transcript in the same folder that starts with the same
record id. If that was all the same person's, so is the fork. If any of it was somebody else's or
unclaimed, the fork is withheld whole, since it goes on quoting and summarising it; if any of it was
`off`, so is the fork, for good. If the origin is unknown, only records dated after the fork are
sent, and the rest is counted as withheld. A whole file that is byte-identical to one of the same
name in another session belongs to whoever owns that one.

What nobody owns, other than `off`, can be assigned with `import`. It is never sent by itself, and
a bulk import leaves out sessions that changed hands; those are named one by one with `--only`.
