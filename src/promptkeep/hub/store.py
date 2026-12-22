"""The hub's write side: the database binding, tokens, and every stored byte.

Unlike the library's ``storage``, nothing here may lose data quietly: a client
deletes nothing, but it advances its cursor once the hub says 200, so a write
function returns only after its transaction committed with ``synchronous=FULL``.
Whatever is slow (parsing, compressing, writing and fsyncing payloads) happens
before the write lock is taken; the transaction itself only inserts rows and
renames files.

Two invariants hold across crashes and concurrent requests:

* **A ``Blob`` row always has its file.** Bytes are staged in ``tmp/``, fsynced
  and renamed under the SQLite write lock, and only then is the row inserted.
  Files are unlinked under that same lock, after the row's deletion committed.
  A crash can leave an orphan file, never a row without one.
* **An ``Attachment`` is the only claim on a blob**, so it is also what
  decides when one can be dropped.

Connections are per thread. A thread other than the one that called
``open_hub`` wraps its work in ``connection()``.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import re
import secrets
import tempfile
import threading
import time
import unicodedata
import zlib
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import IO, Any

import peewee as pw

from . import derive
from .models import (
    HUB_MODELS,
    Attachment,
    Blob,
    Device,
    Identity,
    PairingCode,
    Record,
    Session,
    SessionFile,
    SessionMove,
    Token,
    hub_proxy,
)

logger = logging.getLogger("promptkeep.hub")

SCHEMA_VERSION = 1

# FULL, not NORMAL: in WAL mode NORMAL may lose the last commits on power
# failure, and those are lines the client has already been told are safe.
_PRAGMAS = {"journal_mode": "wal", "synchronous": "full", "foreign_keys": 1}

# How long a writer waits for the write lock before the client is told to retry.
_LOCK_WAIT_SECONDS = 30

_CHUNK = 1 << 20
_MAX_INTEGER = 2**63 - 1
_TOUCH_INTERVAL = timedelta(minutes=1)
_ABANDONED_SECONDS = 24 * 60 * 60

# No 0/O, 1/I/L: a code is read off one screen and typed into another.
_CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"

_SLUG = re.compile(r"[a-z0-9][a-z0-9_-]{0,62}")
_UUID = re.compile(r"[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_MEDIA_TYPE = re.compile(r"[a-z0-9][a-z0-9.+-]{0,63}/[a-z0-9][a-z0-9.+-]{0,127}")

# A payload shorter than this costs more as a file than it saves in the row.
_MIN_LIFTED = 1024
_BASE64_STRING = re.compile(rf'"([A-Za-z0-9+/]{{{_MIN_LIFTED},}}+={{0,2}})"')
_MARKER = re.compile(r"\$pkblob:([0-9a-f]{64})\$")


# --- what callers see --------------------------------------------------------------


@dataclass(frozen=True)
class Limits:
    """The size caps a hub enforces and reports in ``/v1/whoami``."""

    max_file_bytes: int = 50 * 1024 * 1024
    # One line can hold a file of max_file_bytes twice, as base64: once in the
    # message and once in the tool result beside it.
    max_request_bytes: int = 144 * 1024 * 1024


# Lines in one ingest request. Every line costs a row whatever its size, and the
# write lock is held for all of them: without a cap, a request of tiny lines
# could lock everybody else out for minutes. The client answers 413 by splitting.
MAX_LINES = 50_000


class HubError(Exception):
    """A request the hub refuses: slug and detail for the client, status for HTTP."""

    def __init__(self, slug: str, detail: str, status: int = 400):
        """Keep the three parts apart; str() is for logs and the CLI."""
        super().__init__(f"{slug}: {detail}")
        self.slug = slug
        self.detail = detail
        self.status = status


class OffsetConflict(HubError):
    """Different bytes at an offset the hub already holds: the file was rewritten."""

    def __init__(self, offset: int):
        """The client answers this by starting a new epoch."""
        super().__init__("offset_conflict", f"offset {offset} already holds another line", 409)


@dataclass(frozen=True)
class Principal:
    """Who a token proves the caller to be. Admin tokens have no identity."""

    scope: str
    identity: Identity | None
    device: Device | None


@dataclass(frozen=True)
class PairResult:
    """A completed pairing. The token exists in clear only here."""

    token: str
    identity: Identity
    device: Device


@dataclass(frozen=True)
class IngestResult:
    """How many lines of a batch were new, and how many the hub already had."""

    stored: int
    duplicates: int


# --- the database binding ----------------------------------------------------------

_open_lock = threading.Lock()
_data_dir: Path | None = None


def open_hub(data_dir: Path) -> None:
    """Bind the hub to a data directory, creating it on first use.

    The calling thread's connection stays open until ``close_hub``. That is
    deliberate: SQLite checkpoints and deletes the WAL whenever the last
    connection closes, which per-request connections would trigger constantly.
    """
    close_hub()
    global _data_dir
    with _open_lock:
        # Private to the account the hub runs as; a mounted volume may refuse the chmod.
        root = Path(data_dir)
        for folder in (root, root / "blobs", root / "tmp"):
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            try:
                folder.chmod(0o700)
            except PermissionError:
                logger.warning("hub: could not restrict permissions of %s", folder)

        # The first connection switches the file to WAL, so it is made under the lock.
        database = pw.SqliteDatabase(
            str(root / "hub.db"), pragmas=_PRAGMAS, timeout=_LOCK_WAIT_SECONDS
        )
        hub_proxy.initialize(database)
        database.connect()

        # Create the tables once; the CLI and the server may get here together.
        with database.atomic("IMMEDIATE"):
            version = database.pragma("user_version")
            if version == 0:
                database.create_tables(HUB_MODELS)
                database.pragma("user_version", SCHEMA_VERSION)
        if version > SCHEMA_VERSION:
            database.close()
            hub_proxy.initialize(None)
            raise HubError("newer_schema", f"{root} was written by a newer promptkeep", 500)

        # Uploads a crash cut short. Only old ones: a CLI command opening the hub
        # must not sweep away what the running server is receiving, and must
        # not trip over it finishing with one either.
        for leftover in (root / "tmp").iterdir():
            with suppress(FileNotFoundError):
                if leftover.stat().st_mtime < time.time() - _ABANDONED_SECONDS:
                    leftover.unlink()
        _data_dir = root


def close_hub() -> None:
    """Close this thread's connection and unbind the hub. Safe when not open."""
    global _data_dir
    with _open_lock:
        if _data_dir is not None:
            hub_proxy.close()
            hub_proxy.initialize(None)
            _data_dir = None


@contextmanager
def connection() -> Iterator[None]:
    """A database connection for this thread, closed on the way out if opened here."""
    opened = hub_proxy.connect(reuse_if_open=True)
    try:
        yield
    finally:
        if opened:
            hub_proxy.close()


@contextmanager
def snapshot() -> Iterator[None]:
    """Everything read in this block comes from one moment of the database.

    A read that first checks who owns a session and then fetches its content
    must not have the session move, or grow under a new owner, in between.
    Only for reading: SQLite would refuse to turn this into a write.
    """
    with connection(), hub_proxy.atomic("DEFERRED"):
        yield


@contextmanager
def exclusive() -> Iterator[None]:
    """Nobody writes, moves or deletes anything while this block runs; reads go on."""
    with connection(), _write():
        yield


def data_file() -> Path:
    """The open hub's database file."""
    return _root() / "hub.db"


def scratch_file() -> IO[bytes]:
    """An anonymous file for bytes in transit: memory while small, then the hub's own disk."""
    return tempfile.SpooledTemporaryFile(max_size=_CHUNK, dir=_root() / "tmp")


def blob_path(sha256: str) -> Path:
    """Where a blob's bytes live. The hash is checked, so it can't name another file."""
    if not _SHA256.fullmatch(sha256):
        raise HubError("not_found", "no such blob", 404)
    return _root() / "blobs" / sha256[:2] / sha256


def _root() -> Path:
    """The open hub's data directory."""
    if _data_dir is None:
        raise RuntimeError("the hub is not open; call store.open_hub() first")
    return _data_dir


def _write() -> Any:
    """A write transaction that takes the lock up front.

    IMMEDIATE for the reason given in ``storage._register``: SQLite refuses to
    wait on a read->write upgrade, and everything here reads before it writes.
    """
    return hub_proxy.atomic("IMMEDIATE")


# --- identities, tokens, pairing ---------------------------------------------------


def add_identity(slug: str, name: str | None = None) -> Identity:
    """Create an identity. HubError if the slug is malformed or taken."""
    if not isinstance(slug, str) or not _SLUG.fullmatch(slug):
        raise HubError("bad_identity", "a slug is 1-63 of a-z 0-9 _ -, not starting with _ or -")
    try:
        return Identity.create(slug=slug, name=_label(name) or slug, created_at=_now())
    except pw.IntegrityError as error:
        raise HubError("identity_exists", f"identity {slug!r} already exists", 409) from error


def mint_token(
    scope: str, identity: Identity | str | None = None, device: Device | None = None
) -> str:
    """Create a token and return it; only its hash is kept.

    The scope decides what the token must be tied to: ingest to an identity
    and a device, read to an identity, admin to neither.
    """
    needs = {"ingest": (True, True), "read": (True, False), "admin": (False, False)}
    if needs.get(scope) != (identity is not None, device is not None):
        raise HubError("bad_scope", "a read token needs an identity, an admin token has none")
    owner = _identity(identity) if identity is not None else None

    # 32 random bytes are 43 url-safe characters.
    token = "pkh_" + secrets.token_urlsafe(32)
    Token.create(
        token_hash=_sha256(token),
        hint=token[-4:],
        scope=scope,
        identity=owner,
        device=device,
        created_at=_now(),
    )
    return token


def revoke_token(token_id: int) -> bool:
    """Stop a token from working. False when there is no such live token."""
    revoked = Token.update(revoked_at=_now()).where(
        (Token.id == token_id) & Token.revoked_at.is_null()
    )
    return revoked.execute() == 1


def new_pairing_code(identity_slug: str, minutes: int = 15) -> str:
    """A single-use code that pairs one machine with an identity."""
    owner = _identity(identity_slug)
    letters = "".join(secrets.choice(_CODE_ALPHABET) for _ in range(8))
    PairingCode.create(
        code_hash=_sha256(letters),
        identity=owner,
        created_at=_now(),
        expires_at=_now(timedelta(minutes=minutes)),
    )
    return f"{letters[:4]}-{letters[4:]}"


def pair(code: str, device: dict[str, Any]) -> PairResult:
    """Trade a pairing code for an ingest token bound to one device.

    An unknown, used and expired code fail identically: the caller is not
    authenticated and learns nothing from the difference.
    """
    # Checked before the code, so a malformed request can't probe or burn one.
    client_id = device.get("id") if isinstance(device, dict) else None
    if not isinstance(client_id, str) or not _UUID.fullmatch(client_id):
        raise HubError("bad_request", "device.id must be a UUID")
    letters = code.replace("-", "").strip().upper() if isinstance(code, str) else ""
    code_hash = _sha256(letters)

    now = _now()
    with _write():
        # One conditional update, so of two concurrent requests only one claims it.
        claimed = (
            PairingCode.update(used_at=now)
            .where(
                (PairingCode.code_hash == code_hash)
                & PairingCode.used_at.is_null()
                & (PairingCode.expires_at > now)
            )
            .execute()
        )
        if not claimed:
            raise HubError("invalid_code", "this code is unknown, used or expired", 403)
        identity = PairingCode.get(PairingCode.code_hash == code_hash).identity

        # The machine may be known already, from another identity or an earlier pairing.
        row, _created = Device.get_or_create(
            client_id=client_id, defaults={"name": "unnamed", "created_at": now}
        )
        row.name = _label(device.get("name")) or row.name
        row.os_user = _label(device.get("os_user"))
        row.platform = _label(device.get("platform"))
        row.save()

        # Pairing again replaces the pair's token rather than adding a second one.
        Token.update(revoked_at=now).where(
            (Token.scope == "ingest")
            & (Token.identity == identity)
            & (Token.device == row)
            & Token.revoked_at.is_null()
        ).execute()
        token = mint_token("ingest", identity, row)
    return PairResult(token=token, identity=identity, device=row)


def authenticate(bearer: str | None) -> Principal | None:
    """The principal a live token proves, or None."""
    if not bearer:
        return None
    token = Token.get_or_none((Token.token_hash == _sha256(bearer)) & Token.revoked_at.is_null())
    if token is None:
        return None
    _touch(token)
    return Principal(scope=token.scope, identity=token.identity, device=token.device)


def _touch(token: Token) -> None:
    """Note that a token and its device were seen, at most about once a minute.

    Shielded: a hub too busy to record this can still answer the request.
    """
    if token.last_used_at is not None and token.last_used_at > _now(-_TOUCH_INTERVAL):
        return
    try:
        with _write():
            now = _now()
            Token.update(last_used_at=now).where(Token.id == token.id).execute()
            Device.update(last_seen_at=now).where(Device.id == token.device_id).execute()
    except pw.OperationalError:
        logger.warning("hub: could not record token use", exc_info=True)


def _identity(identity: Identity | str) -> Identity:
    """An identity by slug (or as given); HubError when there is none."""
    if isinstance(identity, Identity):
        return identity
    found = Identity.get_or_none(Identity.slug == identity) if isinstance(identity, str) else None
    if found is None:
        raise HubError("unknown_identity", "no such identity", 404)
    return found


# --- ingest ------------------------------------------------------------------------


@dataclass(frozen=True)
class _Line:
    """One transcript line, ready to be stored: everything slow already done."""

    offset: int
    line_hash: str
    raw: bytes
    text: str
    blobs: dict[str, str | None]
    type: str | None
    uuid: str | None


def ingest(principal: Principal, payload: dict[str, Any]) -> IngestResult:
    """Store a batch of transcript lines: all of them, or none.

    A line is known by its offset. The same bytes again count as a duplicate,
    which is what makes a client's retry harmless; different bytes raise
    OffsetConflict. Returns only once the lines are committed.
    """
    # Refuse what is malformed before doing any work for it.
    if not isinstance(payload, dict):
        raise HubError("bad_request", "the body must be a JSON object")
    info = _session_info(payload.get("session"))
    source = payload.get("file")
    if not isinstance(source, dict):
        raise HubError("bad_request", "file must be an object")
    path = _checked_path(source.get("path"))
    epoch = _checked_integer(source.get("epoch"), "file.epoch")
    lines = _checked_lines(payload.get("lines"))
    if not lines:
        return IngestResult(0, 0)

    with _Stage() as stage:
        # Outside the transaction: hashing, compressing and writing payloads is slow.
        prepared = [_prepare(offset, text, stage) for offset, text in lines]

        with _write():
            session = _session_for(principal, info)
            file, _created = SessionFile.get_or_create(
                session=session, device=principal.device, path=path
            )
            fresh = _new_lines(file, epoch, prepared)

            # Files first, then the rows that promise them.
            payloads = {sha: media for line in fresh for sha, media in line.blobs.items()}
            stage.publish(payloads)
            _claim_lifted(session, payloads, stage)

            records = _insert_lines(file, epoch, fresh)
            if records:
                _derive(derive.index_records, session, file, records)
    return IngestResult(stored=len(fresh), duplicates=len(prepared) - len(fresh))


def _insert_lines(file: SessionFile, epoch: int, lines: list[_Line]) -> list[tuple[Record, str]]:
    """Write new lines, many to a statement; returns each row with its text.

    The rows get their ids here rather than from SQLite, which would hand them
    out one insert at a time. That is safe under the write lock.
    """
    last = Record.select(pw.fn.MAX(Record.id)).scalar() or 0
    now = _now()
    records = [
        Record(
            id=last + number,
            file=file,
            epoch=epoch,
            offset=line.offset,
            line_hash=line.line_hash,
            raw=line.raw,
            blobs=json.dumps(list(line.blobs)) if line.blobs else None,
            type=line.type,
            uuid=line.uuid,
            received_at=now,
        )
        for number, line in enumerate(lines, start=1)
    ]
    for rows in pw.chunked([record.__data__ for record in records], 500):
        Record.insert_many(rows).execute()
    return [(record, line.text) for record, line in zip(records, lines, strict=True)]


def raw_line(record: Record) -> str:
    """The line exactly as the client sent it, lifted payloads back in place."""
    text = zlib.decompress(record.raw).decode("utf-8", "surrogatepass")
    if not record.blobs:
        return text

    # Only the hashes this line really lifted; any other marker is the user's own text.
    encoded = {
        sha: base64.b64encode(blob_path(sha).read_bytes()).decode("ascii")
        for sha in json.loads(record.blobs)
    }
    return _MARKER.sub(lambda match: encoded.get(match[1], match[0]), text)


def _prepare(offset: int, text: str, stage: _Stage) -> _Line:
    """Everything about a line that can be worked out without the database.

    A line that isn't JSON is stored like any other; it just has no payloads
    to lift. surrogatepass because a JSON envelope can carry a lone surrogate,
    and strict UTF-8 can't.
    """
    try:
        document = json.loads(text)
    except (ValueError, RecursionError):
        document = None
    stored, blobs = _lift(text, document, stage)
    fields = document if isinstance(document, dict) else {}
    return _Line(
        offset=offset,
        line_hash=_sha256(text),
        raw=zlib.compress(stored.encode("utf-8", "surrogatepass")),
        text=stored,
        blobs=blobs,
        type=_label(fields.get("type"), 200),
        uuid=_label(fields.get("uuid"), 200),
    )


def _lift(text: str, document: Any, stage: _Stage) -> tuple[str, dict[str, str | None]]:
    """Replace a line's base64 payloads by markers; returns (stored text, sha -> media type).

    The parsed document says which strings are payloads; the replacement
    happens in the raw text, because re-serializing JSON would not give back
    the same bytes. A marker holds no quote and replaces a whole quoted
    string, so it can't merge with its surroundings into another marker. That
    leaves one ambiguity, text that already contains the marker about to be
    written, and such a payload stays where it is.
    """
    candidates = _payload_strings(document) if len(text) > _MIN_LIFTED else {}
    if not candidates:
        return text, {}
    taken = set(_MARKER.findall(text))
    markers: dict[str, str] = {}
    lifted: dict[str, str | None] = {}

    def swap(match: re.Match[str]) -> str:
        """The marker for one quoted string, or the string itself if it isn't a payload."""
        value = match[1]
        if value not in candidates:
            return match[0]

        # The same image often appears twice in a line; decode it once.
        if value not in markers:
            data = _decoded(value)
            sha = hashlib.sha256(data).hexdigest() if data is not None else None
            if sha is None or sha in taken:
                markers[value] = match[0]
            else:
                stage.add(io.BytesIO(data))
                lifted[sha] = candidates[value] or sniff(data)
                markers[value] = f'"$pkblob:{sha}$"'
        return markers[value]

    return _BASE64_STRING.sub(swap, text), lifted


def _payload_strings(document: Any) -> dict[str, str | None]:
    """Long strings under a ``data`` or ``base64`` key, with the media type declared beside them.

    Walked with a stack of our own: nesting depth is the client's choice.
    """
    found: dict[str, str | None] = {}
    pending = [document] if isinstance(document, (dict, list)) else []
    while pending:
        node = pending.pop()

        # The two spellings Claude Code uses, wherever they are nested.
        if isinstance(node, dict):
            for key in ("data", "base64"):
                value = node.get(key)
                if isinstance(value, str) and len(value) >= _MIN_LIFTED:
                    found[value] = found.get(value) or _declared_type(node)

        children = node.values() if isinstance(node, dict) else node
        pending.extend(child for child in children if isinstance(child, (dict, list)))
    return found


def _declared_type(node: dict[str, Any]) -> str | None:
    """The media type a payload's sibling keys name; ``type`` is often just "base64"."""
    for key in ("media_type", "mediaType", "type"):
        media_type = _media_type(node.get(key))
        if media_type is not None:
            return media_type
    return None


def _decoded(value: str) -> bytes | None:
    """The bytes behind a base64 string, or None unless re-encoding gives it back exactly."""
    try:
        data = base64.b64decode(value, validate=True)
    except ValueError:
        return None
    return data if base64.b64encode(data).decode("ascii") == value else None


def _new_lines(file: SessionFile, epoch: int, prepared: list[_Line]) -> list[_Line]:
    """The lines the hub doesn't hold yet, in file order; OffsetConflict if any disagrees."""
    # What is already stored at these offsets.
    known: dict[int, str] = {}
    for offsets in pw.chunked([line.offset for line in prepared], 500):
        stored = Record.select(Record.offset, Record.line_hash).where(
            (Record.file == file) & (Record.epoch == epoch) & (Record.offset.in_(offsets))
        )
        known.update(stored.tuples())

    # Remembering each line as it passes covers an offset repeated within the batch.
    fresh = []
    for line in sorted(prepared, key=lambda line: line.offset):
        if line.offset not in known:
            known[line.offset] = line.line_hash
            fresh.append(line)
        elif known[line.offset] != line.line_hash:
            raise OffsetConflict(line.offset)
    return fresh


def _claim_lifted(session: Session, payloads: dict[str, str | None], stage: _Stage) -> None:
    """Give the session its attachment row for each lifted payload, once per blob."""
    for sha, media_type in payloads.items():
        claim = (
            (Attachment.session == session) & (Attachment.path == "") & (Attachment.sha256 == sha)
        )
        if not Attachment.select().where(claim).exists():
            Attachment.create(
                session=session,
                sha256=sha,
                size=stage.size(sha),
                media_type=media_type,
                created_at=_now(),
            )


def _derive(step: Callable[..., Any], *args: Any) -> None:
    """Run a derivation step in a savepoint, inside the caller's transaction.

    Messages and counters can be rebuilt from the raw lines at any time, so a
    bug in deriving them is logged and undone, and the lines still commit.
    """
    try:
        with hub_proxy.atomic():
            step(*args)
    except Exception:
        logger.exception("hub: derivation failed; `promptkeep hub reindex` will rebuild it")

    # A full disk makes SQLite roll back everything, not just the savepoint.
    if not hub_proxy.connection().in_transaction:
        raise pw.OperationalError("the transaction was rolled back")


# --- whole files -------------------------------------------------------------------


def put_file(
    principal: Principal,
    session: dict[str, Any],
    path: str,
    stream: IO[bytes],
    sha256: str,
    media_type: str | None = None,
) -> Attachment:
    """Store a file under a path of a session, replacing what that path named before.

    stream is read in pieces and never held in memory. The size cap is the
    caller's to enforce, since it is the one receiving the bytes.
    """
    info = _session_info(session)
    path = _checked_path(path)
    with _Stage() as stage:
        # Verify before anything becomes visible.
        actual = stage.add(stream)
        if not isinstance(sha256, str) or actual != sha256.lower():
            raise HubError("hash_mismatch", "the body does not have the promised SHA-256")
        media_type = _media_type(media_type) or sniff(stage.head(actual))

        with _write():
            owner = _session_for(principal, info)
            stage.publish({actual: media_type})
            attachment, orphans = _replace_path(
                owner, path, sha256=actual, size=stage.size(actual), media_type=media_type
            )
    _unlink(orphans)
    return attachment


def skip_file(
    principal: Principal,
    session: dict[str, Any],
    path: str,
    size: int,
    media_type: str | None = None,
) -> Attachment:
    """Record that a file existed but was over the size cap, so its absence is explained."""
    info = _session_info(session)
    path = _checked_path(path)
    size = _checked_integer(size, "size")
    with _write():
        owner = _session_for(principal, info)
        attachment, orphans = _replace_path(
            owner, path, size=size, media_type=_media_type(media_type), status="skipped"
        )
    _unlink(orphans)
    return attachment


def _replace_path(session: Session, path: str, **fields: Any) -> tuple[Attachment, list[str]]:
    """Point a session's path at new content; returns the row and the blobs it orphaned."""
    earlier = list(
        Attachment.select().where((Attachment.session == session) & (Attachment.path == path))
    )
    for row in earlier:
        row.delete_instance()
    attachment = Attachment.create(session=session, path=path, created_at=_now(), **fields)
    return attachment, _orphaned(row.sha256 for row in earlier)


# --- moving and deleting -----------------------------------------------------------


def move_session(key: str, identity_slug: str) -> Session:
    """Give a session to another identity; returns the session it now lives in.

    That is a different row when the target already had this Claude session
    (a user who switched profile half way): the two are merged.
    """
    with _write():
        session = _session_by_key(key)
        target = _identity(identity_slug)
        if session.identity_id == target.id:
            return session
        _redirect_uploads(session, target)

        # The usual case: nothing there yet, so the whole session changes hands.
        existing = Session.get_or_none(identity=target, session_id=session.session_id)
        if existing is None:
            session.identity = target
            session.save(only=[Session.identity])
            _derive(derive.refresh_session, session)
            return session

        # Messages are derived, and usage spans lines; rebuilding beats re-parenting.
        _merge(session, existing)
        _derive(derive.reindex, existing)
        return Session.get_by_id(existing.id)


def delete_session(key: str) -> None:
    """Delete a session, and the blobs no other session claims.

    Its redirects stay: if the laptop is still sending, the rest must not
    reappear under the identity the session was moved away from.
    """
    with _write():
        session = _session_by_key(key)
        claimed = [row.sha256 for row in session.attachments]
        session.delete_instance()
        orphans = _orphaned(claimed)
    _unlink(orphans)


def _redirect_uploads(session: Session, target: Identity) -> None:
    """Send later uploads for a session to its new owner, always in one hop.

    Earlier redirects to the old owner are pointed at the new one, and the new
    owner's own redirect is dropped, so there is no chain to follow and moving
    back leaves no loop.
    """
    same_session = SessionMove.session_id == session.session_id
    SessionMove.update(to_identity=target).where(
        same_session & (SessionMove.to_identity == session.identity_id)
    ).execute()
    SessionMove.delete().where(same_session & (SessionMove.from_identity == target)).execute()
    SessionMove.replace(
        from_identity=session.identity_id, to_identity=target, session_id=session.session_id
    ).execute()


def _merge(source: Session, target: Session) -> None:
    """Move everything in source into target, then delete source.

    Moving first matters: deleting a session cascades to whatever it still has,
    which by then is only rows that target holds an identical copy of.
    """
    # Files: whole where target lacks that path, line by line where it doesn't.
    for file in list(source.files):
        twin = SessionFile.get_or_none(session=target, device=file.device_id, path=file.path)
        if twin is None:
            file.session = target
            file.save()
        else:
            _merge_records(file, twin)

    # Attachments: two uploads that differ under one path are both kept.
    held = {(row.path, row.sha256, row.status) for row in target.attachments}
    for row in list(source.attachments):
        if (row.path, row.sha256, row.status) not in held:
            row.session = target
            row.save()
    source.delete_instance()


def _merge_records(file: SessionFile, twin: SessionFile) -> None:
    """Move a file's records into its twin, epoch by epoch.

    The two normally hold different stretches of one transcript, so offsets
    don't meet. Where they do and the bytes agree, one copy is enough. Where
    they disagree the transcript was rewritten in between, which is what an
    epoch is for: the whole epoch gets a number neither file has used.
    """
    epochs = Record.select(Record.epoch).where(Record.file == file).distinct()
    for (epoch,) in list(epochs.order_by(Record.epoch).tuples()):
        # Both sides' lines at this epoch.
        moving = (Record.file == file) & (Record.epoch == epoch)
        lines = Record.select(Record.id, Record.offset, Record.line_hash)
        rows = list(lines.where(moving).tuples())
        theirs = lines.where((Record.file == twin) & (Record.epoch == epoch)).tuples()
        held = {offset: line_hash for _, offset, line_hash in theirs}

        # Renumber on a disagreement; otherwise move what the twin lacks.
        if any(held.get(offset, line_hash) != line_hash for _, offset, line_hash in rows):
            unused = (
                1
                + Record.select(pw.fn.MAX(Record.epoch))
                .where(Record.file.in_([file, twin]))
                .scalar()
            )
            Record.update(file=twin, epoch=unused).where(moving).execute()
        else:
            ids = [row_id for row_id, offset, _ in rows if offset not in held]
            for batch in pw.chunked(ids, 500):
                Record.update(file=twin).where(Record.id.in_(batch)).execute()


def _session_by_key(key: str) -> Session:
    """A session by the hub's own key; HubError when there is none."""
    session = Session.get_or_none(Session.key == key) if isinstance(key, str) else None
    if session is None:
        raise HubError("not_found", "no such session", 404)
    return session


# --- sessions ----------------------------------------------------------------------


@dataclass(frozen=True)
class _SessionInfo:
    """The ``session`` object a client sends with everything."""

    session_id: str
    labels: dict[str, str | None]


def _session_info(value: Any) -> _SessionInfo:
    """Check the ``session`` object: the id is required, the rest describes it."""
    session_id = value.get("id") if isinstance(value, dict) else None
    if not isinstance(session_id, str) or not _UUID.fullmatch(session_id):
        raise HubError("bad_request", "session.id must be a UUID")
    fields = ("cwd", "project", "entrypoint", "plugin_version")
    return _SessionInfo(session_id, {field: _label(value.get(field)) for field in fields})


def _session_for(principal: Principal, info: _SessionInfo) -> Session:
    """The session this principal's upload belongs to, created on first sight.

    The owner is the token's identity, or whoever an admin moved this session
    to since. Call inside the write transaction.
    """
    if principal.identity is None or principal.device is None:
        raise HubError("forbidden", "only an ingest token may write", 403)
    move = SessionMove.get_or_none(
        (SessionMove.from_identity == principal.identity)
        & (SessionMove.session_id == info.session_id)
    )
    owner_id = move.to_identity_id if move is not None else principal.identity.id

    session = Session.get_or_none(identity=owner_id, session_id=info.session_id)
    if session is None:
        return Session.create(
            key=secrets.token_hex(8),
            identity=owner_id,
            device=principal.device,
            session_id=info.session_id,
            created_at=_now(),
            **info.labels,
        )

    # The first upload may not have known everything; what it did say stands.
    missing = {
        field: label
        for field, label in info.labels.items()
        if label is not None and getattr(session, field) is None
    }
    if missing:
        Session.update(**missing).where(Session.id == session.id).execute()
        session = Session.get_by_id(session.id)
    return session


# --- blobs -------------------------------------------------------------------------


class _Stage:
    """Payloads written and fsynced in ``tmp/``, waiting for a transaction to publish them.

    Leaving the block deletes whatever wasn't published, so a refused or failed
    request leaves nothing behind.
    """

    def __init__(self) -> None:
        """Start with nothing staged."""
        self._files: dict[str, tuple[Path, int]] = {}

    def __enter__(self) -> _Stage:
        """Use as a context manager; see the class."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Drop what no transaction claimed."""
        for path, _size in self._files.values():
            path.unlink(missing_ok=True)

    def add(self, stream: IO[bytes]) -> str:
        """Write a stream to disk and return its SHA-256."""
        path = _root() / "tmp" / secrets.token_hex(16)
        digest = hashlib.sha256()
        size = 0

        # Durable before it has a name anyone could look up.
        try:
            with open(path, "xb") as file:
                while chunk := stream.read(_CHUNK):
                    file.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
                file.flush()
                os.fsync(file.fileno())
        except BaseException:
            path.unlink(missing_ok=True)
            raise

        # The same payload twice in one request needs one file.
        sha = digest.hexdigest()
        if sha in self._files:
            path.unlink(missing_ok=True)
        else:
            self._files[sha] = (path, size)
        return sha

    def size(self, sha256: str) -> int:
        """How many bytes a staged payload has."""
        return self._files[sha256][1]

    def head(self, sha256: str) -> bytes:
        """A staged payload's first bytes, for ``sniff``. Only before publishing."""
        with open(self._files[sha256][0], "rb") as file:
            return file.read(16)

    def publish(self, payloads: dict[str, str | None]) -> None:
        """Rename payloads (sha -> media type) into place, then insert their rows.

        Call inside the write transaction: holding the lock is what keeps
        ``_unlink`` from removing a file between its rename and its row. A
        blob that exists already is replaced by the same bytes, which repairs
        a damaged one.
        """
        if not payloads:
            return

        folders = {_root() / "blobs"}
        for sha in payloads:
            target = blob_path(sha)
            target.parent.mkdir(mode=0o700, exist_ok=True)
            os.replace(self._files[sha][0], target)
            folders.add(target.parent)

        # A rename is durable once its directory is.
        for folder in folders:
            _fsync_directory(folder)

        for sha, media_type in payloads.items():
            Blob.insert(
                sha256=sha, size=self.size(sha), media_type=media_type, created_at=_now()
            ).on_conflict_ignore().execute()


def _orphaned(hashes: Iterable[str]) -> list[str]:
    """Delete the rows of blobs nothing claims any more; their files go to ``_unlink``.

    Call inside the transaction that dropped the claims.
    """
    orphans = [
        sha
        for sha in set(hashes) - {""}
        if not Attachment.select().where(Attachment.sha256 == sha).exists()
    ]
    for sha in orphans:
        Blob.delete().where(Blob.sha256 == sha).execute()
    return orphans


def _unlink(orphans: list[str]) -> None:
    """Remove orphaned files, once the deletion of their rows has committed.

    In a transaction of its own, and looking again: an upload may have brought
    the same bytes back in the meantime.
    """
    if not orphans:
        return
    with _write():
        for sha in orphans:
            if not Blob.select().where(Blob.sha256 == sha).exists():
                blob_path(sha).unlink(missing_ok=True)


def _fsync_directory(folder: Path) -> None:
    """Flush a directory's entries to disk."""
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def sniff(head: bytes) -> str | None:
    """A media type from a file's first bytes, for the few kinds worth recognising."""
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    if head.startswith(b"%PDF-"):
        return "application/pdf"
    return None


# --- checking what a client sent ---------------------------------------------------


def _checked_path(path: Any) -> str:
    """A path inside a session, or HubError. Only ever a name, never opened."""
    if (
        not isinstance(path, str)
        or len(path) > 512
        or "\\" in path
        or any(part in ("", ".", "..") for part in path.split("/"))
        or any(unicodedata.category(char) in ("Cc", "Cs") for char in path)
    ):
        raise HubError("bad_path", "path must be relative, /-separated and at most 512 characters")
    return path


def _checked_integer(value: Any, what: str) -> int:
    """A non-negative integer SQLite can hold. True is an int to Python, not here."""
    if type(value) is not int or not 0 <= value <= _MAX_INTEGER:
        raise HubError("bad_request", f"{what} must be a non-negative integer")
    return value


def _checked_lines(value: Any) -> list[tuple[int, str]]:
    """The batch as (offset, text) pairs. Any text will do, whatever it contains."""
    if not isinstance(value, list):
        raise HubError("bad_request", "lines must be a list")
    if len(value) > MAX_LINES:
        raise HubError("too_large", f"more than {MAX_LINES} lines in one request", 413)
    lines = []
    for line in value:
        if not isinstance(line, dict) or not isinstance(line.get("text"), str):
            raise HubError("bad_request", "a line needs an offset and a text")
        lines.append((_checked_integer(line.get("offset"), "offset"), line["text"]))
    return lines


def _label(value: Any, limit: int = 4096) -> str | None:
    """A descriptive string made safe for a TEXT column, or None.

    Lenient on purpose: a cwd of the wrong type or with an unpaired surrogate
    costs the label, not the lines it came with.
    """
    if not isinstance(value, str):
        return None
    text = value[:limit].replace("\0", "").encode("utf-8", "replace").decode("utf-8")
    return text or None


def _media_type(value: Any) -> str | None:
    """A bare ``type/subtype``, or None. Checked because it ends up in a response header."""
    if not isinstance(value, str):
        return None
    media_type = value.split(";")[0].strip().lower()
    return media_type if _MEDIA_TYPE.fullmatch(media_type) else None


def _sha256(text: str) -> str:
    """SHA-256 of a string, lone surrogates included."""
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _now(shift: timedelta = timedelta(0)) -> str:
    """UTC time as ISO-8601, always the same width so that strings compare as times."""
    return (datetime.now(UTC) + shift).isoformat(timespec="microseconds")
