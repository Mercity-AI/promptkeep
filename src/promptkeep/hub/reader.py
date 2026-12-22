"""The hub's read side: what is stored, as dicts ready to be JSON.

The API, the CLI and a later web UI all present these functions and query
nothing themselves. The first argument of each is ``scope``: the slug of the
one identity the caller may see, or None for all of them. It is applied to
every query here, so a caller can't forget it, and what lies outside it does
not exist: an unknown key and somebody else's both give None.

Listings answer ``{"items": [...], "next_cursor": str | None}``. A cursor is
the place the page ended, not a count of rows, so rows that arrive while
someone is paging are neither skipped over nor shown twice. A malformed
cursor, time or query raises ValueError.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import peewee as pw

from . import store
from .models import Attachment, Device, Identity, Message, Record, Session, SessionFile, Token
from .transcript import MAIN_FILE, normalise_time

Listing = dict[str, Any]

# The most items in one page, whatever was asked for.
_MAX_LIMIT = 500

# SQLite refuses a LIKE pattern longer than 50,000 bytes.
_MAX_QUERY = 1000

# Records fetched at a time when streaming a file's raw lines.
_RAW_CHUNK = 100

_TOKENS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")


# --- listings --------------------------------------------------------------------------


def identities(scope: str | None) -> Listing:
    """Every visible identity with its totals. All on one page: there are never many."""
    rows = (
        Identity.select(
            Identity.slug,
            Identity.name,
            pw.fn.COUNT(Session.id),
            pw.fn.COALESCE(pw.fn.SUM(Session.prompt_count), 0),
            pw.fn.MAX(Session.last_activity_at),
        )
        .join(Session, pw.JOIN.LEFT_OUTER)
        .where(_visible(scope))
        .group_by(Identity.id)
        .order_by(Identity.slug)
        .tuples()
    )
    names = ("slug", "name", "sessions", "prompts", "last_activity_at")
    return {"items": [dict(zip(names, row, strict=True)) for row in rows], "next_cursor": None}


def sessions(
    scope: str | None,
    *,
    identity: str | None = None,
    device: str | None = None,
    project: str | None = None,
    q: str | None = None,
    since: str | None = None,
    until: str | None = None,
    limit: int = 50,
    cursor: str | None = None,
) -> Listing:
    """Sessions, newest activity first; those with none of their own come last.

    ``device`` is a device's id or name, ``project`` a session's project or
    cwd. ``q`` is looked for in the title, the cwd and everything typed.
    ``since`` and ``until`` bound the last activity, the latter exclusively.
    """
    where = _visible(scope) & _between(Session.last_activity_at, since, until)
    if identity is not None:
        where &= Identity.slug == identity
    if device is not None:
        where &= (Device.client_id == device) | (Device.name == device)
    if project is not None:
        where &= (Session.project == project) | (Session.cwd == project)
    if q:
        typed = Message.select(Message.id).where(
            (Message.session == Session.id)
            & (Message.kind == "prompt")
            & ~Message.inherited
            & _contains(Message.text, q)
        )
        where &= _contains(Session.title, q) | _contains(Session.cwd, q) | pw.fn.EXISTS(typed)

    # The id breaks ties, and stands in for the time where there is none.
    activity = pw.fn.COALESCE(Session.last_activity_at, "")
    if cursor is not None:
        where &= pw.Tuple(activity, Session.id) < _decoded(cursor, str, int)
    rows = _sessions().where(where).order_by(activity.desc(), Session.id.desc())
    return _page(rows, limit, _session_item, lambda row: (row.last_activity_at or "", row.id))


def prompts(
    scope: str | None,
    *,
    identity: str | None = None,
    project: str | None = None,
    q: str | None = None,
    since: str | None = None,
    until: str | None = None,
    limit: int = 50,
    cursor: str | None = None,
) -> Listing:
    """What people typed, newest first, across sessions. Filters are as in ``sessions``."""
    where = _visible(scope) & (Message.kind == "prompt") & ~Message.inherited
    where &= _between(Message.timestamp, since, until)
    if identity is not None:
        where &= Identity.slug == identity
    if project is not None:
        where &= (Session.project == project) | (Session.cwd == project)
    if q:
        where &= _contains(Message.text, q)

    # A record holds one prompt at most, and unlike a message it keeps its id
    # through a reindex, so it is what breaks ties.
    if cursor is not None:
        where &= pw.Tuple(Message.timestamp, Message.record) < _decoded(cursor, str, int)
    rows = (
        Message.select(Message, Session, Identity)
        .join(Session)
        .join(Identity)
        .where(where)
        .order_by(Message.timestamp.desc(), Message.record.desc())
    )
    return _page(rows, limit, _prompt_item, lambda row: (row.timestamp, row.record_id))


def tokens(scope: str | None) -> Listing:
    """Every token that was ever made, oldest first; only an unscoped caller sees admin ones."""
    rows = (
        Token.select(Token, Identity, Device)
        .join(Identity, pw.JOIN.LEFT_OUTER)
        .switch(Token)
        .join(Device, pw.JOIN.LEFT_OUTER)
        .where(_visible(scope))
        .order_by(Token.id)
    )
    items = [
        {
            "id": row.id,
            "scope": row.scope,
            "identity": row.identity.slug if row.identity_id else None,
            "device": row.device.name if row.device_id else None,
            "hint": row.hint,
            "created_at": row.created_at,
            "last_used_at": row.last_used_at,
            "revoked_at": row.revoked_at,
        }
        for row in rows
    ]
    return {"items": items, "next_cursor": None}


# --- one session -----------------------------------------------------------------------


def session(scope: str | None, key: str) -> dict[str, Any] | None:
    """One session as it is listed, plus its files and attachments."""
    found = _find(scope, key)
    if found is None:
        return None

    # Its transcripts, the main one and the sub-agents', with how long each is.
    files = (
        SessionFile.select(SessionFile.path, Device.name, pw.fn.COUNT(Record.id))
        .join(Device)
        .switch(SessionFile)
        .join(Record, pw.JOIN.LEFT_OUTER)
        .where(SessionFile.session == found)
        .group_by(SessionFile.id)
        .order_by(SessionFile.path != MAIN_FILE, SessionFile.path, SessionFile.id)
        .tuples()
    )

    # A payload lifted out of a line has no path; a skipped file has no hash.
    attachments = found.attachments.order_by(Attachment.path, Attachment.id)
    return {
        **_session_item(found),
        "files": [dict(zip(("path", "device", "lines"), row, strict=True)) for row in files],
        "attachments": [
            {
                "path": row.path or None,
                "sha256": row.sha256 or None,
                "size": row.size,
                "media_type": row.media_type,
                "status": row.status,
                "created_at": row.created_at,
            }
            for row in attachments
        ],
    }


def messages(
    scope: str | None,
    key: str,
    *,
    path: str | None = None,
    after: str | None = None,
    limit: int = 200,
) -> Listing | None:
    """One transcript's messages in reading order: the main one, or a sub-agent's by path.

    ``after`` is the previous page's next_cursor. It names a place in the
    file, so it survives a reindex.
    """
    found = _find(scope, key)
    if found is None:
        return None
    start = _decoded(after, int, int, int, int) if after is not None else (0, -1, -1, -1)
    wanted = _limited(limit)

    # One path is one file, or two if the session was continued on another
    # machine; those are read one after the other.
    rows: list[Message] = []
    for file in _files(found, path or MAIN_FILE):
        if file.id < start[0] or len(rows) > wanted:
            continue
        place = start[1:] if file.id == start[0] else (-1, -1, -1)
        rest = (
            Message.select(Message, Record.epoch, Record.offset)
            .join(Record)
            .where(
                # The first bound is implied by the second, but an index can use it.
                (Record.file == file)
                & (pw.Tuple(Record.epoch, Record.offset) >= place[:2])
                & (pw.Tuple(Record.epoch, Record.offset, Message.position) > place)
            )
            .order_by(Record.epoch, Record.offset, Message.position)
            .limit(wanted + 1 - len(rows))
        )
        rows.extend(rest)
    return _page(
        rows,
        limit,
        _message_item,
        lambda row: (row.file_id, row.record.epoch, row.record.offset, row.position),
    )


def raw_lines(
    scope: str | None, key: str, path: str = MAIN_FILE, every: bool = False
) -> Iterator[str] | None:
    """A transcript's lines exactly as they were sent, without their newlines.

    Of a file that was rewritten, this is its latest state: the newest epoch,
    and before it only what older ones hold at lower offsets. ``every`` gives
    all epochs instead, oldest first, so what a rewrite dropped is there and
    what it kept is there twice. None if the session has no such file.
    """
    found = _find(scope, key)
    files = _files(found, path) if found is not None else []
    return _raw(files, every) if files else None


def blob(scope: str | None, key: str, sha256: str) -> Attachment | None:
    """A session's claim on a stored blob, or None if it has none."""
    found = _find(scope, key)
    if found is None or not sha256:
        return None

    # The same bytes may also be an uploaded file, which has a better name.
    claims = found.attachments.where(Attachment.sha256 == sha256, Attachment.status == "stored")
    return claims.order_by(Attachment.path.desc()).first()


# --- shapes ----------------------------------------------------------------------------


def _session_item(row: Session) -> dict[str, Any]:
    """A session as listings show it."""
    return {
        "key": row.key,
        "session_id": row.session_id,
        "identity": row.identity.slug,
        "device": {"id": row.device.client_id, "name": row.device.name},
        "cwd": row.cwd,
        "project": row.project,
        "entrypoint": row.entrypoint,
        "plugin_version": row.plugin_version,
        "title": row.title,
        "first_prompt": row.first_prompt,
        "created_at": row.created_at,
        "started_at": row.started_at,
        "last_activity_at": row.last_activity_at,
        "prompt_count": row.prompt_count,
        "message_count": row.message_count,
        **{name: getattr(row, name) for name in _TOKENS},
    }


def _message_item(row: Message) -> dict[str, Any]:
    """A message of a session. Tokens are null except where a response's usage is kept."""
    return {
        "kind": row.kind,
        "text": row.text,
        "blobs": json.loads(row.blobs or "[]"),
        "tool_name": row.tool_name,
        "tool_use_id": row.tool_use_id,
        "model": row.model,
        "timestamp": row.timestamp,
        "inherited": row.inherited,
        "uuid": row.uuid,
        "parent_uuid": row.parent_uuid,
        **{name: getattr(row, name) for name in _TOKENS},
    }


def _prompt_item(row: Message) -> dict[str, Any]:
    """A prompt, and enough of its session to show where it was typed."""
    return {
        "session": row.session.key,
        "identity": row.session.identity.slug,
        "project": row.session.project,
        "cwd": row.session.cwd,
        "title": row.session.title,
        "text": row.text,
        "blobs": json.loads(row.blobs or "[]"),
        "timestamp": row.timestamp,
        "uuid": row.uuid,
    }


# --- queries ---------------------------------------------------------------------------


def _visible(scope: str | None) -> Any:
    """The condition every query starts from. Needs Identity in the query."""
    return pw.SQL("1") if scope is None else Identity.slug == scope


def _sessions() -> Any:
    """Sessions with the identity and device they are shown with."""
    query = Session.select(Session, Identity, Device).join(Identity)
    return query.switch(Session).join(Device)


def _find(scope: str | None, key: str) -> Session | None:
    """The session with this key, if the caller may see it."""
    return _sessions().where(_visible(scope) & (Session.key == key)).first()


def _files(session: Session, path: str) -> list[SessionFile]:
    """The files a session has under a path: one per device that sent it."""
    return list(session.files.where(SessionFile.path == path).order_by(SessionFile.id))


def _raw(files: list[SessionFile], every: bool) -> Iterator[str]:
    """Yield each file's lines; see ``raw_lines``."""
    for file in files:
        # Walk back through the epochs, each ending where the next one starts.
        spans: list[tuple[int, int | None]] = []
        end = None
        epochs = Record.select(Record.epoch, pw.fn.MIN(Record.offset))
        epochs = epochs.where(Record.file == file).group_by(Record.epoch)
        for epoch, first in epochs.order_by(Record.epoch.desc()).tuples():
            if every:
                spans.append((epoch, None))
            elif end is None or first < end:
                spans.append((epoch, end))
                end = first

        # Then forwards, in chunks, so that no query stays open between lines.
        for epoch, end in reversed(spans):
            within = (Record.file == file) & (Record.epoch == epoch)
            if end is not None:
                within &= Record.offset < end
            after = -1
            while chunk := list(
                Record.select()
                .where(within & (Record.offset > after))
                .order_by(Record.offset)
                .limit(_RAW_CHUNK)
            ):
                yield from map(store.raw_line, chunk)
                after = chunk[-1].offset


def _contains(column: Any, text: str) -> Any:
    """``column`` has ``text`` in it, ignoring ASCII case. peewee escapes % and _."""
    if len(text) > _MAX_QUERY:
        raise ValueError(f"q is longer than {_MAX_QUERY} characters")
    return column.contains(text)


def _between(column: Any, since: str | None, until: str | None) -> Any:
    """``since`` <= ``column`` < ``until``, for whichever of them is given."""
    where = pw.SQL("1")
    for name, value in (("since", since), ("until", until)):
        if value is None:
            continue
        moment = normalise_time(value)
        if moment is None:
            raise ValueError(f"{name} is not an ISO 8601 time: {value[:100]!r}")
        where &= column >= moment if name == "since" else column < moment
    return where


# --- pages -----------------------------------------------------------------------------


def _limited(limit: int) -> int:
    """A page size within bounds."""
    return max(1, min(limit, _MAX_LIMIT))


def _page(
    rows: Any,
    limit: int,
    item: Callable[[Any], dict[str, Any]],
    place: Callable[[Any], tuple[Any, ...]],
) -> Listing:
    """One page of a query or list, with a cursor if there is more after it."""
    size = _limited(limit)
    found = rows[: size + 1] if isinstance(rows, list) else list(rows.limit(size + 1))
    more = len(found) > size
    return {
        "items": [item(row) for row in found[:size]],
        "next_cursor": _encoded(place(found[size - 1])) if more else None,
    }


def _encoded(place: Sequence[str | int]) -> str:
    """A place in a listing as an opaque, URL-safe string."""
    return base64.urlsafe_b64encode(json.dumps(place).encode()).decode().rstrip("=")


def _decoded(cursor: str, *types: type) -> tuple[Any, ...]:
    """The place a cursor names. Checked: it has been in a client's hands."""
    try:
        place = json.loads(base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)))
    except (ValueError, RecursionError):
        place = None
    if (
        not isinstance(place, list)
        or [type(value) for value in place] != list(types)
        or any(isinstance(value, int) and abs(value) >= 2**63 for value in place)
    ):
        raise ValueError("this cursor did not come from this listing")
    return tuple(place)
