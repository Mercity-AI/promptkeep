"""From stored lines to messages, and from messages to a session's summary.

``Message`` and the lower half of ``Session`` are a function of the ``Record``
rows alone: the same whatever batches the lines came in, whatever order the
batches came in, and whether they were indexed on arrival or by ``reindex``.
That is what makes them safe to drop and rebuild.

``index_records`` runs inside every upload's transaction, so it works from the
new lines and what an index finds next to them, and moves a session's counters
by what changed. ``refresh_session`` computes the same counters from scratch.
It is the definition of them, and the fallback when messages were replaced.

Three rules decide what counts:

* An inherited message belongs to the session it was copied from: shown here,
  counted there.
* A record re-sent under a higher epoch replaces the one with the same uuid.
* One API response is several records repeating the same usage. It is kept on
  the newest of them only.
"""

from __future__ import annotations

import json
import zlib
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import groupby
from typing import Any

import peewee as pw

from .models import Message, Record, Session, SessionFile, hub_proxy
from .transcript import MAIN_FILE, ParsedLine, normalise_time, parse_line

# Lines handled at a time: what bounds memory and the variables in a query.
_CHUNK = 200

# The columns that hold usage, named alike on Message and on Session.
_TOKENS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")

# A session shows the start of its first prompt, not a pasted log file.
_FIRST_PROMPT_LENGTH = 500


@dataclass
class _Change:
    """What indexing some lines did to their session's summary."""

    messages: int = 0
    tokens: Counter[str] = field(default_factory=Counter)
    times: list[str] = field(default_factory=list)
    prompts: bool = False
    titled: bool = False
    replaced: bool = False


def index_records(session: Session, file: SessionFile, records: list[tuple[Record, str]]) -> None:
    """Derive the messages of newly stored lines and bring the session up to date.

    ``records`` are the rows with their text as stored, blob markers in place.
    Call inside the transaction that inserted them.
    """
    change = _Change()
    for start in range(0, len(records), _CHUNK):
        _index(session, file, records[start : start + _CHUNK], change)

    # Adding up is only right while messages are only added.
    if change.replaced:
        refresh_session(session)
    else:
        _advance(session, change)


def refresh_session(session: Session) -> None:
    """Recompute everything derived on a session from its messages."""
    totals = (
        Message.select(
            pw.fn.COUNT(Message.id),
            pw.fn.MIN(Message.timestamp),
            pw.fn.MAX(Message.timestamp),
            *(pw.fn.COALESCE(pw.fn.SUM(getattr(Message, name)), 0) for name in _TOKENS),
        )
        .where((Message.session == session) & ~Message.inherited)
        .tuples()
        .get()
    )
    columns = ("message_count", "started_at", "last_activity_at", *_TOKENS)
    values = dict(zip(columns, totals, strict=True))
    _save(session, {**values, **_prompt_facts(session), "title": _title(session)})


def reindex(session: Session | None = None) -> int:
    """Rebuild one session's messages, or every session's; returns the lines read.

    One transaction per session, so readers see the old messages until the
    new ones are complete and an upload waits for one session at most.
    """
    if session is not None:
        return _rebuild(session)

    # Only the ids are held; a session deleted meanwhile is skipped.
    ids = [row[0] for row in Session.select(Session.id).order_by(Session.id).tuples()]
    found = (Session.get_or_none(Session.id == session_id) for session_id in ids)
    return sum(_rebuild(row) for row in found if row is not None)


def _rebuild(session: Session) -> int:
    """Drop a session's messages and index its lines again, a page at a time."""
    lines = 0
    with hub_proxy.atomic("IMMEDIATE"):
        Message.delete().where(Message.session == session).execute()
        for file in list(session.files.order_by(SessionFile.id)):
            for page in _pages(file):
                _index(session, file, page, _Change())
                lines += len(page)
        refresh_session(session)
    return lines


def _pages(file: SessionFile) -> Iterator[list[tuple[Record, str]]]:
    """A file's records with their text, in order, a chunk at a time."""
    after = (-1, -1)
    while True:
        page = list(
            Record.select()
            .where((Record.file == file) & (pw.Tuple(Record.epoch, Record.offset) > after))
            .order_by(Record.epoch, Record.offset)
            .limit(_CHUNK)
        )
        if not page:
            return
        yield [(record, _stored_text(record)) for record in page]
        after = (page[-1].epoch, page[-1].offset)


def _stored_text(record: Record) -> str:
    """A record's line with its blob markers in place, unlike ``store.raw_line``.

    surrogatepass because store writes it that way: a line may be cut mid-emoji.
    """
    return zlib.decompress(record.raw).decode("utf-8", "surrogatepass")


# --- messages --------------------------------------------------------------------------


def _index(
    session: Session, file: SessionFile, records: Sequence[tuple[Record, str]], change: _Change
) -> None:
    """Write the messages of some lines of one file, noting in ``change`` what that did."""
    ordered = sorted(records, key=lambda item: (item[0].epoch, item[0].offset))
    for epoch, group in groupby(ordered, key=lambda item: item[0].epoch):
        lines = [
            (record, parse_line(text, session.session_id, json.loads(record.blobs or "[]")))
            for record, text in group
        ]
        lines = _supersede(file, epoch, lines, change)

        # A message per block; usage goes in before the rows do.
        rows = {record.id: _rows(session, file, record, line) for record, line in lines}
        _place_usage(file, lines, rows, change)
        for batch in pw.chunked([row for found in rows.values() for row in found], _CHUNK):
            Message.insert_many(batch).execute()

        # Inherited messages are shown, never counted.
        own = [row for found in rows.values() for row in found if not row["inherited"]]
        change.messages += len(own)
        change.times += [row["timestamp"] for row in own]
        change.prompts |= any(row["kind"] == "prompt" for row in own)
        change.titled |= any(line.title is not None for _record, line in lines)
        for row in own:
            change.tokens.update({name: row[name] or 0 for name in _TOKENS})


def _supersede(
    file: SessionFile, epoch: int, lines: list[tuple[Record, ParsedLine]], change: _Change
) -> list[tuple[Record, ParsedLine]]:
    """Make way for ``lines``; returns those that no newer epoch has replaced already."""
    # Messages these very records had before, if they are being indexed again.
    ids = [record.id for record, _line in lines]
    stale = [row[0] for row in Message.select(Message.id).where(Message.record.in_(ids)).tuples()]

    # The same uuid under another epoch. A file that was never rewritten, which
    # is nearly every file, need not even look.
    # Two queries: SQLite answers a lone MIN or MAX from the index's edge.
    of_file = Record.file == file
    oldest = Record.select(pw.fn.MIN(Record.epoch)).where(of_file).scalar()
    newest = Record.select(pw.fn.MAX(Record.epoch)).where(of_file).scalar()
    replaced = set()
    if oldest != newest:
        uuids = [line.uuid for _record, line in lines if line.uuid is not None]
        twins = Message.select(Message.id, Message.uuid, Record.epoch).join(Record)
        twins = twins.where((Message.file == file) & Message.uuid.in_(uuids))
        for message_id, uuid, other in twins.tuples():
            if other < epoch:
                stale.append(message_id)
            elif other > epoch:
                replaced.add(uuid)

    if stale:
        change.replaced = True
        for batch in pw.chunked(stale, _CHUNK):
            Message.delete().where(Message.id.in_(batch)).execute()
    return [(record, line) for record, line in lines if line.uuid not in replaced]


def _rows(
    session: Session, file: SessionFile, record: Record, line: ParsedLine
) -> list[dict[str, Any]]:
    """One line's messages as rows, without usage."""
    # The user in a sub-agent's transcript is the agent that started it.
    is_main = file.path == MAIN_FILE
    return [
        {
            "session": session.id,
            "file": file.id,
            "record": record.id,
            "position": position,
            "uuid": line.uuid,
            "parent_uuid": line.parent_uuid,
            "kind": "notice" if message.kind == "prompt" and not is_main else message.kind,
            "text": message.text,
            "tool_name": message.tool_name,
            "tool_use_id": message.tool_use_id,
            "model": line.model,
            "api_message_id": line.api_message_id,
            "blobs": json.dumps(message.blobs) if message.blobs else None,
            # Never null, so listings can order by it: failing a time of its
            # own, a line happened about when it arrived.
            "timestamp": line.timestamp or normalise_time(record.received_at) or record.received_at,
            "inherited": line.inherited,
            **dict.fromkeys(_TOKENS),
        }
        for position, message in enumerate(line.messages)
    ]


def _place_usage(
    file: SessionFile,
    lines: list[tuple[Record, ParsedLine]],
    rows: dict[int, list[dict[str, Any]]],
    change: _Change,
) -> None:
    """Put each response's usage on the first message of its newest record.

    The pieces of a response may arrive in different uploads, so an earlier one
    may already hold usage; it gives it up here, and in ``change``.
    """
    # The newest of these lines for each response; they are in file order. A
    # response without an id can't be matched to anything and stands alone.
    newest: dict[str, tuple[Record, ParsedLine]] = {}
    for record, line in lines:
        if line.usage is not None:
            newest[line.api_message_id or f"record {record.id}"] = (record, line)

    # The message holding it so far, if there is one, unless that is newer still.
    usage = [getattr(Message, name) for name in _TOKENS]
    columns = [Message.id, Message.api_message_id, Message.inherited, *usage]
    holders = Message.select(*columns, Record.epoch, Record.offset).join(Record)
    holders = holders.where(
        (Message.file == file)
        & Message.api_message_id.in_(list(newest))
        & Message.input_tokens.is_null(False)
    )
    for holder in holders:
        record, _line = newest[holder.api_message_id]
        if (holder.record.epoch, holder.record.offset) > (record.epoch, record.offset):
            del newest[holder.api_message_id]
            continue
        Message.update(dict.fromkeys(_TOKENS)).where(Message.id == holder.id).execute()
        if not holder.inherited:
            change.tokens.subtract({name: getattr(holder, name) for name in _TOKENS})

    for record, line in newest.values():
        rows[record.id][0].update({name: getattr(line.usage, name) for name in _TOKENS})


# --- the session's summary -------------------------------------------------------------


def _advance(session: Session, change: _Change) -> None:
    """Move a session's summary by what was added to it."""
    # Read again rather than trusted: the caller's row may be older than the last upload.
    current = Session.get_by_id(session.id)
    values: dict[str, Any] = {
        name: getattr(current, name) + change.tokens[name] for name in _TOKENS
    }
    values["message_count"] = current.message_count + change.messages
    values["started_at"] = min([*change.times, *filter(None, [current.started_at])], default=None)
    values["last_activity_at"] = max(
        [*change.times, *filter(None, [current.last_activity_at])], default=None
    )

    # These are looked up, which is cheap and only needed when there is news.
    if change.prompts:
        values.update(_prompt_facts(session))
    if change.titled:
        values["title"] = _title(session)
    _save(session, values)


def _prompt_facts(session: Session) -> dict[str, Any]:
    """How many prompts a session has, and how its first one starts."""
    prompts = (Message.session == session) & (Message.kind == "prompt") & ~Message.inherited
    first = (
        Message.select(pw.fn.SUBSTR(Message.text, 1, _FIRST_PROMPT_LENGTH))
        .join(Record)
        .where(prompts & Message.text.is_null(False))
        .order_by(Message.timestamp, Message.file, Record.epoch, Record.offset, Message.position)
        .limit(1)
        .scalar()
    )
    return {
        "prompt_count": Message.select().where(prompts).count(),
        "first_prompt": first,
    }


def _title(session: Session) -> str | None:
    """The latest name the user gave the session, else the latest one Claude did.

    Read from the lines because no message holds it. Walking a file backwards
    finds a repeated title at once; looking for one that isn't there reads
    every record's type, so this runs only when a title arrives.
    """
    files = session.files.where(SessionFile.path == MAIN_FILE).order_by(SessionFile.id.desc())
    for kind in ("custom-title", "ai-title"):
        for file in files:
            titles = Record.select().where((Record.file == file) & (Record.type == kind))
            for record in titles.order_by(Record.epoch.desc(), Record.offset.desc()).iterator():
                title = parse_line(_stored_text(record), session.session_id).title
                if title is not None:
                    return title
    return None


def _save(session: Session, values: dict[str, Any]) -> None:
    """Write derived columns, to the database and to the caller's instance."""
    Session.update(values).where(Session.id == session.id).execute()
    for name, value in values.items():
        setattr(session, name, value)
