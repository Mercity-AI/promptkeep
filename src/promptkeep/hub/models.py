"""The hub's tables, as peewee models.

Two layers. ``Record`` and ``Blob`` are the truth: transcript lines and files
exactly as a client sent them. ``Message`` and the counters on ``Session`` are
derived from it by ``derive`` and may be dropped and rebuilt at any time.

Bound to their own proxy, not the library's ``models.db_proxy``, so a process
can use promptkeep and serve a hub without one's configuration moving the other.
"""

from __future__ import annotations

import peewee as pw

# Bound to the real SqliteDatabase by store.open_hub().
hub_proxy = pw.DatabaseProxy()


class HubModel(pw.Model):
    """Base for the hub's tables; binds them to the hub's own database."""

    class Meta:
        """Table binding shared by every hub model."""

        database = hub_proxy


class Identity(HubModel):
    """Whose work a session is. Everything readable is scoped by one of these."""

    slug = pw.TextField(unique=True)
    name = pw.TextField()
    created_at = pw.TextField()


class Device(HubModel):
    """One OS login on one machine, named by a UUID the client minted."""

    client_id = pw.TextField(unique=True)
    name = pw.TextField()
    os_user = pw.TextField(null=True)
    platform = pw.TextField(null=True)
    created_at = pw.TextField()
    last_seen_at = pw.TextField(null=True)


class Token(HubModel):
    """A bearer token, stored as its SHA-256; hint is its last four characters.

    An ingest token has an identity and a device, a read token an identity,
    an admin token neither.
    """

    token_hash = pw.TextField(unique=True)
    hint = pw.TextField()
    scope = pw.TextField()
    identity = pw.ForeignKeyField(Identity, null=True, backref="tokens")
    device = pw.ForeignKeyField(Device, null=True, backref="tokens")
    created_at = pw.TextField()
    last_used_at = pw.TextField(null=True)
    revoked_at = pw.TextField(null=True)


class PairingCode(HubModel):
    """A short-lived, single-use code a client trades for an ingest token."""

    code_hash = pw.TextField(unique=True)
    identity = pw.ForeignKeyField(Identity, backref="codes")
    created_at = pw.TextField()
    expires_at = pw.TextField()
    used_at = pw.TextField(null=True)


class Session(HubModel):
    """One Claude Code session as one identity owns it.

    session_id is Claude's UUID, unique only within an identity: a session
    whose user switched profile half way is two rows. key is the hub's own.
    Everything from title down is derived (see ``derive.refresh_session``).
    """

    key = pw.TextField(unique=True)
    identity = pw.ForeignKeyField(Identity, backref="sessions")
    device = pw.ForeignKeyField(Device, backref="sessions")
    session_id = pw.TextField()
    cwd = pw.TextField(null=True)
    project = pw.TextField(null=True)
    entrypoint = pw.TextField(null=True)
    plugin_version = pw.TextField(null=True)
    created_at = pw.TextField()
    title = pw.TextField(null=True)
    first_prompt = pw.TextField(null=True)
    started_at = pw.TextField(null=True)
    last_activity_at = pw.TextField(null=True)
    prompt_count = pw.IntegerField(default=0)
    message_count = pw.IntegerField(default=0)
    input_tokens = pw.IntegerField(default=0)
    output_tokens = pw.IntegerField(default=0)
    cache_read_tokens = pw.IntegerField(default=0)
    cache_write_tokens = pw.IntegerField(default=0)

    class Meta:
        """One row per identity and Claude session; listed by activity."""

        indexes = (
            (("identity", "session_id"), True),
            (("identity", "last_activity_at"), False),
        )


class SessionMove(HubModel):
    """Where uploads for a session go after an admin moved it.

    The laptop still holds the old identity's token and will keep sending
    with it; without this row its next line would recreate the session there.
    """

    from_identity = pw.ForeignKeyField(Identity, backref="+")
    to_identity = pw.ForeignKeyField(Identity, backref="+")
    session_id = pw.TextField()

    class Meta:
        """At most one destination per identity and session."""

        indexes = ((("from_identity", "session_id"), True),)


class SessionFile(HubModel):
    """One JSONL file of a session on one device: the main transcript or a sub-agent's."""

    session = pw.ForeignKeyField(Session, backref="files", on_delete="CASCADE")
    device = pw.ForeignKeyField(Device, backref="+")
    path = pw.TextField()

    class Meta:
        """A path names one file per session and device."""

        indexes = ((("session", "device", "path"), True),)


class Record(HubModel):
    """One transcript line, verbatim: zlib-compressed UTF-8 with base64 lifted out.

    blobs is a JSON list of the hashes lifted from this line. type and uuid
    are copied out of the JSON when it has them, for lookups.
    """

    file = pw.ForeignKeyField(SessionFile, backref="records", on_delete="CASCADE")
    epoch = pw.IntegerField()
    offset = pw.IntegerField()
    line_hash = pw.TextField()
    raw = pw.BlobField()
    blobs = pw.TextField(null=True)
    type = pw.TextField(null=True)
    uuid = pw.TextField(null=True)
    received_at = pw.TextField()

    class Meta:
        """The idempotency key of an ingested line."""

        indexes = ((("file", "epoch", "offset"), True),)


class Message(HubModel):
    """Something a person would recognise in the conversation. Derived.

    kind is prompt | reply | thinking | tool_use | tool_result | notice.
    position orders the blocks of one record; a file reads in the order
    (record.epoch, record.offset, position). blobs is a JSON list of
    {"sha256", "media_type"}. Usage sits on one message per API response,
    never on each of the several lines a response is split into. inherited
    marks history copied in from the session this one resumed or forked.
    """

    session = pw.ForeignKeyField(Session, backref="messages", on_delete="CASCADE")
    file = pw.ForeignKeyField(SessionFile, backref="messages", on_delete="CASCADE")
    record = pw.ForeignKeyField(Record, backref="messages", on_delete="CASCADE")
    position = pw.IntegerField()
    uuid = pw.TextField(null=True)
    parent_uuid = pw.TextField(null=True)
    kind = pw.TextField()
    text = pw.TextField(null=True)
    tool_name = pw.TextField(null=True)
    tool_use_id = pw.TextField(null=True)
    model = pw.TextField(null=True)
    api_message_id = pw.TextField(null=True)
    blobs = pw.TextField(null=True)
    timestamp = pw.TextField(null=True)
    inherited = pw.BooleanField(default=False)
    input_tokens = pw.IntegerField(null=True)
    output_tokens = pw.IntegerField(null=True)
    cache_read_tokens = pw.IntegerField(null=True)
    cache_write_tokens = pw.IntegerField(null=True)

    class Meta:
        """Reading a session, listing prompts, and finding a response's lines."""

        indexes = (
            (("record", "position"), True),
            (("session", "kind"), False),
            (("kind", "timestamp"), False),
            (("file", "api_message_id"), False),
            # A rewritten file's lines each look for their earlier epoch's copy.
            (("file", "uuid"), False),
        )


class Blob(HubModel):
    """Bytes on disk, named by their SHA-256 and shared by whoever sent them."""

    sha256 = pw.TextField(primary_key=True)
    size = pw.IntegerField()
    media_type = pw.TextField(null=True)
    created_at = pw.TextField()


class Attachment(HubModel):
    """A session's claim on a blob; the only thing that grants reading one.

    path is set for a file the client uploaded and "" for a payload lifted
    out of a line. status is stored | skipped; a skipped one was over the
    size cap and has its size but no blob (sha256 "").
    """

    session = pw.ForeignKeyField(Session, backref="attachments", on_delete="CASCADE")
    path = pw.TextField(default="")
    sha256 = pw.TextField(default="", index=True)
    size = pw.IntegerField()
    media_type = pw.TextField(null=True)
    status = pw.TextField(default="stored")
    created_at = pw.TextField()

    class Meta:
        """Lookups by path and by hash; store keeps one row per path and per lifted blob."""

        indexes = ((("session", "path"), False), (("session", "sha256"), False))


# Creation order: parents before children.
HUB_MODELS = [
    Identity, Device, Token, PairingCode, Session, SessionMove, SessionFile, Record,
    Message, Blob, Attachment,
]  # fmt: skip
