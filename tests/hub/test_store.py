"""The hub's write side against a real SQLite file: nothing lost, nothing crossed over."""

import base64
import hashlib
import io
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import peewee as pw
import pytest

from promptkeep.hub import derive, store
from promptkeep.hub.models import (
    Attachment,
    Blob,
    Device,
    PairingCode,
    Record,
    Session,
    SessionFile,
    SessionMove,
    Token,
    hub_proxy,
)

SESSION = "11111111-2222-4333-8444-555555555555"
LAPTOP = "aaaaaaaa-0000-4000-8000-000000000001"
DESKTOP = "aaaaaaaa-0000-4000-8000-000000000002"
PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 8


@pytest.fixture
def hub(tmp_path):
    """An open hub with two identities."""
    store.open_hub(tmp_path / "hub")
    store.add_identity("ann", "Ann")
    store.add_identity("ben")
    yield tmp_path / "hub"
    store.close_hub()


def enroll(slug, device_id=LAPTOP):
    """Pair a device with an identity and return what its token proves."""
    result = store.pair(store.new_pairing_code(slug), {"id": device_id, "name": "MacBook"})
    return store.authenticate(result.token)


def batch(*texts, start=0, epoch=0, path="main.jsonl", session=SESSION, **labels):
    """An ingest payload whose lines sit one after another from ``start``."""
    lines = []
    for text in texts:
        lines.append({"offset": start, "text": text})
        start += len(text.encode("utf-8", "surrogatepass")) + 1
    return {
        "session": {"id": session, **labels},
        "file": {"path": path, "epoch": epoch},
        "lines": lines,
    }


def stored(slug, session=SESSION):
    """Every line an identity holds of a session, reconstructed, in reading order."""
    records = (
        Record.select()
        .join(SessionFile)
        .join(Session)
        .where((Session.session_id == session) & (Session.identity == store._identity(slug)))
        .order_by(SessionFile.id, Record.epoch, Record.offset)
    )
    return [store.raw_line(record) for record in records]


def session_of(slug, session=SESSION):
    """An identity's row for a Claude session, or None."""
    return Session.get_or_none(identity=store._identity(slug), session_id=session)


def blob_files(root):
    """The hashes of every blob on disk."""
    return {path.name for path in (root / "blobs").glob("*/*")}


def assert_blobs_whole(root):
    """Every Blob row has its file with the right bytes, and nothing is left in tmp/."""
    for row in Blob.select():
        assert hashlib.sha256(store.blob_path(row.sha256).read_bytes()).hexdigest() == row.sha256
    assert list((root / "tmp").iterdir()) == []


def b64(data):
    """Standard base64, as a transcript carries it."""
    return base64.b64encode(data).decode("ascii")


def image_line(data, media_type="image/png"):
    """A tool result as Claude Code writes it: the image in the message and again beside it."""
    source = {"type": "base64", "media_type": media_type, "data": b64(data)}
    result = {"type": "tool_result", "content": [{"type": "image", "source": source}]}
    return json.dumps(
        {
            "type": "user",
            "uuid": "u-1",
            "message": {"role": "user", "content": [result]},
            "toolUseResult": {"type": "image", "file": {"base64": b64(data), "type": media_type}},
        }
    )


class TestOpening:
    """The data directory and its database."""

    def test_the_directory_is_private_and_commits_are_durable(self, hub):
        """0700 throughout, WAL, synchronous=FULL, and a versioned schema."""
        assert {(hub / name).stat().st_mode & 0o777 for name in ("", "blobs", "tmp")} == {0o700}
        assert hub_proxy.journal_mode == "wal"
        assert hub_proxy.synchronous == 2
        assert hub_proxy.foreign_keys == 1
        assert hub_proxy.user_version == store.SCHEMA_VERSION

    def test_reopening_keeps_everything(self, hub):
        """What was stored is there after a restart."""
        store.ingest(enroll("ann"), batch("one", "two"))
        store.open_hub(hub)
        assert stored("ann") == ["one", "two"]

    def test_a_newer_schema_is_refused(self, hub):
        """An older promptkeep must not write to a file it doesn't understand."""
        hub_proxy.pragma("user_version", 99)
        with pytest.raises(store.HubError, match="newer"):
            store.open_hub(hub)

    def test_only_abandoned_uploads_are_swept(self, hub):
        """A CLI command opening the hub leaves the server's uploads in progress alone."""
        abandoned, active = hub / "tmp" / "old", hub / "tmp" / "new"
        abandoned.write_bytes(b"x")
        active.write_bytes(b"x")
        os.utime(abandoned, (time.time() - 90_000,) * 2)
        store.open_hub(hub)
        assert (abandoned.exists(), active.exists()) == (False, True)

    def test_a_blob_path_is_only_ever_a_hash(self, hub):
        """Nothing but 64 hex digits becomes a filesystem path."""
        for name in ("../../etc/passwd", "ab" * 31, "AB" * 32, ""):
            with pytest.raises(store.HubError):
                store.blob_path(name)


class TestTokens:
    """Who may do what, and how little of it is kept."""

    @pytest.mark.parametrize("slug", ["", "Ann", "-ann", "_a", "a b", "a" * 64, "é", None])
    def test_a_malformed_slug_is_refused(self, hub, slug):
        """Slugs end up in URLs and folder rules."""
        with pytest.raises(store.HubError):
            store.add_identity(slug)

    def test_a_taken_slug_is_refused(self, hub):
        """Two identities can't share a name."""
        with pytest.raises(store.HubError) as error:
            store.add_identity("ann")
        assert error.value.status == 409

    def test_a_scope_must_be_tied_to_the_right_things(self, hub):
        """An ingest token without a device, or an admin token with an identity, is a mistake."""
        for arguments in (("ingest", "ann"), ("read",), ("admin", "ann"), ("root",)):
            with pytest.raises(store.HubError):
                store.mint_token(*arguments)

    def test_only_the_hash_is_stored(self, hub):
        """Whoever copies the database gets no working token out of it."""
        token = store.mint_token("read", "ann")
        assert len(token) == 47
        assert Token.get().hint == token[-4:]
        hub_proxy.execute_sql("PRAGMA wal_checkpoint(TRUNCATE)")
        assert token.encode() not in (hub / "hub.db").read_bytes()

    def test_authenticate(self, hub):
        """A live token proves its identity; anything else proves nothing."""
        principal = store.authenticate(store.mint_token("read", "ann"))
        assert (principal.scope, principal.identity.slug, principal.device) == ("read", "ann", None)
        assert store.authenticate("pkh_nope") is None
        assert store.authenticate("\ud800") is None
        assert store.authenticate("") is None

    def test_a_revoked_token_stops_working(self, hub):
        """Revoking works once, and only on a token that exists."""
        token = store.mint_token("admin")
        assert store.revoke_token(Token.get().id) is True
        assert store.authenticate(token) is None
        assert store.revoke_token(Token.get().id) is False
        assert store.revoke_token(999) is False

    def test_last_seen_is_written_at_most_once_a_minute(self, hub):
        """A busy client must not turn every request into a write."""
        result = store.pair(store.new_pairing_code("ann"), {"id": LAPTOP, "name": "MacBook"})
        store.authenticate(result.token)
        first = Token.get().last_used_at
        assert first is not None and Device.get().last_seen_at == first
        store.authenticate(result.token)
        assert Token.get().last_used_at == first

        # Two minutes later it moves on.
        Token.update(last_used_at="2020-01-01T00:00:00.000000+00:00").execute()
        store.authenticate(result.token)
        assert Token.get().last_used_at > first


class TestPairing:
    """Codes: short, single-use, and mute about why they failed."""

    def test_a_code_is_typed_however_people_type(self, hub):
        """Case and dashes don't matter, and no character is ambiguous."""
        code = store.new_pairing_code("ann")
        assert len(code) == 9 and code[4] == "-" and not set(code) & set("01OIL")
        result = store.pair(f" {code.replace('-', '').lower()} ", {"id": LAPTOP, "name": "M"})
        assert (result.identity.slug, result.device.name) == ("ann", "M")

    def test_every_failure_looks_the_same(self, hub):
        """Unknown, used, expired and nonsensical codes can't be told apart."""
        used, expired = store.new_pairing_code("ann"), store.new_pairing_code("ann", minutes=0)
        store.pair(used, {"id": LAPTOP})
        failures = set()
        for code in ("ABCD-EFGH", used, expired, "", "\ud800", None, 5):
            with pytest.raises(store.HubError) as error:
                store.pair(code, {"id": LAPTOP})
            failures.add((error.value.slug, error.value.detail, error.value.status))
        assert len(failures) == 1 and failures.pop()[::2] == ("invalid_code", 403)

    def test_a_malformed_device_does_not_burn_the_code(self, hub):
        """The request is checked before the code is."""
        code = store.new_pairing_code("ann")
        for device in (None, [], {}, {"id": 5}, {"id": "laptop"}, {"id": LAPTOP + "\n"}):
            with pytest.raises(store.HubError) as error:
                store.pair(code, device)
            assert error.value.slug == "bad_request"
        assert PairingCode.get().used_at is None
        assert store.pair(code, {"id": LAPTOP, "name": 5, "os_user": "\ud800"}).device.name

    def test_two_requests_cannot_share_a_code(self, hub):
        """Of many concurrent attempts exactly one gets a token."""
        code = store.new_pairing_code("ann")
        gate = threading.Barrier(8)

        def attempt(_):
            """Pair once everyone is ready."""
            with store.connection():
                gate.wait()
                try:
                    return store.pair(code, {"id": LAPTOP, "name": "M"}).token
                except store.HubError:
                    return None

        with ThreadPoolExecutor(8) as pool:
            tokens = [token for token in pool.map(attempt, range(8)) if token]
        assert len(tokens) == 1 and Token.select().count() == 1

    def test_pairing_again_revokes_only_that_pairs_token(self, hub):
        """The same machine for the same person; other machines and people keep theirs."""

        def fresh_token(slug, device):
            """Pair and return the raw token."""
            return store.pair(store.new_pairing_code(slug), {"id": device, "name": "M"}).token

        first, ben = fresh_token("ann", LAPTOP), fresh_token("ben", LAPTOP)
        desktop, second = fresh_token("ann", DESKTOP), fresh_token("ann", LAPTOP)
        assert store.authenticate(first) is None
        assert all(store.authenticate(token) for token in (ben, desktop, second))
        assert Device.select().count() == 2


class TestIngest:
    """Lines in, the same lines out."""

    def test_sending_again_changes_nothing(self, hub):
        """A client that never saw the 200 retries, and the retry succeeds."""
        ann = enroll("ann")
        assert store.ingest(ann, batch("one", "two")) == store.IngestResult(2, 0)
        assert store.ingest(ann, batch("one", "two", "three")) == store.IngestResult(1, 2)
        assert stored("ann") == ["one", "two", "three"]

    def test_a_conflict_stores_none_of_the_batch(self, hub):
        """Other bytes at a known offset mean the file was rewritten; a new epoch takes them."""
        ann = enroll("ann")
        store.ingest(ann, batch("one", "two"))
        rewritten = batch("ONE", "two", "three")
        rewritten["lines"].reverse()
        with pytest.raises(store.OffsetConflict) as error:
            store.ingest(ann, rewritten)
        assert (error.value.slug, error.value.status) == ("offset_conflict", 409)
        assert stored("ann") == ["one", "two"]

        # What the client does next.
        store.ingest(ann, batch("ONE", "two", "three", epoch=1))
        assert stored("ann") == ["one", "two", "ONE", "two", "three"]

    def test_an_offset_repeated_within_a_batch(self, hub):
        """The rules are the same as between batches."""
        ann = enroll("ann")
        payload = batch("one")
        payload["lines"] *= 2
        assert store.ingest(ann, payload) == store.IngestResult(1, 1)
        payload = batch("two", start=50)
        payload["lines"].append({"offset": 50, "text": "other"})
        with pytest.raises(store.OffsetConflict):
            store.ingest(ann, payload)

    def test_any_line_is_accepted(self, hub):
        """The transcript format is not ours, and neither is what a disk does to a file."""
        lines = [
            "",
            "not json",
            '{"type":"user"',
            "5" * 5000,
            '"' + "x" * 2000 + '"',
            "nul \0 and \x1b",
            "lone \ud800 and \udcff",
            '{"type":"\\ud800","uuid":"a\\u0000b","message":{"content":"\\udfff"}}',
            '{"type":5,"uuid":["x"]}',
            "[" * 100_000,
            '{"a":' * 3000 + "1" + "}" * 3000,
            "émoji 🎈 \u2028 line\rreturn",
            json.dumps({"data": "A" * 1100, "base64": None, "type": {}}),
        ]
        result = store.ingest(enroll("ann"), batch(*lines))
        assert result.stored == len(lines)
        assert stored("ann") == lines

    @pytest.mark.parametrize(
        "change",
        [
            {"session": None},
            {"session": {"id": 5}},
            {"session": {"id": "../../x"}},
            {"file": []},
            {"file": {"path": "main.jsonl"}},
            {"file": {"path": "main.jsonl", "epoch": -1}},
            {"file": {"path": "main.jsonl", "epoch": True}},
            {"file": {"path": "../main.jsonl", "epoch": 0}},
            {"lines": {}},
            {"lines": ["one"]},
            {"lines": [{"offset": 0}]},
            {"lines": [{"offset": 0, "text": 5}]},
            {"lines": [{"text": "x"}]},
            *(
                {"lines": [{"offset": offset, "text": "x"}]}
                for offset in (-1, 1.0, "0", None, True, 2**63, float("nan"))
            ),
        ],
    )
    def test_a_malformed_batch_is_a_400(self, hub, change):
        """Refused whole, before anything is written."""
        with pytest.raises(store.HubError) as error:
            store.ingest(enroll("ann"), {**batch("x"), **change})
        assert error.value.status == 400
        assert Session.select().count() == 0

    def test_a_payload_that_is_not_an_object(self, hub):
        """JSON has other top-level values."""
        for payload in (None, [], "x", 5):
            with pytest.raises(store.HubError):
                store.ingest(enroll("ann"), payload)

    def test_labels_never_cost_a_line(self, hub):
        """cwd and the rest are descriptive; odd ones are dropped or cleaned."""
        ann = enroll("ann")
        store.ingest(ann, batch("one", cwd=["x"], project="a\0b\ud800", entrypoint=None))
        row = session_of("ann")
        assert (row.cwd, row.project, row.entrypoint) == (None, "ab?", None)

        # A later upload fills gaps and doesn't rewrite what is known.
        store.ingest(ann, batch("two", start=4, cwd="/work", project="other"))
        row = session_of("ann")
        assert (row.cwd, row.project) == ("/work", "ab?")

    def test_identities_do_not_meet(self, hub):
        """One laptop, one session id, two tokens: two sessions."""
        store.ingest(enroll("ann"), batch("mine"))
        store.ingest(enroll("ben"), batch("his"))
        assert (stored("ann"), stored("ben")) == (["mine"], ["his"])

    def test_two_devices_do_not_collide(self, hub):
        """Offsets belong to a file on a device."""
        store.ingest(enroll("ann"), batch("laptop"))
        store.ingest(enroll("ann", DESKTOP), batch("desktop"))
        assert stored("ann") == ["laptop", "desktop"]

    def test_a_token_that_may_not_write_cannot(self, hub):
        """The store checks too; HTTP isn't the only caller."""
        for scope in (("read", "ann"), ("admin",)):
            with pytest.raises(store.HubError) as error:
                store.ingest(store.authenticate(store.mint_token(*scope)), batch("x"))
            assert error.value.status == 403

    def test_a_derivation_bug_leaves_the_lines(self, hub, monkeypatch, caplog):
        """Raw lines commit; what the broken step half did is undone."""

        def broken(session, file, records):
            """Write something, then fail."""
            Session.update(title="half done").execute()
            raise RuntimeError("bug")

        monkeypatch.setattr(derive, "index_records", broken)
        assert store.ingest(enroll("ann"), batch("one")).stored == 1
        assert stored("ann") == ["one"]
        assert session_of("ann").title is None
        assert "reindex" in caplog.text

    def test_a_lost_transaction_is_not_a_success(self, hub, monkeypatch):
        """When SQLite rolled everything back, saying 200 would lose the lines."""
        monkeypatch.setattr(derive, "index_records", lambda *_: hub_proxy.execute_sql("ROLLBACK"))
        ann = enroll("ann")
        with pytest.raises(pw.OperationalError):
            store.ingest(ann, batch("one"))
        monkeypatch.undo()
        assert stored("ann") == []
        assert store.ingest(ann, batch("one")).stored == 1

    def test_derive_sees_new_lines_with_their_markers(self, hub, monkeypatch):
        """Only what is new, in file order, as stored."""
        seen = []
        monkeypatch.setattr(derive, "index_records", lambda s, f, records: seen.append(records))
        ann = enroll("ann")
        store.ingest(ann, batch("one"))
        payload = batch("one", "two", image_line(PNG))
        payload["lines"].reverse()
        store.ingest(ann, payload)
        store.ingest(ann, payload)
        assert len(seen) == 2
        [(second, text), (third, marked)] = seen[1]
        assert (second.offset, text) == (4, "two")
        assert marked.count(f"$pkblob:{hashlib.sha256(PNG).hexdigest()}$") == 2
        assert (third.type, third.uuid) == ("user", "u-1")

    def test_concurrent_uploads(self, hub):
        """Overlapping batches from many threads store every line once."""
        ann = enroll("ann")
        image = image_line(PNG)
        lines = [image if number % 10 == 0 else f"line {number:04}" for number in range(120)]
        offsets = [number * 10_000 for number in range(120)]

        def upload(start):
            """Send twenty lines, of which ten are also in the next batch."""
            payload = batch("x")
            payload["lines"] = [
                {"offset": offsets[n], "text": lines[n]} for n in range(start, min(start + 20, 120))
            ]
            with store.connection():
                return store.ingest(ann, payload)

        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(upload, list(range(0, 120, 10)) * 2))
        assert sum(result.stored for result in results) == 120
        assert stored("ann") == lines
        assert Attachment.select().count() == Blob.select().count() == 1
        assert_blobs_whole(hub)


class TestLifting:
    """Base64 leaves the line and comes back exactly as it was."""

    def lift(self, hub, line):
        """Store a line, check it survives, and return its record."""
        store.ingest(enroll("ann"), batch(line))
        assert stored("ann") == [line]
        assert_blobs_whole(hub)
        return Record.get()

    def test_an_image_is_stored_once(self, hub):
        """Both copies in the line become one file that the session may read."""
        record = self.lift(hub, image_line(PNG))
        sha = hashlib.sha256(PNG).hexdigest()
        assert json.loads(record.blobs) == [sha]
        assert store.blob_path(sha).read_bytes() == PNG
        row = Attachment.get()
        assert (row.sha256, row.path, row.size) == (sha, "", len(PNG))
        assert (row.media_type, Blob.get().media_type) == ("image/png", "image/png")

    @pytest.mark.parametrize(
        ("node", "expected"),
        [
            ({"media_type": "image/webp"}, "image/webp"),
            ({"mediaType": "Application/PDF; x=1"}, "application/pdf"),
            ({"type": "image/gif"}, "image/gif"),
            ({"type": "base64"}, "image/png"),
            ({"media_type": "image/png\r\nX-Evil: 1"}, "image/png"),
            ({"media_type": 5, "type": None}, "image/png"),
        ],
    )
    def test_the_media_type_comes_from_the_neighbours(self, hub, node, expected):
        """Declared beside the payload if it is declared at all, else from its first bytes."""
        self.lift(hub, json.dumps({"deep": [{"x": {**node, "data": b64(PNG)}}]}))
        assert Attachment.get().media_type == expected

    @pytest.mark.parametrize(
        "line",
        [
            json.dumps({"data": b64(b"x" * 300)}),
            json.dumps({"text": b64(PNG)}),
            json.dumps({"data": b64(PNG)}).replace("A", "\\u0041", 1),
            json.dumps({"data": b64(bytes([255]) * 1200)}).replace("/", "\\/"),
            json.dumps({"data": b64(PNG).rstrip("=")}),
            json.dumps({"data": b64(PNG)[:-2] + "\n=="}),
            json.dumps({"data": "A" * 1025}),
            json.dumps({"data": "AAAA" * 300 + "AB=="}),
            json.dumps({"data": b64(PNG)})[:-1],
        ],
        ids=[
            "short", "other key", "escaped", "escaped slash", "padding", "newline",
            "length", "stray bits", "not json",
        ],
    )  # fmt: skip
    def test_what_would_not_come_back_identical_stays(self, hub, line):
        """Anything but canonical base64, spelled literally under the right key, is left in."""
        assert self.lift(hub, line).blobs is None

    def test_text_that_looks_like_a_marker(self, hub):
        """Somebody may well paste one, even the marker of the very image beside it."""
        ours, other = hashlib.sha256(PNG).hexdigest(), "ab" * 32
        line = json.dumps({"text": f"see $pkblob:{other}$ $pkblob:{other}$", "data": b64(PNG)})
        assert json.loads(self.lift(hub, line).blobs) == [ours]

    def test_the_marker_of_the_payload_itself(self, hub):
        """Then lifting would be ambiguous, so that payload stays and others still go."""
        ours, second = hashlib.sha256(PNG).hexdigest(), b"GIF89a" + PNG
        line = json.dumps(
            {"text": f"$pkblob:{ours}$", "a": {"data": b64(PNG)}, "b": {"data": b64(second)}}
        )
        blobs = json.loads(self.lift(hub, line).blobs)
        assert blobs == [hashlib.sha256(second).hexdigest()]

    def test_a_payload_quoted_inside_other_text(self, hub):
        """JSON within JSON: only whole quoted strings are touched, and they come back."""
        inner = json.dumps({"data": b64(PNG)})
        self.lift(hub, json.dumps({"text": inner, "tail": f'"{b64(PNG)}', "data": b64(PNG)}))

    def test_many_payloads_in_one_line(self, hub):
        """Linear in the size of the line, not in lines times payloads."""
        payloads = [os.urandom(900) for _ in range(2000)]
        line = json.dumps([{"data": b64(data)} for data in payloads])
        started = time.monotonic()
        stage = store._Stage()
        with stage:
            text, blobs = store._lift(line, json.loads(line), stage)
        assert len(blobs) == 2000 and len(text) < len(line)
        assert time.monotonic() - started < 10


class TestFiles:
    """Whole files: verified, referenced by path, and never half visible."""

    def put(self, principal, data, path="attachments/a.bin", **options):
        """Upload bytes under a path."""
        sha = options.pop("sha256", hashlib.sha256(data).hexdigest())
        return store.put_file(principal, {"id": SESSION}, path, io.BytesIO(data), sha, **options)

    def test_a_file_is_stored_and_claimed(self, hub):
        """The row, the blob and the bytes agree."""
        row = self.put(enroll("ann"), PNG, media_type="text/plain; charset=utf-8")
        assert (row.path, row.size, row.media_type) == (
            "attachments/a.bin", len(PNG), "text/plain",
        )  # fmt: skip
        assert store.blob_path(row.sha256).read_bytes() == PNG
        assert_blobs_whole(hub)

    def test_a_wrong_hash_stores_nothing(self, hub):
        """Damaged in transit is not stored under any name."""
        for sha in ("0" * 64, "", None):
            with pytest.raises(store.HubError) as error:
                self.put(enroll("ann"), PNG, sha256=sha)
            assert (error.value.slug, error.value.status) == ("hash_mismatch", 400)
        assert blob_files(hub) == set()
        assert Session.select().count() == 0
        assert_blobs_whole(hub)

    def test_putting_again_replaces_and_frees(self, hub):
        """The path names the new bytes; the old ones go unless someone else holds them."""
        ann, ben = enroll("ann"), enroll("ben")
        self.put(ann, b"one")
        self.put(ann, b"one")
        self.put(ben, b"one", path="k")
        self.put(ann, b"two")
        self.put(ann, b"three")
        assert [row.size for row in session_of("ann").attachments] == [5]
        assert blob_files(hub) == {hashlib.sha256(d).hexdigest() for d in (b"one", b"three")}

    def test_a_skipped_file_leaves_its_size(self, hub):
        """The gap is explained, and a later upload fills it."""
        ann = enroll("ann")
        row = store.skip_file(ann, {"id": SESSION}, "big.mov", 90_000_000)
        assert (row.status, row.size, row.sha256) == ("skipped", 90_000_000, "")
        self.put(ann, b"smaller", path="big.mov")
        assert [row.status for row in session_of("ann").attachments] == ["stored"]

    @pytest.mark.parametrize(
        "path",
        [
            "", "/etc/passwd", "a//b", "a/", ".", "a/../b", "./a", "a\\b", "a\nb", "a\0b",
            "a\x7f", "\ud800", "x" * 513, None, 5,
        ],
    )  # fmt: skip
    def test_bad_paths(self, hub, path):
        """One rule for lines and for files."""
        ann = enroll("ann")
        for attempt in (
            lambda: self.put(ann, b"x", path=path),
            lambda: store.skip_file(ann, {"id": SESSION}, path, 1),
            lambda: store.ingest(ann, batch("x", path=path)),
        ):
            with pytest.raises(store.HubError) as error:
                attempt()
            assert (error.value.slug, error.value.status) == ("bad_path", 400)

    def test_unusual_paths_are_fine(self, hub):
        """Names people give files are not our business."""
        for path in ("a/b/c.jsonl", "…/ünï 🎈.txt", "a:b?c*", "x" * 512, "..."):
            assert self.put(enroll("ann"), b"x", path=path).path == path

    def test_a_failure_before_commit_leaves_no_row(self, hub, monkeypatch):
        """The file may be orphaned; a row without its file may not exist."""
        monkeypatch.setattr(store, "_replace_path", lambda *_, **__: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            self.put(enroll("ann"), PNG)
        assert Blob.select().count() == 0
        assert_blobs_whole(hub)

    def test_the_file_is_in_place_before_its_row(self, hub, monkeypatch):
        """A rename that fails must fail the upload, not leave a promise."""

        def refuse(source, target):
            """A disk with no room for another name."""
            raise OSError("no space")

        monkeypatch.setattr(store.os, "replace", refuse)
        with pytest.raises(OSError):
            self.put(enroll("ann"), PNG)
        assert Blob.select().count() == Attachment.select().count() == 0
        assert_blobs_whole(hub)


class TestMoves:
    """An admin reassigning work, while the laptop keeps sending."""

    def move(self, source, target):
        """Move the session between identities; returns the surviving row."""
        return store.move_session(session_of(source).key, target)

    def test_later_uploads_follow(self, hub):
        """The old token still writes, now into the new owner's session."""
        ann = enroll("ann")
        store.ingest(ann, batch("one", image_line(PNG)))
        key = session_of("ann").key
        assert self.move("ann", "ben").key == key
        store.ingest(ann, batch("more", start=100_000))
        store.put_file(
            ann, {"id": SESSION}, "f", io.BytesIO(b"x"), hashlib.sha256(b"x").hexdigest()
        )
        assert session_of("ann") is None
        assert stored("ben") == ["one", image_line(PNG), "more"]
        assert Session.select().count() == 1

    def test_moving_back_leaves_no_loop(self, hub):
        """After there and back, both tokens write to where the session is."""
        ann, ben = enroll("ann"), enroll("ben")
        store.ingest(ann, batch("one"))
        self.move("ann", "ben")
        self.move("ben", "ann")
        store.ingest(ann, batch("two", start=10))
        store.ingest(ben, batch("three", start=20))
        assert stored("ann") == ["one", "two", "three"]
        assert session_of("ben") is None
        assert [(m.from_identity.slug, m.to_identity.slug) for m in SessionMove.select()] == [
            ("ben", "ann")
        ]

    def test_moving_on_keeps_one_hop(self, hub):
        """From ann to ben to third: ann's uploads go straight to third."""
        store.add_identity("third")
        ann = enroll("ann")
        store.ingest(ann, batch("one"))
        self.move("ann", "ben")
        self.move("ben", "third")
        store.ingest(ann, batch("two", start=10))
        store.ingest(enroll("ben"), batch("three", start=20))
        assert stored("third") == ["one", "two", "three"]
        assert Session.select().count() == 1

    def test_merging_two_halves(self, hub):
        """A profile switch half way: disjoint stretches of one file become one file."""
        ann, ben = enroll("ann"), enroll("ben")
        store.ingest(ann, batch("one", "two", image_line(PNG)))
        store.ingest(ben, batch("three", start=90_000))
        store.ingest(ben, batch("agent", path="subagents/agent-1.jsonl"))
        target = session_of("ann").key
        assert self.move("ben", "ann").key == target
        assert stored("ann") == ["one", "two", image_line(PNG), "three", "agent"]
        assert SessionFile.select().count() == 2
        assert session_of("ben") is None

        # A late retry of either half is still a duplicate.
        assert store.ingest(ben, batch("three", start=90_000)).duplicates == 1
        assert store.ingest(ann, batch("one")).duplicates == 1

    def test_merging_a_collision_keeps_both(self, hub):
        """Different bytes at one offset: the incoming epoch is renumbered, nothing is dropped."""
        ann, ben = enroll("ann"), enroll("ben")
        store.ingest(ann, batch("same", "mine"))
        store.ingest(ann, batch("later", epoch=1))
        store.ingest(ben, batch("same", "his!", "rest"))
        self.move("ben", "ann")
        assert stored("ann") == ["same", "mine", "later", "same", "his!", "rest"]

    def test_merging_identical_lines_keeps_one(self, hub):
        """The same bytes at the same place are the same line."""
        store.ingest(enroll("ann"), batch("one", "two"))
        store.ingest(enroll("ben"), batch("one", "two", "three"))
        self.move("ben", "ann")
        assert stored("ann") == ["one", "two", "three"]

    def test_merging_attachments(self, hub):
        """Identical ones collapse, different ones under a path both stay, and bytes survive."""
        ann, ben = enroll("ann"), enroll("ben")
        for principal, data in ((ann, b"same"), (ben, b"same")):
            store.put_file(
                principal, {"id": SESSION}, "s", io.BytesIO(data), hashlib.sha256(data).hexdigest()
            )
        for principal, data in ((ann, b"one"), (ben, b"two")):
            store.put_file(
                principal, {"id": SESSION}, "d", io.BytesIO(data), hashlib.sha256(data).hexdigest()
            )
        store.ingest(ann, batch(image_line(PNG)))
        store.ingest(ben, batch(image_line(PNG)))
        self.move("ben", "ann")
        rows = sorted((row.path, row.size) for row in session_of("ann").attachments)
        assert rows == [("", len(PNG)), ("d", 3), ("d", 3), ("s", 4)]
        assert Blob.select().count() == len(blob_files(hub)) == 4
        assert stored("ann") == [image_line(PNG)]

    def test_bad_moves(self, hub):
        """Unknown sessions and identities are 404s; moving nowhere is a no-op."""
        store.ingest(enroll("ann"), batch("one"))
        key = session_of("ann").key
        for arguments in (("nope", "ben"), (key, "nobody"), (key, None), (None, "ben")):
            with pytest.raises(store.HubError) as error:
                store.move_session(*arguments)
            assert error.value.status == 404
        assert store.move_session(key, "ann").key == key
        assert SessionMove.select().count() == 0


class TestDeleting:
    """Gone means gone, but only what was asked for."""

    def test_only_unshared_blobs_go(self, hub):
        """Another session's claim keeps the bytes."""
        ann, ben = enroll("ann"), enroll("ben")
        store.ingest(ann, batch(image_line(PNG), image_line(PNG + b"2")))
        store.ingest(ben, batch(image_line(PNG)))
        store.delete_session(session_of("ann").key)
        assert blob_files(hub) == {hashlib.sha256(PNG).hexdigest()}
        assert stored("ben") == [image_line(PNG)]
        store.delete_session(session_of("ben").key)
        assert blob_files(hub) == set()
        assert Record.select().count() == SessionFile.select().count() == 0
        with pytest.raises(store.HubError):
            store.delete_session("nope")

    def test_bytes_that_came_back_are_kept(self, hub):
        """Between deleting rows and files an upload may restore the blob."""
        ann = enroll("ann")
        store.ingest(ann, batch(image_line(PNG)))
        store._unlink([hashlib.sha256(PNG).hexdigest()])
        assert stored("ann") == [image_line(PNG)]

    def test_deleting_while_uploading(self, hub):
        """Two sessions share an image; one is deleted over and over as the other appears."""
        ann = enroll("ann")
        others = [f"11111111-2222-4333-8444-{number:012}" for number in range(24)]

        def upload(session):
            """Upload the image in a session of its own, then delete every other one."""
            with store.connection():
                store.ingest(ann, batch(image_line(PNG), session=session))
                if int(session[-2:]) % 2:
                    store.delete_session(session_of("ann", session).key)

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(upload, others))
        assert Session.select().count() == 12
        for session in others[::2]:
            assert stored("ann", session) == [image_line(PNG)]
        assert_blobs_whole(hub)


def test_too_many_lines_are_refused_whole(hub, monkeypatch):
    """A request over the line cap is a 413, which a client answers by splitting."""
    ann = enroll("ann")
    monkeypatch.setattr(store, "MAX_LINES", 2)
    lines = [{"offset": offset, "text": ""} for offset in range(3)]
    payload = {"session": {"id": SESSION}, "file": {"path": "main.jsonl", "epoch": 0}}
    with pytest.raises(store.HubError) as refused:
        store.ingest(ann, {**payload, "lines": lines})
    assert refused.value.status == 413
    assert Record.select().count() == 0
    assert store.ingest(ann, {**payload, "lines": lines[:2]}).stored == 2
